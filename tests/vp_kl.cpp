#include <catch2/catch_test_macros.hpp>
#include <cstdio>
#include "../examples/vp_kl_driver.hpp"

using namespace vp;

namespace {
grid_info_reserve<3> grid() {
  grid_info_reserve<3> g(6,4,{6,4,4},{6,6,4});
  g({0.,4.,0.,5.,0.,6.},{-3.,3.,-2.,2.,-1.,1.});
  return g;
}

void populate(stage& state, const grid_info_reserve<3>& g, const blas_ops& b) {
  std::mt19937 generator(9203);
  std::normal_distribution<double> random;
  for (auto& z : state.y.X) z = random(generator);
  for (auto& z : state.y.V) z = random(generator);
  orthogonalize qr(&b);
  qr(state.y.X,state.y.S,volume(g.h_xx));
  qr(state.y.V,state.y.S,volume(g.h_vv));
  set_identity(state.y.S);
  state.y.S(1,1) = .6;
  state.y.S(2,2) = .3;
  state.y.S(3,3) = .05;
  state.y.S(0,3) = .7; // Cropping this core would be incorrect.
}

double distance(mat a, const mat& b, const grid_info_reserve<3>& g) {
  a -= b;
  return sqrt(volume(g.h_xx)*volume(g.h_vv))*cblas_dnrm2(a.num_elements(),a.begin(),1);
}

void check_basis(const mat& Q, double weight, const blas_ops& b) {
  Index n = Q.shape()[1];
  mat gram({n,n});
  coeff(Q,Q,weight,gram,b);
  for (Index i=0; i<n; ++i)
    for (Index j=0; j<n; ++j)
      REQUIRE(std::abs(gram(i,j)-(i == j ? 1. : 0.)) < 1.e-12);
}
}

TEST_CASE("KL Euler agrees with a dense update for a single Fourier mode on each axis") {
  blas_ops b;
  auto g = grid();
  g.update_rank(1);
  vp_stepper stepper(g,1,true,stloc::host,b);
  auto& base = stepper.base();
  const double h = .035;
  const double density = 1./(stepper.wv*g.dvv_mult);
  vec phi({g.dxx_mult}), psi({g.dvv_mult});
  auto dx = create_vec_array(g.dxx_mult,stloc::host);
  auto dv = create_vec_array(g.dvv_mult,stloc::host);
  auto field = create_vec_array(g.dxx_mult,stloc::host);
  auto velocity = create_vec_array(g.dvv_mult,stloc::host);

  // The velocity marginal is phi, so div(E) = 1 - phi. All modes are resolved.
  componentwise_vec_omp(g.N_xx,[&](Index i, mind<3> index) {
    phi(i) = 1.;
    for (int d=0; d<3; ++d) {
      const double k = 2*M_PI/(g.N_xx[d]*g.h_xx[d]), a = .07*(d+1);
      const double angle = k*g.x(d,index[d]);
      phi(i) += a*cos(angle);
      dx[d](i) = -a*k*sin(angle);
      field[d](i) = -a*sin(angle)/k;
    }
  });
  componentwise_vec_omp(g.N_vv,[&](Index j, mind<3> index) {
    psi(j) = density;
    for (int d=0; d<3; ++d) {
      const double k = 2*M_PI/(g.N_vv[d]*g.h_vv[d]), a = .04*(d+1);
      velocity[d](j) = g.v(d,index[d]);
      const double angle = k*velocity[d](j);
      psi(j) += density*a*sin(angle);
      dv[d](j) = density*a*k*cos(angle);
    }
  });
  initialize<double>(base.y,{phi.begin()},{psi.begin()},g.h_xx,g.h_vv,b);
  stepper.solve_field(base.y,base.E);
  REQUIRE(norm_err_EF(field,base.E,g,b) < 1.e-12);

  // Form the entire trial and project it onto span(trial * psi). At rank one
  // the uniform weights and the normalization of psi cancel in the projector.
  mat trial({g.dxx_mult,g.dvv_mult});
  vec K({g.dxx_mult});
  for (Index i=0; i<g.dxx_mult; ++i) {
    K(i) = 0.;
    for (Index j=0; j<g.dvv_mult; ++j) {
      trial(i,j) = phi(i)*psi(j);
      for (int d=0; d<3; ++d)
        trial(i,j) += h*(field[d](i)*phi(i)*dv[d](j) - velocity[d](j)*dx[d](i)*psi(j));
      K(i) += trial(i,j)*psi(j);
    }
  }
  const double norm2 = cblas_ddot(g.dxx_mult,K.begin(),1,K.begin(),1);
  for (Index j=0; j<g.dvv_mult; ++j) {
    double coeff = 0.;
    for (Index i=0; i<g.dxx_mult; ++i) coeff += K(i)*trial(i,j);
    for (Index i=0; i<g.dxx_mult; ++i) trial(i,j) = K(i)*coeff/norm2;
  }
  REQUIRE(distance(stepper.attempt(h).y.full(b),trial,g) < 1.e-12);
}

TEST_CASE("VP KL projects the same weighted increment in both storage modes") {
  blas_ops b;
  auto g = grid();
  for (int p=1; p<=4; ++p) {
    vp_stepper cached(g,p,false,stloc::host,b), compact(g,p,true,stloc::host,b);
    auto& base = cached.base();
    populate(base,g,b);
    compact.base().y = base.y;
    auto start = base.y.full(b);
    cached.solve_field(base.y,base.E);
    compact.solve_field(compact.base().y,compact.base().E);
    auto& a = cached.attempt(.01);
    auto& c = compact.attempt(.01);
    REQUIRE(distance(base.y.full(b),start,g) < 1.e-14);
    REQUIRE(distance(a.y.full(b),c.y.full(b),g) < 1.e-12);
    REQUIRE(cached.projections == (p == 4 ? 5u : unsigned(p)));
    REQUIRE(cached.field_solves == cached.projections+1);
    check_basis(a.y.X,cached.wx,b);
    check_basis(a.y.V,cached.wv,b);
  }
}

TEST_CASE("VP rank reduction commits the SVD state used by each estimator") {
  blas_ops b;
  for (string mode : {"f","ef","ee"}) {
    auto g = grid();
    vp_stepper stepper(g,3,true,stloc::host,b);
    stage trial(g,stloc::host);
    populate(trial,g,b);
    stepper.solve_field(trial.y,trial.E);
    auto initial = trial.y.full(b);
    // Independent best rank-three reference from the existing CPU truncator.
    factors ref(3,{g.dxx_mult,g.dvv_mult});
    lr_truncate(trial.y,ref,b);
    rank_controller controller({mode,2,1.e6,0.,1.e5,0.,1234},g,stloc::host,b);
    auto result = controller.finish(stepper,trial,g);
    const auto& y = stepper.base().y;
    REQUIRE(result.action == "decrease");
    REQUIRE(g.r == 3);
    REQUIRE(distance(ref.full(b),y.full(b),g) < 1.e-12);
    double measured = distance(initial,y.full(b),g);
    if (mode == "ef") measured = norm_err_EF(trial.E,stepper.base().E,g,b);
    if (mode == "ee") measured = std::abs(electric_energy(trial.E,g,b)-electric_energy(stepper.base().E,g,b));
    REQUIRE(std::abs(result.error-measured) < 1.e-12);
    check_basis(y.X,stepper.wx,b);
    check_basis(y.V,stepper.wv,b);
  }
}

TEST_CASE("Rank retries leave the input intact, refresh every stage, and terminate at capacity") {
  blas_ops b;
  auto g = grid();
  vp_stepper stepper(g,4,true,stloc::host,b);
  auto& base = stepper.base();
  populate(base,g,b);
  stepper.solve_field(base.y,base.E);
  auto before = base.y.full(b);
  rank_controller control({"f",2,1.e-20,0.,0.,0.,928},g,stloc::host,b);
  for (int rank : {5,6}) {
    auto& trial = stepper.attempt(.01);
    auto decision = control.finish(stepper,trial,g);
    REQUIRE(decision.action == "retry");
    REQUIRE(g.r == rank);
    REQUIRE(distance(before,base.y.full(b),g) < 1.e-13);
    check_basis(base.y.X,stepper.wx,b);
    check_basis(base.y.V,stepper.wv,b);
  }
  vp_stepper direct(g,4,true,stloc::host,b);
  direct.base().y = base.y;
  direct.solve_field(direct.base().y,direct.base().E);
  auto expected = direct.attempt(.01).y.full(b);
  auto& retry = stepper.attempt(.01);
  auto decision = control.finish(stepper,retry,g);
  REQUIRE(decision.action == "cap_hit");
  REQUIRE(distance(expected,base.y.full(b),g) < 1.e-12);
}

TEST_CASE("KL keeps the full candidate at the rank floor and between thresholds") {
  blas_ops b;
  for (bool floor : {true,false}) {
    auto g = grid();
    vp_stepper stepper(g,3,true,stloc::host,b);
    auto& base = stepper.base();
    populate(base,g,b);
    stepper.solve_field(base.y,base.E);
    auto& trial = stepper.attempt(.01);
    auto candidate = trial.y.full(b);
    rank_controller control({"f",4,1.e3,0.,floor ? 10. : 0.,0.,1234},g,stloc::host,b);
    auto result = control.finish(stepper,trial,g);
    REQUIRE(result.action == (floor ? "floor_hit" : "keep"));
    REQUIRE(g.r == 4);
    REQUIRE(distance(candidate,base.y.full(b),g) < 1.e-13);
    auto expected = create_vec_array(g.dxx_mult,stloc::host);
    stepper.solve_field(base.y,expected);
    REQUIRE(norm_err_EF(expected,base.E,g,b) < 1.e-12);
  }
}

TEST_CASE("KL rejects invalid grids, ranks and tolerances before allocating factors") {
  auto g = grid();
  REQUIRE(kl_grid("6 4 4 ") == g.N_xx);
  for (auto s : {"", "4 4", "4 4 4 4", "4 4 4x", "0 4 4", "-2 4 4", "4 5 6", "65536 65536 2"})
    REQUIRE_THROWS_AS(kl_grid(s),std::invalid_argument);
  rank_options options{"ef",3,1.e-4,1.e-5,1.e-10,1.e-11,1234};
  REQUIRE_NOTHROW(validate_kl(g,3,options,.1,.03,1));
  REQUIRE_THROWS_AS(validate_kl(g,3,options,.1,0.,1),std::invalid_argument);
  REQUIRE_THROWS_AS(validate_kl(g,3,options,.1,.03,2),std::invalid_argument);
  options.minimum = 5;
  REQUIRE_THROWS_AS(validate_kl(g,3,options,.1,.03,0),std::invalid_argument);
  options.minimum = 3;
  options.dec = options.inc;
  REQUIRE_THROWS_AS(validate_kl(g,3,options,.1,.03,0),std::invalid_argument);
  options.mode = "bug";
  REQUIRE_THROWS_AS(validate_kl(g,3,options,.1,.03,0),std::invalid_argument);
}

TEST_CASE("VP samples record physical states once and include the last partial interval") {
  blas_ops b;
  auto g = grid();
  vp_stepper stepper(g,3,true,stloc::host,b);
  auto& state = stepper.base();
  populate(state,g,b);
  stepper.solve_field(state.y,state.E);
  const auto dense = state.y.full(b);
  double mass = 0., kinetic = 0.;
  for (Index j=0; j<g.dvv_mult; ++j) {
    const auto nx = g.N_vv[0], ny = g.N_vv[1];
    const auto v = g.v({j%nx,(j/nx)%ny,j/(nx*ny)});
    const double speed2 = v[0]*v[0]+v[1]*v[1]+v[2]*v[2];
    for (Index i=0; i<g.dxx_mult; ++i) {
      const double dm = stepper.wx*stepper.wv*dense(i,j);
      mass += dm;
      kinetic += .5*speed2*dm;
    }
  }
  const double electric = electric_energy(state.E,g,b);
  const auto name = "test_vp_"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
  const auto summary = "samples_"+name+".data", binary = "fields_"+name+".bin";
  REQUIRE_THROWS_AS(sample_writer(-1,name,g,b),std::invalid_argument);
  {
    sample_writer disabled(0,name,g,b);
    disabled(0,0.,state.y,state.E);
    REQUIRE_FALSE(std::ifstream(summary).good());
    REQUIRE_FALSE(std::ifstream(binary).good());
    sample_writer write(2,name,g,b);
    write(0,0.,state.y,state.E);
    write(0,0.,state.y,state.E); // A rank retry reuses the same time level.
    write(1,.01,state.y,state.E);
    write(2,.02,state.y,state.E);
    write(3,.025,state.y,state.E,true);
  }
  {
    std::ifstream samples(summary), fields(binary,std::ios::binary);
    std::string header;
    std::getline(samples,header);
    double last_time = 0.;
    for (Index expected : {0,2,3}) {
      Index step, rank;
      double t, m, k, e, total, seconds;
      REQUIRE(bool(samples >> step >> t >> rank >> m >> k >> e >> total >> seconds));
      REQUIRE(step == expected);
      REQUIRE(t == (step == 3 ? .025 : .01*step));
      REQUIRE(rank == g.r);
      REQUIRE(std::abs(m-mass) < 1.e-12);
      REQUIRE(std::abs(k-kinetic) < 1.e-12);
      REQUIRE(std::abs(e-electric) < 1.e-12);
      REQUIRE(std::abs(total-kinetic-electric) < 1.e-12);
      REQUIRE(seconds >= last_time);
      last_time = seconds;
      for (const auto& component : state.E) {
        std::vector<double> data(g.dxx_mult);
        REQUIRE(bool(fields.read(reinterpret_cast<char*>(data.data()),data.size()*sizeof(double))));
        REQUIRE(std::equal(data.begin(),data.end(),component.begin()));
      }
    }
    samples >> std::ws;
    REQUIRE(samples.eof());
    REQUIRE(fields.peek() == std::char_traits<char>::eof());
  }
  std::remove(summary.c_str());
  std::remove(binary.c_str());
}
