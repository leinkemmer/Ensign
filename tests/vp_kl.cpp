#include <catch2/catch_test_macros.hpp>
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
