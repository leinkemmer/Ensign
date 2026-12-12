#pragma once

#include "vp_common.hpp"
#include <chrono>
#include <fstream>
#include <stdexcept>

namespace vp {

// Sample physical states at accepted time levels. Legacy PS can visit the
// same level repeatedly when a trial is rejected. Store that level only once.
class sample_writer {
  using clock = std::chrono::steady_clock;
  Index stride, previous = -1;
  const grid_info_reserve<3>& grid;
  const blas_ops& blas;
  std::ofstream table, fields;
  clock::time_point start;
  double elapsed = 0.;

  static const double* host_data(const vec& a, std::vector<double>& scratch) {
    if (a.sl == stloc::host) return a.begin();
#ifdef __CUDA__
    scratch.resize(a.num_elements());
    if (cudaMemcpy(scratch.data(),a.begin(),scratch.size()*sizeof(double),
                   cudaMemcpyDeviceToHost) != cudaSuccess)
      throw std::runtime_error("could not copy a VP sample to the host");
    return scratch.data();
#else
    throw std::runtime_error("device sample in a CPU build");
#endif
  }

public:
  sample_writer(Index every, const string& name, const grid_info_reserve<3>& g,
                const blas_ops& b) : stride(every), grid(g), blas(b) {
    if (stride < 0) throw std::invalid_argument("sample_every must be nonnegative");
    if (!enabled()) return;
    table.exceptions(std::ios::failbit | std::ios::badbit);
    fields.exceptions(std::ios::failbit | std::ios::badbit);
    table.open("samples_"+name+".data");
    fields.open("fields_"+name+".bin",std::ios::binary);
    table.precision(17);
    table << "# step time rank mass kinetic electric total elapsed_s\n";
  }

  bool enabled() const { return stride != 0; }

  void operator()(Index step, double t, const lr2<double>& y,
                  const array<vec,3>& E, bool final = false) {
    if (!enabled() || step == previous || (!final && step % stride != 0)) return;
#ifdef __CUDA__
    if (blas.gpu && cudaDeviceSynchronize() != cudaSuccess)
      throw std::runtime_error("GPU execution failed before VP sample");
#endif
    if (previous >= 0)
      elapsed += std::chrono::duration<double>(clock::now()-start).count();

    // Integrate in space first. This uses one velocity vector and two
    // rank-sized vectors, regardless of the size of the phase-space grid.
    const double wx = grid.h_xx[0]*grid.h_xx[1]*grid.h_xx[2];
    const double wv = grid.h_vv[0]*grid.h_vv[1]*grid.h_vv[2];
    const stloc sl = y.X.sl;
    vec xsum({y.rank()},sl), coeffs({y.rank()},sl), marginal({grid.dvv_mult},sl);
    integrate(y.X,wx,xsum,blas);
    blas.matvec_trans(y.S,xsum,coeffs);
    blas.matvec(y.V,coeffs,marginal);

    std::vector<double> scratch;
    const double* f = host_data(marginal,scratch);
    double mass = 0., kinetic = 0., electric = 0.;
    for (Index i=0; i<grid.dvv_mult; ++i) {
      Index j = i;
      double speed2 = 0.;
      for (int d=0; d<3; ++d) {
        double v = grid.v(d,j % grid.N_vv[d]);
        speed2 += v*v;
        j /= grid.N_vv[d];
      }
      mass += f[i];
      kinetic += speed2*f[i];
    }
    mass *= wv;
    kinetic *= .5*wv;

    for (const auto& component : E) {
      const double* e = host_data(component,scratch);
      for (Index i=0; i<grid.dxx_mult; ++i) electric += e[i]*e[i];
      fields.write(reinterpret_cast<const char*>(e),grid.dxx_mult*sizeof(double));
    }
    electric *= .5*wx;
    if (!std::isfinite(mass) || !std::isfinite(kinetic+electric))
      throw std::runtime_error("non-finite VP diagnostic");
    fields.flush();
    table << step << ' ' << t << ' ' << y.rank() << ' ' << mass << ' '
          << kinetic << ' ' << electric << ' ' << kinetic+electric << ' '
          << elapsed << std::endl;
    previous = step;
    start = clock::now();
  }
};

} // namespace vp
