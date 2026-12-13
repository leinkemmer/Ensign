#pragma once

#include "vp_rank.hpp"
#include "vp_samples.hpp"
#include <chrono>
#include <sstream>

namespace vp {

// Check each dimension before grid_info_reserve multiplies the extents.
inline mind<3> kl_grid(const string& text) {
  mind<3> sizes;
  std::istringstream input(text);
  Index count = 1;
  for (auto& n : sizes) {
    if (!(input >> n) || n < 2 || n % 2 != 0)
      throw std::invalid_argument("KL grids require three even sizes >= 2");
    if (n > std::numeric_limits<int>::max()/count)
      throw std::invalid_argument("KL grid exceeds the FFT index range");
    count *= n;
  }
  input >> std::ws;
  if (!input.eof())
    throw std::invalid_argument("too many KL grid dimensions");
  return sizes;
}

inline void validate_kl(const grid_info_reserve<3>& g, int order, const rank_options& opts,
                        double T, double h, int snapshots) {
  kl::slots(order);
  if (!(std::isfinite(T) && std::isfinite(h) && T >= 0 && h > 0))
    throw std::invalid_argument("expected finite T >= 0 and h > 0");
  if (snapshots != 0 && snapshots != 1)
    throw std::invalid_argument("KL snapshots must be 0 or 1");
  if (opts.mode != "fixed" && opts.mode != "f" && opts.mode != "ef" && opts.mode != "ee")
    throw std::invalid_argument("KL supports --err fixed, f, ef or ee");
  if (g.r < 1 || g.r > g.rmax || g.rmax > std::min(g.dxx_mult,g.dvv_mult))
    throw std::invalid_argument("invalid KL rank or capacity");
  if (g.rmax > std::numeric_limits<int>::max()/max(g.dxx_mult,g.dvv_mult))
    throw std::invalid_argument("KL array exceeds the kernel index range");
  if (opts.mode != "fixed") {
    if (opts.minimum < 1 || opts.minimum > g.r)
      throw std::invalid_argument("KL requires 1 <= r_min <= r_init");
    if (!(0 <= opts.dec && opts.dec < opts.inc && std::isfinite(opts.inc) &&
          (opts.mode == "f" || (0 <= opts.dec_rel && opts.dec_rel <= opts.inc_rel && std::isfinite(opts.inc_rel)))))
      throw std::invalid_argument("expected ordered, non-negative rank tolerances");
  }
}

inline void save_kl(const string& name, const stage& state) {
  // The low-rank snapshot never forms an Nx-by-Nv matrix.
  dump(name+"_X.data",state.y.X);
  dump(name+"_S.data",state.y.S);
  dump(name+"_V.data",state.y.V);
  for (int d=0; d<3; ++d) dump(name+"_E"+to_string(d)+".data",state.E[d]);
}

inline void run_kl(double T, double h, int order, grid_info_reserve<3> g,
                   const vector<const double*>& X, const vector<const double*>& V,
                   rank_options opts, bool ls, int snapshots, const blas_ops& blas, Index sample_every) {
  const stloc sl = blas.gpu ? stloc::device : stloc::host;
  string name = "kl"+to_string(order)+"_"+opts.mode+(blas.gpu ? "_gpu" : "_cpu");
  sample_writer samples(sample_every,name,g,blas);
  ofstream evolution("evolution_"+name+".data"), history("attempts_"+name+".data");
  if (!evolution || !history) throw std::runtime_error("could not open KL outputs");
  evolution.precision(17);
  history.precision(17);
  history << "# t_start dt rank_in rank_out indicator lower upper action\n";

  vp_stepper stepper(g,order,ls,sl,blas);
  rank_controller control(opts,g,sl,blas);
  stage& current = stepper.base();
  if (blas.gpu) {
    factors host(g.r,{g.dxx_mult,g.dvv_mult});
    initialize(host,X,V,g.h_xx,g.h_vv,blas);
    current.y = host;
  } else {
    initialize(current.y,X,V,g.h_xx,g.h_vv,blas);
  }
  stepper.solve_field(current.y,current.E);
  Index accepted = 0, retries = 0, capped = 0;
  auto record = [&](double t) {
    double energy = electric_energy(current.E,g,blas);
    if (!std::isfinite(energy)) throw std::runtime_error("non-finite KL electric energy");
    samples(accepted,t,current.y,current.E,t == T);
    evolution << t << " " << energy << " " << g.r << "\n";
  };
  record(0.);
  using clock = std::chrono::steady_clock;
  auto start = clock::now();
  double t = 0.;
  while (t < T) {
    // Compute time from the step number to avoid an extra roundoff-sized step.
    double next = std::min(T, (accepted+1)*h);
    if (T-next <= 8*std::numeric_limits<double>::epsilon()*T) next = T;
    if (next <= t) throw std::runtime_error("time step below floating point resolution");
    const Index previous = g.r;
    auto& trial = stepper.attempt(next-t);
    auto result = control.finish(stepper,trial,g);
    history << t << " " << next-t << " " << previous << " " << g.r << " "
            << result.error << " " << result.lower << " " << result.upper
            << " " << result.action << "\n";
    if (result.action == "retry") {
      ++retries;
      continue;
    }
    if (result.action == "cap_hit") ++capped;
    t = next;
    ++accepted;
    record(t);
  }
#ifdef __CUDA__
  if (blas.gpu && (cudaDeviceSynchronize() != cudaSuccess || cudaGetLastError() != cudaSuccess))
    throw std::runtime_error("KL GPU execution failed");
#endif
  double seconds = std::chrono::duration<double>(clock::now()-start).count();
  cout << name << " accepted=" << accepted << " retries=" << retries
       << " cap_hits=" << capped << " final_rank=" << g.r
       << " KL_updates=" << stepper.projections << " QR=" << 2*stepper.projections
       << " derivative_FFT_batches=" << stepper.fft_calls()
       << " field_solves=" << stepper.field_solves << " seconds=" << seconds << endl;
  if (snapshots) save_kl(name,current);
}

} // namespace vp
