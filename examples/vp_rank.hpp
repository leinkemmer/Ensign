#pragma once

#include "vp_kl.hpp"

namespace vp {

struct rank_options {
  string mode;
  Index minimum;
  double inc, inc_rel, dec, dec_rel;
  unsigned seed;
};

struct decision {
  double error = 0., lower = 0., upper = 0.;
  string action = "keep";
};

// A new direction is projected twice against the old columns. Only one random
// vector per side crosses the host/device boundary, and only on a retry.
inline void append_direction(mat& basis, double w, std::mt19937& engine, const blas_ops& blas) {
  Index n = basis.shape()[0], r = basis.shape()[1];
  mat random({n,1}), col({n,1},basis.sl), overlap({r,1},basis.sl);
  std::normal_distribution<double> normal;
  for (int attempt=0; attempt<8; ++attempt) {
    for (auto& z : random) z = normal(engine);
    col = random;
    for (int k=0; k<2; ++k) {
      blas.matmul_transa(basis,col,overlap);
      add_product(blas,-w,basis,overlap,col);
    }
    double norm = 0.;
    if (basis.sl == stloc::host) norm = cblas_dnrm2(n,col.begin(),1);
#ifdef __CUDA__
    else cublasDnrm2(blas.handle,n,col.begin(),1,&norm);
#endif
    if (!std::isfinite(norm) || norm <= 1e-12*sqrt(double(n))) continue;
    col *= 1./(sqrt(w)*norm);
    if (basis.sl == stloc::host) std::copy(col.begin(),col.end(),basis.begin()+n*r);
#ifdef __CUDA__
    else cudaMemcpy(basis.begin()+n*r,col.begin(),n*sizeof(double),cudaMemcpyDeviceToDevice);
#endif
    basis.update_shape({n,r+1});
    return;
  }
  throw std::runtime_error("could not extend the weighted basis");
}

inline void grow(factors& y, double wx, double wv, std::mt19937& engine, const blas_ops& blas) {
  const Index r = y.rank();
  if (r >= y.X.shape_alloc()[1] || r >= y.V.shape_alloc()[1])
    throw std::invalid_argument("KL retry exceeds rank capacity");
  append_direction(y.X,wx,engine,blas);
  append_direction(y.V,wv,engine,blas);
  mat old(y.S.sl);
  old.swap(y.S);
  y.S.resize({r+1,r+1});
  if (y.S.sl == stloc::host) {
    for (Index j=0; j<r; ++j)
      std::copy_n(old.begin()+j*r,r,y.S.begin()+j*(r+1));
  }
#ifdef __CUDA__
  else {
    Index n = y.S.num_elements();
    increase_S<<<(n+n_threads-1)/n_threads,n_threads>>>(n,r+1,y.S.begin(),old.begin());
  }
#endif
}

class rank_controller {
  rank_options opts;
  const blas_ops& blas;
  std::mt19937 engine;
  mat left, right, scaled, reduced;
  vec sigma;
  field reduced_E;

  void resize(Index r) {
    if (sigma.shape()[0] == r) return;
    sigma.resize({r});
    left.resize({r,r});
    right.resize({r,r});
    scaled.resize({r,r});
    reduced.resize({r,r});
  }

  // Form A diag(sigma_1,...,sigma_{r-1},0) B^T without changing A or B.
  void reduced_core(Index r) {
    if (sigma.sl == stloc::host) sigma(r-1) = 0.;
#ifdef __CUDA__
    else cudaMemset(sigma.begin()+r-1,0,sizeof(double));
#endif
    reduced = right;
    transpose_inplace(reduced);
    ptw_mult_row(reduced,sigma,scaled);
    blas.matmul(left,scaled,reduced);
  }

  void shrink(const factors& candidate, factors& output) {
    const Index r = candidate.rank(), k = r-1;
    // Both CPU and GPU GEMMs see exactly k output columns.
    left.update_shape({r,k});
    right.update_shape({r,k});
    output.update_info(k);
    blas.matmul(candidate.X,left,output.X);
    blas.matmul(candidate.V,right,output.V);
    left.update_shape({r,r});
    right.update_shape({r,r});
    set_identity(output.S);
    sigma.update_shape({k});
    ptw_mult_row(output.S,sigma,output.S);
    sigma.update_shape({r});
  }

public:
  rank_controller(const rank_options& options, const grid_info_reserve<3>& g,
                  stloc sl, const blas_ops& b)
    : opts(options), blas(b), engine(opts.seed), left(sl), right(sl), scaled(sl),
      reduced(sl), sigma(sl) {
    if (opts.mode == "ef" || opts.mode == "ee")
      reduced_E = create_vec_array(g.dxx_mult,sl);
  }

  // On retry the physical input remains unchanged. On acceptance the field
  // in base is the one corresponding to the factors actually committed.
  decision finish(vp_stepper& stepper, stage& trial, grid_info_reserve<3>& g) {
    decision result;
    if (opts.mode == "fixed") {
      stepper.accept(trial);
      return result;
    }
    const Index r = g.r;
    resize(r);
    svd(trial.y.S,left,right,sigma,blas);
    double scale = 0.;
    if (opts.mode == "f") {
      if (sigma.sl == stloc::host) result.error = sigma(r-1);
#ifdef __CUDA__
      else cudaMemcpy(&result.error,sigma.begin()+r-1,sizeof(double),cudaMemcpyDeviceToHost);
#endif
    } else {
      reduced_core(r);
      stepper.solve_field(trial.y,reduced,reduced_E);
      if (opts.mode == "ef") {
        scale = norm_EF(trial.E,g,blas);
        // The GPU implementation overwrites its first argument.
        result.error = norm_err_EF(reduced_E,trial.E,g,blas);
      } else {
        scale = electric_energy(trial.E,g,blas);
        result.error = std::abs(scale-electric_energy(reduced_E,g,blas));
      }
    }
    result.lower = opts.dec + scale*opts.dec_rel;
    result.upper = opts.inc + scale*opts.inc_rel;
    if (!std::isfinite(result.error) || !std::isfinite(result.upper)
        || !(result.lower < result.upper))
      throw std::runtime_error("non-finite KL estimator or overlapping rank thresholds");

    auto& base = stepper.base();
    if (result.error >= result.upper && r < g.rmax) {
      result.action = "retry";
      grow(base.y,stepper.wx,stepper.wv,engine,blas);
    } else if (result.error <= result.lower && r > opts.minimum) {
      result.action = "decrease";
      shrink(trial.y,base.y);
    } else {
      if (result.error >= result.upper) result.action = "cap_hit";
      if (result.error <= result.lower) result.action = "floor_hit";
      stepper.accept(trial);
      return result;
    }
    g.update_rank(base.y.rank());
    stepper.set_rank(g.r);
    stepper.solve_field(base.y,base.E);
    return result;
  }
};

} // namespace vp
