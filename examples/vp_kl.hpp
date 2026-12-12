#pragma once

#include "kl_rk.hpp"
#include "vp_common.hpp"
#include <cstdint>
#include <limits>

namespace vp {

using field = array<vec,3>;
using factors = lr2<double>;

inline double volume(const mfp<3>& spacing) {
  return spacing[0]*spacing[1]*spacing[2];
}

struct stage {
  factors y;
  field E;

  stage(const grid_info_reserve<3>& g, stloc sl)
    : y(g.r, g.rmax, {g.dxx_mult,g.dvv_mult}, sl), E(create_vec_array(g.dxx_mult,sl)) {}
};

// Accumulate directly into the tall output. This avoids a separate N*r product.
inline void add_product(const blas_ops& blas, double alpha,
                        const mat& a, const mat& b, mat& result) {
  int m = a.shape()[0], k = a.shape()[1], n = b.shape()[1];
  if (a.sl == stloc::host) {
    cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, m, n, k,
                alpha, a.begin(), m, b.begin(), k, 1., result.begin(), m);
  } else {
#ifdef __CUDA__
    double one = 1.;
    if (cublasDgemm(blas.handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k,
                    &alpha, a.begin(), m, b.begin(), k, &one, result.begin(), m)
        != CUBLAS_STATUS_SUCCESS)
      throw std::runtime_error("KL product failed in cuBLAS");
#endif
  }
}

// One real derivative and, optionally, one saved spectrum per coordinate space.
// Both spaces share the same inverse-transform scratch buffer.
class derivatives {
  mind<3> sizes;
  mfp<6> bounds;
  Index rows, modes;
  bool low_storage;
  cmat saved;
  std::unique_ptr<fft3d<2>> fft;

  void forward(mat& input, cmat& spectrum) {
    fft->forward(input, spectrum);
    ++transforms;
  }

public:
  mat value;
  std::uint64_t transforms = 0;

  derivatives(mind<3> n, mfp<6> limits, Index size, Index half, Index capacity,
              bool ls, stloc sl)
    : sizes(n), bounds(limits), rows(size), modes(half), low_storage(ls),
      saved(sl), value(sl) {
    value.reserve({rows,capacity},{rows,1});
    if (!low_storage) saved.reserve({modes,capacity},{modes,1});
  }

  void set_rank(Index rank, cmat& work) {
    if (fft && value.shape()[1] == rank) return;
    value.update_shape({rows,rank});
    if (!low_storage) saved.update_shape({modes,rank});
    work.update_shape({modes,rank});
    fft.reset();
    fft = make_unique_ptr<fft3d<2>>(sizes, value, work);
  }

  void differentiate(mat& input, int d, cmat& work) {
    Index r = input.shape()[1];
    work.update_shape({modes,r});
    if (low_storage) forward(input, work);
    else if (d == 0) forward(input, saved);
    // The pointwise multiplier supports an in-place operation. Inverse FFT
    // destroys work, so the low-storage mode recomputes the next spectrum.
    fourier_direction(r, sizes, bounds, modes, rows, low_storage ? work : saved, work, d);
    fft->backward(work, value);
    ++transforms;
  }
};

class vp_stepper {
  const blas_ops& blas;
  int order;
  kl::update project;
  derivatives x, v;
  cmat spectrum;
  mat cross, small;
  field velocity;
  electric_field poisson;
  vector<std::unique_ptr<stage>> stages;

  // Each of the six terms is sign * P S_j Q^T. Source and test bases
  // generally differ. Neither the distribution nor its RHS is assembled.
  void accumulate(stage& source, bool right, const mat& test, mat& out, double scale) {
    auto term = [&](double sign) {
      if (right) {
        blas.matmul_transa(v.value, test, cross);
        blas.matmul(source.y.S, cross, small);
        add_product(blas, sign*scale*wv, x.value, small, out);
      } else {
        blas.matmul_transa(x.value, test, cross);
        blas.matmul_transa(source.y.S, cross, small);
        add_product(blas, sign*scale*wx, v.value, small, out);
      }
    };
    for (int d=0; d<3; ++d) {
      x.differentiate(source.y.X, d, spectrum);
      ptw_mult_row(source.y.V, velocity[d], v.value);
      term(-1.);
      ptw_mult_row(source.y.X, source.E[d], x.value);
      v.differentiate(source.y.V, d, spectrum);
      term(1.);
    }
  }

public:
  const double wx, wv;
  std::uint64_t projections = 0, field_solves = 0;

  vp_stepper(const grid_info_reserve<3>& g, int p, bool ls, stloc sl, const blas_ops& b)
    : blas(b), order(p), project(b,sl,volume(g.h_xx),volume(g.h_vv)),
      x(g.N_xx,g.lim_xx,g.dxx_mult,g.dxxh_mult,g.rmax,ls,sl),
      v(g.N_vv,g.lim_vv,g.dvv_mult,g.dvvh_mult,g.rmax,ls,sl),
      spectrum(sl), cross(sl), small(sl), velocity(create_vec_array(g.dvv_mult,sl)),
      poisson(sl,g), wx(volume(g.h_xx)), wv(volume(g.h_vv)) {
    for (int i=0; i<kl::slots(p); ++i)
      stages.emplace_back(new stage(g,sl));
    vec values({g.dvv_mult});
    for (int d=0; d<3; ++d) {
      componentwise_vec_omp(g.N_vv, [&](Index k, mind<3> i) { values(k)=g.v(d,i[d]); });
      velocity[d] = values;
    }
    Index modes = max(g.dxxh_mult,g.dvvh_mult);
    spectrum.reserve({modes,g.rmax},{modes,g.r});
    set_rank(g.r);
  }

  stage& base() { return *stages[0]; }
  std::uint64_t fft_calls() const { return x.transforms + v.transforms; }

  // The caller has already prepared the new base factors, including the core.
  void set_rank(Index rank) {
    for (size_t i=1; i<stages.size(); ++i)
      if (stages[i]->y.rank() != rank) stages[i]->y.update_info(rank);
    x.set_rank(rank, spectrum);
    v.set_rank(rank, spectrum);
    cross.resize({rank,rank});
    small.resize({rank,rank});
    poisson.update_info(rank);
  }

  void solve_field(const factors& y, field& E) {
    solve_field(y,y.S,E);
  }

  // Reuse the K workspace to evaluate the field of a reduced core.
  void solve_field(const factors& y, const mat& core, field& E) {
    blas.matmul(y.X, core, x.value);
    poisson(x.value, y.V, E, blas);
    ++field_solves;
  }

  // base().E must correspond to the current base. Its factors and field
  // survive rejected attempts. Each newly produced stage gets its own field.
  stage& attempt(double h) {
    int result = kl::sweep(order,[&](int slot, std::initializer_list<kl::term> row) {
      stage& dest = *stages[slot];
      auto apply = [&](bool right, const mat& test, mat& out) {
        for (auto t : row)
          accumulate(*stages[t.slot],right,test,out,h*t.weight);
      };
      project(base().y, dest.y,
              [&](const mat& V, mat& K) { apply(true,V,K); },
              [&](const mat& X, mat& L) { apply(false,X,L); });
      ++projections;
      solve_field(dest.y, dest.E);
    });
    return *stages[result];
  }

  void accept(stage& candidate) {
    base().y.X.swap(candidate.y.X);
    base().y.S.swap(candidate.y.S);
    base().y.V.swap(candidate.y.V);
    for (int d=0; d<3; ++d) base().E[d].swap(candidate.E[d]);
  }
};

} // namespace vp
