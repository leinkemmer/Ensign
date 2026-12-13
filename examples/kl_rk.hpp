#pragma once

#include <lr/lr.hpp>
#include <initializer_list>
#include <stdexcept>

namespace kl {

struct term {
  int slot;
  double weight;
};

inline int slots(int order) {
  switch (order) {
    case 1: return 2;
    case 2: case 3: return 3;
    case 4: return 4;
    default: throw std::invalid_argument("KL order must be 1, 2, 3 or 4");
  }
}

// Slot 0 is the immutable step input. Reuse a slot only after its last read.
// Each row builds a *new* KL approximation from slot 0, including the output.
template<class Update>
int sweep(int order, Update update) {
  using row = std::initializer_list<term>;
  switch (order) {
    case 1:
      update(1, row{{0, 1.}});
      return 1;
    case 2: // explicit midpoint
      update(1, row{{0, .5}});
      update(2, row{{1, 1.}});
      return 2;
    case 3: // Heun
      update(1, row{{0, 1./3}});
      update(2, row{{1, 2./3}});
      update(1, row{{0, .25}, {2, .75}});
      return 1;
    case 4: // Merson (five stages)
      update(1, row{{0, 1./3}});
      update(2, row{{0, 1./6}, {1, 1./6}});
      update(1, row{{0, .125}, {2, .375}});
      update(3, row{{0, .5}, {2, -1.5}, {1, 2.}});
      update(2, row{{0, 1./6}, {1, 2./3}, {3, 1./6}});
      return 2;
    default:
      throw std::invalid_argument("unsupported KL order");
  }
}

// add_k(V, K) accumulates Delta W_v V, add_l(X, L) accumulates
// Delta^T W_x X. Both callbacks must represent the very same increment.
class update {
  using matrix = Ensign::multi_array<double,2>;
  const Ensign::Matrix::blas_ops& blas;
  Ensign::orthogonalize qr;
  matrix overlap;
  double wx, wv;

public:
  update(const Ensign::Matrix::blas_ops& b, stloc sl, double x_weight, double v_weight)
    : blas(b), qr(&b), overlap(sl), wx(x_weight), wv(v_weight) {}

  template<class KAction, class LAction>
  void operator()(const Ensign::lr2<double>& base, Ensign::lr2<double>& out,
                  KAction add_k, LAction add_l) {
    if (overlap.shape() != base.S.shape()) overlap.resize(base.S.shape());
    blas.matmul(base.X, base.S, out.X);
    add_k(base.V, out.X);
    qr(out.X, out.S, wx);

    // L starts at V_n S_n^T (X_n^T W_x X_*), independently of R_K.
    blas.matmul_transa(base.X, out.X, overlap);
    overlap *= wx;
    blas.matmul_transa(base.S, overlap, out.S);
    blas.matmul(base.V, out.S, out.V);
    add_l(out.X, out.V);
    qr(out.V, out.S, wv);
    Ensign::Matrix::transpose_inplace(out.S);
  }
};

} // namespace kl
