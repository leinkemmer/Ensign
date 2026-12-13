#include <catch2/catch_test_macros.hpp>
#include "../examples/kl_rk.hpp"

using namespace Ensign;

namespace {
using mat = multi_array<double,2>;

// Two independent moving singular vectors per side with a known exact solution.
// Each column rotates in its own plane. A singular core is allowed.
double rotation_error(int order, int count, double sigma) {
  const Index m=6, n=7, r=2;
  const double a[] = {0.65,0.45}, b[] = {0.60,0.40};
  Matrix::blas_ops blas;
  kl::update project(blas,stloc::host,1.,1.);
  std::vector<lr2<double>> y(kl::slots(order),lr2<double>(r,{m,n}));
  for (int k=0; k<2; ++k) {
    y[0].X(k,k) = y[0].V(k,k) = 1.;
    y[0].S(k,k) = k == 0 ? 1. : sigma;
  }

  for (int step=0; step<count; ++step) {
    int last = kl::sweep(order,[&](int dest, std::initializer_list<kl::term> row) {
      mat delta({m,n});
      for (auto t : row) {
        REQUIRE(t.slot != dest);
        auto f = y.at(t.slot).full(blas);
        for (int k=0; k<2; ++k) {
          for (int j=0; j<n; ++j) {
            delta(k,j) -= t.weight/count*a[k]*f(k+2,j);
            delta(k+2,j) += t.weight/count*a[k]*f(k,j);
          }
          for (int i=0; i<m; ++i) {
            delta(i,k) -= t.weight/count*b[k]*f(i,k+2);
            delta(i,k+2) += t.weight/count*b[k]*f(i,k);
          }
        }
      }
      project(y[0],y.at(dest),[&](const mat& V,mat& K) {
        mat tmp(K.shape());
        blas.matmul(delta,V,tmp);
        K += tmp;
      },[&](const mat& X,mat& L) {
        mat tmp(L.shape());
        blas.matmul_transa(delta,X,tmp);
        L += tmp;
      });
    });
    y[0] = y.at(last);
  }
  mat exact({m,n});
  for (int k=0; k<2; ++k) {
    double s = k == 0 ? 1. : sigma;
    exact(k,k)     = s*cos(a[k])*cos(b[k]);
    exact(k+2,k)   = s*sin(a[k])*cos(b[k]);
    exact(k,k+2)   = s*cos(a[k])*sin(b[k]);
    exact(k+2,k+2) = s*sin(a[k])*sin(b[k]);
  }
  exact -= y[0].full(blas);
  double err=0.;
  for (double entry : exact) err += entry*entry;
  return sqrt(err);
}
}

TEST_CASE("KL stage schedules converge with small or zero singular values") {
  for (double sigma : {1.e-2,1.e-6,1.e-10,1.e-14,0.}) {
    for (int p=1; p<=4; ++p) {
      double coarse = rotation_error(p,8,sigma);
      double fine = rotation_error(p,16,sigma);
      double rate = log2(coarse/fine);
      CAPTURE(p,sigma,coarse,fine,rate);
      REQUIRE(std::abs(rate-p) < 0.12);
    }
  }
  REQUIRE_THROWS_AS(kl::slots(5),std::invalid_argument);
}
