#pragma once

#include <lr/lr.hpp>
#include <lr/coefficients.hpp>
#include <generic/fft.hpp>

// Grid, spectral differentiation and field diagnostics shared by the VP steppers.
namespace vp {
using namespace Ensign;
using namespace Ensign::Matrix;

template<size_t d> using mind = array<Index,d>;
template<size_t d> using mfp  = array<double,d>;
using mat  = multi_array<double,2>;
using vec  = multi_array<double,1>;
using cmat = multi_array<complex<double>,2>;
using cvec = multi_array<complex<double>,1>;


inline Index freq(Index k, Index n) {
  if(k < n/2)
    return k;
  else if(k == n/2)
    return 0;
  else
    return k-n;
}

template<size_t d>
struct grid_info_reserve {
  Index r;
  Index rmax;
  mind<d>  N_xx, N_vv;
  mfp<2*d> lim_xx, lim_vv;
  mfp<d>   h_xx, h_vv;
  Index dxx_mult, dvv_mult, dxxh_mult, dvvh_mult;

  grid_info_reserve(Index _rmax, Index _r, mind<d> _N_xx, mind<d> _N_vv):
   r(_r), rmax(_rmax), N_xx(_N_xx), N_vv(_N_vv) {
    dxx_mult  = N_xx[0]*N_xx[1]*N_xx[2];
    dvv_mult  = N_vv[0]*N_vv[1]*N_vv[2];
    dxxh_mult = N_xx[2]*N_xx[1]*(N_xx[0]/2 + 1);
    dvvh_mult = N_vv[2]*N_vv[1]*(N_vv[0]/2 + 1);
   }

   void operator()(mfp<2*d> _lim_xx, mfp<2*d> _lim_vv) {
     lim_xx = _lim_xx;
     lim_vv = _lim_vv;
     // compute h_xx and h_vv
     for(int ii = 0; ii < 3; ii++){
       Index jj = 2*ii;
       h_xx[ii] = (lim_xx[jj+1]-lim_xx[jj])/ N_xx[ii];
       h_vv[ii] = (lim_vv[jj+1]-lim_vv[jj])/ N_vv[ii];
     }
   }

  Index lin_idx_x(mind<d> i) const {
    Index idx=0, stride=1;
    for(size_t k=0;k<d;k++) {
      idx += stride*i[k];
      stride *= N_xx[k];
    }
    return idx;
  }

  Index lin_idx_v(mind<d> i) const {
    Index idx=0, stride=1;
    for(size_t k=0;k<d;k++) {
      idx += stride*i[k];
      stride *= N_vv[k];
    }
    return idx;
  }

  double x(size_t k, Index i) const {
    return lim_xx[2*k] + i*h_xx[k];
  }

  mfp<d> x(mind<d> i) const {
    mfp<d> out;
    for(size_t k=0;k<d;k++)
      out[k] = x(k, i[k]);
    return out;
  }

  double v(size_t k, Index i) const {
    return lim_vv[2*k] + i*h_vv[k];
  }

  mfp<d> v(mind<d> i) const {
    mfp<d> out;
    for(size_t k=0;k<d;k++)
      out[k] = v(k, i[k]);
    return out;
  }

  void update_rank(Index _r) {
    r = _r;
  }
};

inline array<vec,3> create_vec_array(Index dim, stloc sl) {
  return {vec({dim}, sl), vec({dim}, sl), vec({dim}, sl)};
}

inline array<cvec,3> create_cvec_array(Index dim, stloc sl) {
  return {cvec({dim}, sl), cvec({dim}, sl), cvec({dim}, sl)};
}

// Note that using a std::function object has a non-negligible performance overhead
template<class func>
void componentwise_vec_omp(const mind<3>& N, func F) {
  #ifdef __OPENMP__
  #pragma omp parallel for
  #endif
  for(Index k = 0; k < N[2]; k++){
    for(Index j = 0; j < N[1]; j++){
      for(Index i = 0; i < N[0]; i++){
        Index idx = i+j*N[0] + k*(N[0]*N[1]);
        F(idx, {i,j,k});
      }
    }
  }
}


template<class func>
void componentwise_vec_fourier_omp(const mind<3>& N, func F) {
  #ifdef __OPENMP__
  #pragma omp parallel for
  #endif
  for(Index k = 0; k < N[2]; k++){
    for(Index j = 0; j < N[1]; j++){
      for(Index i = 0; i < (N[0]/2+1); i++){
        Index idx = i+j*(N[0]/2+1) + k*((N[0]/2+1)*N[1]);
        F(idx, {i,j,k});
      }
    }
  }
}

struct electric_field {

  electric_field(stloc sl, grid_info_reserve<3> _gi)
    : gi(_gi), int_V(sl), ef(sl), efhat(sl) {

    ef.resize({gi.dxx_mult});

    int_V.resize({gi.r});

    efhat.resize({gi.dxxh_mult});
    efhatx = create_cvec_array({gi.dxxh_mult}, sl);

    #ifdef __CUDA__
    if(sl == stloc::device) {
      d_lim_xx = make_unique_ptr<vec>(array<Index,1>({6}), stloc::device);
      cudaMemcpy(d_lim_xx->data(), gi.lim_xx.data(), 6*sizeof(double), cudaMemcpyHostToDevice);
    }
    #endif
  }

  void update_info(Index nr){
    gi.update_rank(nr);
    int_V.resize({gi.r});
  }

  void operator()(const mat& K, const mat& V, array<vec,3>& E, const blas_ops& blas) {

      integrate(V,-gi.h_vv[0]*gi.h_vv[1]*gi.h_vv[2],int_V,blas);
      blas.matvec(K,int_V,ef);
      ef += 1.0;

      if(fft == nullptr)
        fft = make_unique_ptr<fft3d<1>>(gi.N_xx, ef, efhat);

      fft->forward(ef, efhat);

      double ncxx = 1.0 / double(gi.dxx_mult);
      if(K.sl == stloc::host) {
        componentwise_vec_fourier_omp(gi.N_xx, [this, ncxx](Index idx, mind<3> i) {
          Index mult_j = freq(i[1], gi.N_xx[1]);
          Index mult_k = freq(i[2], gi.N_xx[2]);
          complex<double> lambdax = complex<double>(0.0,2.0*M_PI/(gi.lim_xx[1]-gi.lim_xx[0])*i[0]);
          complex<double> lambday = complex<double>(0.0,2.0*M_PI/(gi.lim_xx[3]-gi.lim_xx[2])*mult_j);
          complex<double> lambdaz = complex<double>(0.0,2.0*M_PI/(gi.lim_xx[5]-gi.lim_xx[4])*mult_k);

          efhatx[0](idx) = efhat(idx) * lambdax / (pow(lambdax,2) + pow(lambday,2) + pow(lambdaz,2)) * ncxx;
          efhatx[1](idx) = efhat(idx) * lambday / (pow(lambdax,2) + pow(lambday,2) + pow(lambdaz,2)) * ncxx ;
          efhatx[2](idx) = efhat(idx) * lambdaz / (pow(lambdax,2) + pow(lambday,2) + pow(lambdaz,2)) * ncxx ;
        });

        // This can be simplified.
        #ifdef __OPENMP__
        #pragma omp parallel for
        #endif
        for(Index k = 0; k < (gi.N_xx[2]/2 + 1); k += (gi.N_xx[2]/2)){
          for(Index j = 0; j < (gi.N_xx[1]/2 + 1); j += (gi.N_xx[1]/2)){
            efhatx[0](j*(gi.N_xx[0]/2+1) + k*((gi.N_xx[0]/2+1)*gi.N_xx[1])) = complex<double>(0.0,0.0);
            efhatx[1](j*(gi.N_xx[0]/2+1) + k*((gi.N_xx[0]/2+1)*gi.N_xx[1])) = complex<double>(0.0,0.0);
            efhatx[2](j*(gi.N_xx[0]/2+1) + k*((gi.N_xx[0]/2+1)*gi.N_xx[1])) = complex<double>(0.0,0.0);
          }
        }
      } else {
        #ifdef __CUDA__
        der_fourier_3d<<<(gi.dxxh_mult+n_threads-1)/n_threads,n_threads>>>(gi.dxxh_mult, gi.N_xx[0]/2+1, gi.N_xx[1], gi.N_xx[2], (cuDoubleComplex*)efhat.begin(), d_lim_xx->data(), ncxx, (cuDoubleComplex*)efhatx[0].begin(), (cuDoubleComplex*)efhatx[1].begin(), (cuDoubleComplex*)efhatx[2].begin());
        #endif
      }

      fft->backward(efhatx[0], E[0]);
      fft->backward(efhatx[1], E[1]);
      fft->backward(efhatx[2], E[2]);
  }

private:
  grid_info_reserve<3> gi;
  std::unique_ptr<fft3d<1>> fft;
  vec int_V, ef;
  cvec efhat;
  array<cvec,3> efhatx;
  std::unique_ptr<vec> d_lim_xx;
};

inline void fourier_direction(Index r, mind<3>& N, mfp<6>& lim, Index NNh, Index NN, cmat& Uhat, cmat& UUhat, int dir){
  double nc = 1.0 / double(NN);
  if (Uhat.sl == stloc::host){
    #ifdef __OPENMP__
    #pragma omp parallel for collapse(2)
    #endif
    for(Index rr = 0; rr < r; rr++){
      for(Index k = 0; k < N[2]; k++){
        for(Index j = 0; j < N[1]; j++){
          for(Index i = 0; i < (N[0]/2 + 1); i++){
            Index idx = i+j*(N[0]/2+1) + k*((N[0]/2+1)*N[1]);
            complex<double> lambda;
            if (dir == 0){
              // x direction
              lambda = complex<double>(0.0,2.0*M_PI/(lim[1]-lim[0])*i);
            } else if (dir == 1){
              // y direction
              lambda = complex<double>(0.0,2.0*M_PI/(lim[3]-lim[2])*freq(j, N[1]));
            } else{
              // z direction
              lambda = complex<double>(0.0,2.0*M_PI/(lim[5]-lim[4])*freq(k, N[2]));
            }
            UUhat(idx,rr) = Uhat(idx,rr) * lambda * nc;
          }
        }
      }
    }
  } else {
    #ifdef __CUDA__
    fourier_direction_k<<<(NNh*r+n_threads-1)/n_threads,n_threads>>>(NNh*r, N[0]/2+1, N[1], N[2],(cuDoubleComplex*)Uhat.begin(),(cuDoubleComplex*)UUhat.begin(),lim[0],lim[1],lim[2],lim[3],lim[4],lim[5],nc,dir);
    #endif
  }
}

inline double electric_energy(array<vec,3>& E, grid_info_reserve<3>& gi, const blas_ops& blas){
  double ee = 0.0;
  if(E[0].sl == stloc::host){
    #ifdef __OPENMP__
    #pragma omp parallel for reduction(+:ee)
    #endif
    for(Index ii = 0; ii < gi.dxx_mult; ii++){
      ee += 0.5*(pow(E[0](ii),2)+pow(E[1](ii),2)+pow(E[2](ii),2))*gi.h_xx[0]*gi.h_xx[1]*gi.h_xx[2];
    }
  } else {
    #ifdef __CUDA__
      double* d_el_energy;
      cudaMalloc(&d_el_energy, sizeof(double)*3);
      cublasDdot (blas.handle_devres, E[0].num_elements(), E[0].begin(), 1, E[0].begin(), 1, d_el_energy);
      cublasDdot (blas.handle_devres, E[1].num_elements(), E[1].begin(), 1, E[1].begin(), 1, d_el_energy+1);
      cublasDdot (blas.handle_devres, E[2].num_elements(), E[2].begin(), 1, E[2].begin(), 1, d_el_energy+2);
      cudaDeviceSynchronize();
      ptw_sum<<<1,1>>>(1,d_el_energy,d_el_energy+1);
      cudaDeviceSynchronize();
      ptw_sum<<<1,1>>>(1,d_el_energy,d_el_energy+2);
      cudaDeviceSynchronize();
      scale_unique<<<1,1>>>(d_el_energy,0.5*gi.h_xx[0]*gi.h_xx[1]*gi.h_xx[2]);

      cudaMemcpy(&ee,d_el_energy,sizeof(double),cudaMemcpyDeviceToHost);
      cudaFree(d_el_energy);
    #endif
  }

  return ee;
}

inline double norm_EF(array<vec,3>& E, grid_info_reserve<3>& gi, const blas_ops& blas){
  double L2norms2[3];

  if(E[0].sl == stloc::host){
    for(int i = 0; i < 3; i++){
      double norm_tmp = 0.0;
      #ifdef __OPENMP__
      #pragma omp parallel for reduction(+:norm_tmp)
      #endif
      for(Index ii = 0; ii < gi.dxx_mult; ii++){
        norm_tmp += E[i](ii)*E[i](ii);
      }
      L2norms2[i] = norm_tmp;
    }
  } else {
    #ifdef __CUDA__
      double* d_L2norms2;
      cudaMalloc(&d_L2norms2, sizeof(double)*3);
      cublasDdot (blas.handle_devres, E[0].num_elements(), E[0].begin(), 1, E[0].begin(), 1, d_L2norms2);
      cublasDdot (blas.handle_devres, E[1].num_elements(), E[1].begin(), 1, E[1].begin(), 1, d_L2norms2+1);
      cublasDdot (blas.handle_devres, E[2].num_elements(), E[2].begin(), 1, E[2].begin(), 1, d_L2norms2+2);
      cudaDeviceSynchronize();
      cudaMemcpy(L2norms2,d_L2norms2,sizeof(double)*3,cudaMemcpyDeviceToHost);
      cudaFree(d_L2norms2);
    #endif
  }

  return sqrt((L2norms2[0]+L2norms2[1]+L2norms2[2])*gi.h_xx[0]*gi.h_xx[1]*gi.h_xx[2]);
}

inline double norm_err_EF(array<vec,3>& E1, array<vec,3>& E2, grid_info_reserve<3>& gi, const blas_ops& blas){
  double L2norms2[3];
  if(E1[0].sl == stloc::host){
    for(int i = 0; i < 3; i++){
      double norm_tmp = 0.0;
      #ifdef __OPENMP__
      #pragma omp parallel for reduction(+:norm_tmp)
      #endif
      for(Index ii = 0; ii < gi.dxx_mult; ii++){
        norm_tmp += (E1[i](ii)-E2[i](ii))*(E1[i](ii)-E2[i](ii));
      }
      L2norms2[i] = norm_tmp;
    }
  } else {
    #ifdef __CUDA__
      double* d_L2norms2;
      cudaMalloc(&d_L2norms2, sizeof(double)*3);
      for(int i = 0; i < 3; i++){
        E1[i] -= E2[i];
        cublasDdot (blas.handle_devres, E1[i].num_elements(), E1[i].begin(), 1, E1[i].begin(), 1, d_L2norms2+i);
      }
      cudaMemcpy(L2norms2,d_L2norms2,sizeof(double)*3,cudaMemcpyDeviceToHost);
      cudaFree(d_L2norms2);
    #endif
  }

  return sqrt((L2norms2[0]+L2norms2[1]+L2norms2[2])*gi.h_xx[0]*gi.h_xx[1]*gi.h_xx[2]);
}

} // namespace vp
