# Examples

All examples live in the [`examples/`](https://github.com/leinkemmer/Ensign/tree/master/examples) folder and are built together with the library.
Start with the [minimal example](tutorial.md).

| Program | Description |
|---|---|
| `minimal_dlr_vlasov` | 1+1D Vlasov–Poisson with the projector-splitting integrator; see the [tutorial](tutorial.md) |
| `vlasov_poisson` | 3+3D dynamical low-rank Vlasov–Poisson solver |
| `vlasov_poisson_adapt` | 3+3D Vlasov–Poisson with projector splitting, BUG or [K–L Runge–Kutta](#kl-rungekutta-for-vlasovpoisson) |
| `alfven_waves` | 3+1D solver for Alfvén wave problems |
| `drift_kinetics_interpolatory` | 3+1D drift-kinetic solver using interpolatory low-rank integrators |
| `lhd_instability` | 1+2D lower hybrid drift instability simulation |

The larger examples use [cxxopts](https://github.com/jarro2783/cxxopts); run them with `--help` for the available options.

## K–L Runge–Kutta for Vlasov–Poisson

Use `--integrator kl` in `vlasov_poisson_adapt`. Omitting this option keeps the
original projector-splitting and BUG paths. For a short linear Landau run on the
CPU with third-order Heun coefficients and fixed width 10, run

```sh
build/examples/vlasov_poisson_adapt --device cpu --problem ll \
  --nx "16 16 16" --nv "16 16 16" --final_time 0.1 --deltat 0.01 \
  --integrator kl --order 3 --r_init 10 --snapshots 1
```

For a CUDA build, this example uses the electric field to control the rank.

```sh
build/examples/vlasov_poisson_adapt --device gpu --problem ll \
  --nx "16 16 16" --nv "16 16 16" --final_time 0.1 --deltat 0.01 \
  --integrator kl --order 3 --err ef --r_init 4 --r_min 3 --r_max 16 \
  --tol_inc 1e-6 --tol_dec 1e-10 --kl_seed 1234 --ls
```

The method represents the distribution by `X S V^T` with quadrature-weighted
orthonormal factors. Each stage starts from the same step input. It applies one
Runge–Kutta increment to the old velocity basis, takes a weighted QR and applies
the transpose of that increment to the new spatial basis. Each source stage
has its own self-consistent electric field. The code contracts the six transport
and force terms without assembling a six-dimensional array.

| `--order` | Explicit method | K–L updates per attempt | Factor pairs, including the step input |
|---|---|---:|---:|
| 1 | Euler | 1 | 2 |
| 2 (default) | Midpoint | 2 | 3 |
| 3 | Heun | 3 | 3 |
| 4 | Merson | 5 | 4 |

These are the orders of the RK formulas. Check stability and convergence for
your grid, time step, rank and observable. All six grid sizes must be even.
The last step is shortened to end at `--final_time`. The `--ls` flag trades
extra forward FFTs for two fewer cached spectra.

When a stage is rank deficient, the weighted QR completes the basis to the
requested width. Different QR backends can choose different extra directions.
These may affect later projections even if the current distributions agree.
For CPU/GPU comparisons, check reconstructed quantities and the numerical
rank of the core. The growth seed controls retries only.

### Rank control

K–L defaults to `--err fixed`, which uses only `--r_init`. For adaptive runs
choose `1 <= r_min <= r_init <= r_max`. Large factor arrays reserve `r_max`
columns. After a complete trial step, a small SVD gives the effect of removing
the last singular component, following the [Cassini–Einkemmer rank criterion](https://arxiv.org/abs/2611.07107).

| `--err` | Indicator | Scale for the relative tolerance |
|---|---|---|
| `f` | Smallest singular value of the core | 0 |
| `ef` | Weighted L2 norm of the field change | Weighted L2 norm of the trial field |
| `ee` | Absolute change in electric energy | Trial electric energy |

Each threshold is its absolute tolerance plus the scale times its relative
tolerance. By default `--tol_inc_rel` and `--tol_dec_rel` are one tenth of
the corresponding absolute tolerances. These indicators estimate the cost of
one rank reduction. Time-step control is independent and left to the user.

* At or above the upper threshold, extend the step input by one column per
  basis, pad its core with zeros and retry the same time interval. The
  random directions use `--kl_seed` (default 1234). At capacity, accept the
  full trial and record `cap_hit`.
* At or below the lower threshold, accept the SVD-truncated state of rank
  one less. At the rank floor, retain the full trial and record `floor_hit`.
* Otherwise accept the full trial without changing the rank.

### Output files

The stem is `kl<order>_<err>_<device>`, for example `kl3_fixed_cpu`. Use
separate working directories for runs that share a stem.

* `evolution_<stem>.data` gives time, electric energy and rank at the initial
  time and each accepted endpoint.
* `attempts_<stem>.data` logs the start time, step size, input and output
  ranks, indicator, lower and upper thresholds, and action for each attempt.
* With `--snapshots 1`, K–L writes the final factors and field components as
  `<stem>_{X,S,V,E0,E1,E2}.data` in column-major order. For `Nx` spatial
  points, `Nv` velocity points and final rank `r`, the shapes are `Nx × r`,
  `r × r`, `Nv × r` and three vectors of length `Nx`. The legacy snapshot
  option writes a dense distribution and can exhaust memory on large grids.
