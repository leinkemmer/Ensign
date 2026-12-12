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

### Plotting the results

As in the [minimal example](tutorial.md#results), plot the second column
of the evolution file on a logarithmic scale. For the adaptive GPU run
above, use gnuplot to display the electric energy and the accepted rank.

```sh
gnuplot -persist -e "set logscale y; plot 'evolution_kl3_ef_gpu.data' using 1:2 with lines title 'Electric energy'"
gnuplot -persist -e "plot 'evolution_kl3_ef_gpu.data' using 1:3 with steps title 'Rank'"
```

## Sampling fields and conservation diagnostics

All integrators in `vlasov_poisson_adapt` accept `--sample_every N`. With
positive `N`, the solver writes the initial state, every Nth accepted step
and the final state. A retry does not add a sample. The default value of
zero leaves this output disabled. The file stem identifies the method,
error criterion where applicable, and device.

* `samples_<stem>.data` has one row per sample with the step number, actual
  time, rank, mass, kinetic energy, electric energy, total energy and elapsed
  seconds. Time starts after the initial sample and excludes the sampler's
  reductions and file writes. For total runtime including setup and output,
  use the solver's `Total WC time`.
* `fields_<stem>.bin` stores the three electric field components in sample
  order as native-endian doubles with no header. The first spatial index
  varies fastest. Each sample takes `24 * nx * ny * nz` bytes. The sampler
  computes the velocity marginal from the low-rank factors.

For a run with `--nx "16 16 16" --integrator kl --order 3 --device cpu`
and fixed rank, read the output in NumPy as follows.

```python
import numpy as np

table = np.loadtxt("samples_kl3_fixed_cpu.data", ndmin=2)
field = np.fromfile("fields_kl3_fixed_cpu.bin", dtype=np.float64)
field = field.reshape(len(table), 3, 16, 16, 16)  # sample, component, z, y, x
```

For comparisons across time steps, choose strides that give common physical
times and verify the time column. The legacy solvers take whole steps, so
choose a final time that is a multiple of every legacy time step.

On a common uniform spatial grid, compare all three components at each time.
Two fields with the same electric energy can have different phases. For a
second sample file with the same shape, the relative field difference is

```python
ref_table = np.loadtxt("reference/samples_kl3_fixed_cpu.data", ndmin=2)
np.testing.assert_allclose(table[:, 1], ref_table[:, 1], rtol=0, atol=1e-12)
ref = np.fromfile("reference/fields_kl3_fixed_cpu.bin", dtype=np.float64)
ref = ref.reshape(field.shape)
axes = (1, 2, 3, 4)
delta = np.sqrt(np.sum((field - ref)**2, axis=axes))
scale = np.sqrt(np.sum(ref**2, axis=axes))
relative = np.divide(delta, scale, out=np.full_like(delta, np.nan), where=scale > 0)
```

The constant quadrature weight cancels in the ratio. Where the reference
vanishes, compare absolute differences with the appropriate quadrature weight.

### Regression tests

After building the examples and tests, run `ctest --test-dir build -R '^kl_' --output-on-failure`.
The CPU tests include an analytic Fourier mode with a dense Euler update.
The driver test checks a rank retry, sampling and a shortened final step. It
uses the GPU in a CUDA build and carries the CTest label `gpu`.
