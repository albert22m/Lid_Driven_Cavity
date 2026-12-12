# Lid-Driven Cavity: Fortran implementation

Finite difference solver for the 2D lid-driven cavity with RK4 time integration and a projection method. It uses the same scheme and default parameters as the [Python version](../python/). See the [main README](../README.md) for the formulation.

## Requirements

- `gfortran` and `make`
- Python 3 with `numpy` and `matplotlib` (only for plotting)

## Build and run

```bash
cd fortran
make MODE=release      # optimized build
./cavity
```

`make` without arguments builds a debug version (no optimization, runtime checks enabled), which is much slower but useful to detect errors.

To build, run and generate all plots in one step:

```bash
./run.sh
```

`make clean` removes the build files, the executable and the `output/` folder.

## Output

The fields are written in `output/` as raw binary files (`u.bin`, `v.bin`, `p.bin`; double precision, Fortran column-major order) together with `meta.txt`, which stores the simulation parameters (final time, grid size, Reynolds number, ...).

`plot.py` reads these files and saves the figures in `output/img/`:

```bash
python3 plot.py mag    # velocity magnitude + streamlines
python3 plot.py p      # pressure + isolines
python3 plot.py u      # u velocity
python3 plot.py v      # v velocity
```

The time shown in the titles and the domain size are taken from `meta.txt`. Options: `--dir` (folder with the `.bin` files), `--img` (folder for the images), `--t`, `--L` (override the values from `meta.txt`) and `--show` (open a window instead of only saving the PNG).

## Configuration

Parameters are set at compile time in `src/parameters.f90`, so the code must be rebuilt after changing them:

| Parameter | Description | Default |
|---|---|---|
| `Lx`, `Ly` | domain size | 1.0 |
| `Nx`, `Ny` | number of cells | 128 |
| `U0` | lid velocity | 1.0 |
| `nu`, `rho` | kinematic viscosity and density | 0.01, 1.0 |
| `dt` | time step | 0.0005 |
| `nsteps` | number of time steps | 20000 |

The tolerance and maximum number of iterations of the pressure solver (`p_tol`, `p_max_iter`) are defined in `src/pressure.f90`.

## Code structure

| File | Content |
|---|---|
| `main.f90` | time loop |
| `src/parameters.f90` | physical and numerical parameters |
| `src/variables.f90` | fields `u`, `v`, `p` |
| `src/boundary.f90` | velocity boundary conditions |
| `src/rhs.f90` | convection-diffusion right-hand side |
| `src/time_integration.f90` | RK4 step |
| `src/pressure.f90` | divergence, Poisson solver (Jacobi) and velocity correction |
| `src/output.f90` | binary fields and `meta.txt` |
