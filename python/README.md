# Lid-Driven Cavity: Python implementation

Finite difference solver for the 2D lid-driven cavity with RK3/RK4 time integration and a projection method. The computational kernels are compiled with [Numba](https://numba.pydata.org/) and run in parallel. See the [main README](../README.md) for the formulation and default parameters.

## Requirements

- Python 3
- `numpy`, `matplotlib`, `numba`, `imageio`, `imageio-ffmpeg` (the last one is needed to write the MP4 videos)

```bash
pip install numpy matplotlib numba imageio imageio-ffmpeg
```

## Usage

Run the script from this folder, since all paths are relative to the working directory:

```bash
cd python
python Lid_Driven_Cavity.py
```

The script:

1. Saves the mesh in `mesh.png`.
2. Runs the simulation and saves `u`, `v` and `p` every `save_interval` steps in `sim_data_npz/frame_XXXX.npz`.
3. Plots every frame in `velocity_magnitude/` (velocity magnitude and streamlines) and `pressure_isolines/` (pressure and isolines).
4. Builds `velocity_magnitude.mp4` and `pressure_isolines.mp4` from the frames.

If `sim_data_npz/` already contains `.npz` files, the simulation is skipped and only the post-processing is done. Delete that folder to run the simulation again.

## Configuration

Parameters are defined at the beginning of `main()` in `Lid_Driven_Cavity.py`:

| Parameter | Description | Default |
|---|---|---|
| `Lx`, `Ly` | domain size | 1.0 |
| `Nx`, `Ny` | number of cells | 128 |
| `dt` | time step | 0.0005 |
| `t_end` | final time | 10.0 |
| `method` | time integration: `'RK3'` or `'RK4'` | `'RK4'` |
| `save_interval` | steps between saved frames | 100 |
| `nu`, `rho` | kinematic viscosity and density | 0.01, 1.0 |

The pressure solver tolerance and maximum number of iterations are the `tol` and `max_iter` arguments of `pressure_poisson`.

## Numerical method

- Second-order central differences for convection and diffusion, on a collocated grid.
- RK3 (Shu-Osher form) or RK4 for the intermediate velocity.
- Pressure Poisson equation solved with Jacobi iterations (default tolerance `1e-6`, at most 1000 iterations) with Neumann boundary conditions.
- Velocity correction with the pressure gradient.
