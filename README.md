# Lid-Driven Cavity Flow Simulation

This project numerically solves the **2D lid-driven cavity flow** using the **finite difference method**, with **Runge-Kutta** time integration and a **projection method** to enforce incompressibility through the pressure Poisson equation.

The same solver is provided in two implementations that use the same discretization and parameters, so their results can be compared directly:

| | [Python](python/) | [Fortran](fortran/) |
|---|---|---|
| Time integration | RK3 (Shu-Osher) or RK4 | RK4 |
| Pressure solver | Jacobi iteration (Numba, parallel) | Jacobi iteration |
| Output | `.npz` frames, PNG frames, MP4 videos | raw binary fields, PNG plots |
| Parameters | edited in the script | edited in `src/parameters.f90` (compile time) |

## Overview

The lid-driven cavity problem is a classic benchmark problem in computational fluid dynamics (CFD). It involves a square cavity where the top lid moves with a constant velocity, while all other walls remain stationary. The goal is to solve the incompressible Navier-Stokes equations to obtain the velocity and pressure fields.

### Default configuration

| Parameter | Value |
|---|---|
| Domain | $L_x = L_y = 1$ |
| Grid | $128 \times 128$ cells ($129 \times 129$ nodes) |
| Lid velocity | $U_0 = 1$ |
| Kinematic viscosity | $\nu = 0.01$ ($Re = U_0 L / \nu = 100$) |
| Density | $\rho = 1$ |
| Time step | $\Delta t = 5 \times 10^{-4}$ |
| Final time | $t = 10$ (20000 steps) |

### Key Features

- Finite difference discretization (second-order central differences)
- Runge-Kutta time integration of the convection-diffusion terms
- Projection method for incompressible flow
- Python implementation accelerated with Numba, with MP4 animations of the fields
- Fortran implementation with a Makefile (debug and release builds) and a plotting script

## Mathematical Formulation

### Equations Solved

- **Momentum Equation**

  $$\frac{\partial \mathbf{u}}{\partial t} + (\mathbf{u} \cdot \nabla)\mathbf{u} = -\frac{1}{\rho}\nabla p + \nu \nabla^2 \mathbf{u}$$

- **Continuity Equation (Incompressibility Constraint)**

  $$\nabla \cdot \mathbf{u} = 0$$

- **Projection Method**

  At each time step, the convection-diffusion terms are advanced with Runge-Kutta to obtain an intermediate velocity $\mathbf{u}^*$. It is then projected onto a divergence-free space by solving the **Pressure Poisson Equation**:

  $$\nabla^2 p = \frac{\rho}{\Delta t} \nabla \cdot \mathbf{u}^*$$

  and correcting the velocity:

  $$\mathbf{u}^{n+1} = \mathbf{u}^* - \frac{\Delta t}{\rho} \nabla p$$

### Boundary Conditions

- Top wall (moving lid): $u = 1$, $v = 0$
- Other walls: $u = 0$, $v = 0$
- Pressure: $\partial p / \partial n = 0$ on all walls, with $p = 0$ at the top-left corner as reference

## Repository Structure

```
.
├── python/     Python (Numba) implementation
├── fortran/    Fortran implementation
├── lid_driven_cavity.pdf    Detailed description of the method
├── LICENSE
└── README.md
```

Each folder contains its own README with the requirements and instructions to run it.

## References

- Jofre, L., Abdellatif, A., & Oyarzun, G. (2023). *RHEA: an open-source Reproducible Hybrid-architecture flow solver Engineered for Academia*. Journal of Open Source Software, 8(81), 4637.
- Moin, P. (2010). *Fundamentals of Engineering Numerical Analysis*. Cambridge University Press.
- Pope, S. B. (2000). *Turbulent Flows*. Cambridge University Press.
- Vermeire, B. C., Pereira, C. A., & Karbasian, H. (2020). *Computational Fluid Dynamics: An Open-Source Approach*. Concordia University.
- Hager, G., & Wellein, G. (2011). *Introduction to High Performance Computing for Scientists and Engineers*. CRC Press.
- Manneville, P. (2004). *Instabilities, Chaos and Turbulence: An Introduction to Nonlinear Dynamics and Complex Systems*. Imperial College Press.
