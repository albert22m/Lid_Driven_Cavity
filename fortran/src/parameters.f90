module parameters
    use, intrinsic :: iso_fortran_env, only: real64
    implicit none

    real(real64), parameter :: Lx = 1.0_real64, Ly = 1.0_real64
    real(real64), parameter :: U0 = 1.0_real64
    real(real64), parameter :: nu = 0.01_real64
    real(real64), parameter :: dt = 0.0005_real64
    real(real64), parameter :: rho = 1.0_real64

    integer, parameter :: nsteps = 20000
    integer, parameter :: Nx = 128, Ny = 128
    real(real64), parameter :: dx = Lx / Nx, dy = Ly / Ny
end module parameters
