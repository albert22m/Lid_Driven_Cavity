module time_integration
    use parameters
    use rhs
    implicit none
    private
    public :: init_time_integration, finalize_time_integration, rk4_step

    real(real64), allocatable :: k1u(:,:), k1v(:,:)
    real(real64), allocatable :: k2u(:,:), k2v(:,:)
    real(real64), allocatable :: k3u(:,:), k3v(:,:)
    real(real64), allocatable :: k4u(:,:), k4v(:,:)
    real(real64), allocatable :: us(:,:),  vs(:,:)

contains

    subroutine init_time_integration()
        allocate(k1u(0:Nx,0:Ny), k1v(0:Nx,0:Ny))
        allocate(k2u(0:Nx,0:Ny), k2v(0:Nx,0:Ny))
        allocate(k3u(0:Nx,0:Ny), k3v(0:Nx,0:Ny))
        allocate(k4u(0:Nx,0:Ny), k4v(0:Nx,0:Ny))
        allocate(us(0:Nx,0:Ny),  vs(0:Nx,0:Ny))
    end subroutine init_time_integration

    subroutine finalize_time_integration()
        deallocate(k1u, k1v, k2u, k2v, k3u, k3v, k4u, k4v, us, vs)
    end subroutine finalize_time_integration

    subroutine rk4_step(u, v)
        real(real64), intent(inout) :: u(0:,0:), v(0:,0:)

        call compute_rhs(u, v, k1u, k1v)
        us = u + 0.5_real64 * dt * k1u
        vs = v + 0.5_real64 * dt * k1v

        call compute_rhs(us, vs, k2u, k2v)
        us = u + 0.5_real64 * dt * k2u
        vs = v + 0.5_real64 * dt * k2v

        call compute_rhs(us, vs, k3u, k3v)
        us = u + dt * k3u
        vs = v + dt * k3v

        call compute_rhs(us, vs, k4u, k4v)

        u = u + dt / 6.0_real64 * (k1u + 2.0_real64*k2u + 2.0_real64*k3u + k4u)
        v = v + dt / 6.0_real64 * (k1v + 2.0_real64*k2v + 2.0_real64*k3v + k4v)
    end subroutine rk4_step

end module time_integration
