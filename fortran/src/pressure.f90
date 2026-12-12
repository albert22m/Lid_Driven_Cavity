module pressure
    use parameters
    implicit none
    private
    public :: init_pressure, finalize_pressure
    public :: compute_divergence, pressure_poisson, correct_velocity

    ! Jacobi solver for the pressure Poisson equation
    integer, parameter      :: p_max_iter = 1000
    real(real64), parameter :: p_tol      = 1.0e-6_real64

    real(real64), allocatable :: p_new(:,:)

contains

    subroutine init_pressure()
        allocate(p_new(0:Nx, 0:Ny))
        p_new = 0.0_real64
    end subroutine init_pressure

    subroutine finalize_pressure()
        deallocate(p_new)
    end subroutine finalize_pressure

    subroutine compute_divergence(u, v, div)
        real(real64), intent(in)  :: u(0:,0:), v(0:,0:)
        real(real64), intent(out) :: div(0:,0:)

        integer :: i, j

        div = 0.0_real64

        do j = 1, Ny - 1
            do i = 1, Nx - 1
                div(i,j) = (u(i+1,j) - u(i-1,j)) / (2.0_real64*dx) &
                         + (v(i,j+1) - v(i,j-1)) / (2.0_real64*dy)
            end do
        end do
    end subroutine compute_divergence


    subroutine pressure_poisson(p, div)
        real(real64), intent(inout) :: p(0:,0:)
        real(real64), intent(in)    :: div(0:,0:)

        real(real64) :: dx2, dy2, denom, diff, res
        integer :: it, i, j

        dx2   = dx * dx
        dy2   = dy * dy
        denom = 2.0_real64 * (dx2 + dy2)

        do it = 1, p_max_iter
            res = 0.0_real64

            ! Jacobi iteration
            do j = 1, Ny - 1
                do i = 1, Nx - 1
                    diff = (dy2 * (p(i+1,j) + p(i-1,j)) &
                          + dx2 * (p(i,j+1) + p(i,j-1)) &
                          - rho * dx2 * dy2 * div(i,j) / dt) / denom - p(i,j)
                    p_new(i,j) = p(i,j) + diff
                    res = res + diff * diff
                end do
            end do

            ! Neumann boundary conditions (dp/dn = 0)
            p_new(0, :)  = p_new(1, :)
            p_new(Nx, :) = p_new(Nx-1, :)
            p_new(:, 0)  = p_new(:, 1)
            p_new(:, Ny) = p_new(:, Ny-1)

            ! Pressure reference
            p_new(0, Ny) = 0.0_real64

            res = sqrt(res) / real((Nx+1) * (Ny+1), real64)

            p = p_new

            if (res < p_tol) exit
        end do
    end subroutine pressure_poisson


    subroutine correct_velocity(u, v, p)
        real(real64), intent(inout) :: u(0:,0:), v(0:,0:)
        real(real64), intent(in)    :: p(0:,0:)

        integer :: i, j

        do j = 1, Ny - 1
            do i = 1, Nx - 1
                u(i,j) = u(i,j) - dt / rho * (p(i+1,j) - p(i-1,j)) / (2.0_real64*dx)
                v(i,j) = v(i,j) - dt / rho * (p(i,j+1) - p(i,j-1)) / (2.0_real64*dy)
            end do
        end do
    end subroutine correct_velocity

end module pressure
