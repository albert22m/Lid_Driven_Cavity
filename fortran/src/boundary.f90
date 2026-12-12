module boundary
    use parameters
    implicit none

contains

    subroutine apply_boundary_conditions(u, v)
        real(real64), intent(inout) :: u(0:,0:), v(0:,0:)

        ! u velocity
        u(0, :)  = 0.0_real64      ! left wall
        u(Nx, :) = 0.0_real64      ! right wall
        u(:, 0)  = 0.0_real64      ! bottom wall
        u(:, Ny) = U0              ! top lid

        ! v velocity
        v(0, :)  = 0.0_real64
        v(Nx, :) = 0.0_real64
        v(:, 0)  = 0.0_real64
        v(:, Ny) = 0.0_real64
    end subroutine apply_boundary_conditions

end module boundary
