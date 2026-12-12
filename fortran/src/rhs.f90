module rhs
    use parameters
    implicit none

contains

    subroutine compute_rhs(u, v, dudt, dvdt)
        real(real64), intent(in)  :: u(0:,0:), v(0:,0:)
        real(real64), intent(out) :: dudt(0:,0:), dvdt(0:,0:)

        integer :: i, j
        real(real64) :: u_conv, v_conv, u_diff, v_diff

        dudt = 0.0_real64
        dvdt = 0.0_real64

        do j = 1, Ny - 1
            do i = 1, Nx - 1

                ! convection: u du/dx + v du/dy  (central differences)
                u_conv = u(i,j) * (u(i+1,j) - u(i-1,j)) / (2.0_real64*dx) &
                       + v(i,j) * (u(i,j+1) - u(i,j-1)) / (2.0_real64*dy)
                v_conv = u(i,j) * (v(i+1,j) - v(i-1,j)) / (2.0_real64*dx) &
                       + v(i,j) * (v(i,j+1) - v(i,j-1)) / (2.0_real64*dy)

                ! diffusion: nu * laplacian
                u_diff = nu * ((u(i+1,j) - 2.0_real64*u(i,j) + u(i-1,j)) / dx**2 &
                             + (u(i,j+1) - 2.0_real64*u(i,j) + u(i,j-1)) / dy**2)
                v_diff = nu * ((v(i+1,j) - 2.0_real64*v(i,j) + v(i-1,j)) / dx**2 &
                             + (v(i,j+1) - 2.0_real64*v(i,j) + v(i,j-1)) / dy**2)

                dudt(i,j) = -u_conv + u_diff
                dvdt(i,j) = -v_conv + v_diff

            end do
        end do
    end subroutine compute_rhs

end module rhs
