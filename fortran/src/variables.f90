module variables
    use parameters
    implicit none

    real(real64), allocatable :: u(:,:), v(:,:), p(:,:)

contains

    subroutine allocate_fields()
        allocate(u(0:Nx, 0:Ny))
        allocate(v(0:Nx, 0:Ny))
        allocate(p(0:Nx, 0:Ny))

        u = 0.0_real64
        v = 0.0_real64
        p = 0.0_real64
    end subroutine allocate_fields

    subroutine deallocate_fields()
        deallocate(u, v, p)
    end subroutine deallocate_fields

end module variables
