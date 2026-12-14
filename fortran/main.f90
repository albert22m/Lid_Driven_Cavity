program main
    use, intrinsic :: iso_fortran_env, only: int64
    use parameters
    use variables
    use boundary
    use output
    use time_integration
    use pressure
    implicit none

    integer, parameter :: print_interval = 1000
    integer :: n
    real(real64), allocatable :: div(:,:)
    integer(int64) :: c0, c1, rate

    call write_metadata('output/meta.txt')
    call allocate_fields()
    call init_time_integration()
    call init_pressure()
    allocate(div(0:Nx, 0:Ny))

    call apply_boundary_conditions(u, v)

    print *, "Lid Driven Cavity   Re =", U0 * Lx / nu
    print *, "steps =", nsteps, "  t_end =", real(nsteps, real64) * dt

    call system_clock(c0, rate)

    do n = 1, nsteps
        call rk4_step(u, v)
        call apply_boundary_conditions(u, v)
        call compute_divergence(u, v, div)
        call pressure_poisson(p, div)
        call correct_velocity(u, v, p)
        call apply_boundary_conditions(u, v)

        if (mod(n, print_interval) == 0) then
            write(*, '(A,I6,A,F8.4,A,ES10.3,A,ES10.3,A,ES10.3)') &
                'step ', n, '  t =', real(n, real64) * dt, &
                '  max|u| =', maxval(abs(u)), '  max|v| =', maxval(abs(v)), &
                '  E_k =', 0.5_real64 * sum(u**2 + v**2) * dx * dy
        end if
    end do

    call system_clock(c1)
    write(*, '(A,F10.2,A)') 'Elapsed time: ', real(c1 - c0, real64) / real(rate, real64), ' s'

    call write_field('output/u.bin', u)
    call write_field('output/v.bin', v)
    call write_field('output/p.bin', p)
    print *, "Final fields written to output/"

    deallocate(div)
    call finalize_pressure()
    call finalize_time_integration()
    call deallocate_fields()
end program main
