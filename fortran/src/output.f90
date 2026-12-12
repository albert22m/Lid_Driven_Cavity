module output
    use parameters
    implicit none

contains

    subroutine write_field(filename, field)
        character(len=*), intent(in) :: filename
        real(real64), intent(in) :: field(0:,0:)
        integer :: unit

        open(newunit=unit, file=filename, access='stream', &
             form='unformatted', status='replace', action='write')
        write(unit) field
        close(unit)
    end subroutine write_field

    subroutine write_metadata(filename)
        character(len=*), intent(in) :: filename
        integer :: unit

        open(newunit=unit, file=filename, status='replace', action='write')
        write(unit, '(A,ES23.15)') 't_end = ', real(nsteps, real64) * dt
        write(unit, '(A,I0)')      'nsteps = ', nsteps
        write(unit, '(A,ES23.15)') 'dt = ', dt
        write(unit, '(A,I0)')      'Nx = ', Nx
        write(unit, '(A,I0)')      'Ny = ', Ny
        write(unit, '(A,ES23.15)') 'Lx = ', Lx
        write(unit, '(A,ES23.15)') 'Re = ', U0 * Lx / nu
        close(unit)
    end subroutine write_metadata

end module output
