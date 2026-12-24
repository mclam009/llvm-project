! RUN: %flang %flags %openmp_flags %s -o %t.exe
! RUN: %t.exe | FileCheck %s --match-full-lines

! Flang keeps the copies of a threadprivate variable in libomp's cache
! (__kmpc_threadprivate_cached). libomp makes the workers' copies of a variable
! with an initial value from a template of that value. After the initial
! thread's hard pause the next team's workers must still start from it, not
! from the primary thread's value at the time.

module threadprivate_hard_pause_m
  use omp_lib
  implicit none
  integer, save :: counter = 42
  !$omp threadprivate(counter)
contains
  ! Separate procedures: a hard pause leaves the thread number that a
  ! procedure asked for before it stale.
  subroutine set_primary(v)
    integer, intent(in) :: v
    counter = v
  end subroutine set_primary

  ! The sum of what ranks 1 to n-1 of a team of n find in their copies.
  integer function workers_sum(n)
    integer, intent(in) :: n
    integer :: s
    s = 0
    ! An atomic update: a reduction would take a critical lock.
    !$omp parallel num_threads(n) shared(s)
    if (omp_get_thread_num() /= 0) then
      !$omp atomic
      s = s + counter
      counter = 1000 + omp_get_thread_num()
    end if
    !$omp end parallel
    workers_sum = s
  end function workers_sum
end module threadprivate_hard_pause_m

program threadprivate_hard_pause
  use omp_lib
  use threadprivate_hard_pause_m
  implicit none
  integer :: status

  call omp_set_dynamic(.false.)
  call set_primary(5)
  print '(a,i0)', 'before the pause: ', workers_sum(4)
  call set_primary(6)
  status = omp_pause_resource_all(omp_pause_hard)
  print '(a,i0)', 'pause: ', status
  print '(a,i0)', 'after the pause: ', workers_sum(4)
end program threadprivate_hard_pause

! CHECK: before the pause: 126
! CHECK-NEXT: pause: 0
! CHECK-NEXT: after the pause: 126
