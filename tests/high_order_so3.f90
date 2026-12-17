program high_order_so3
  use bem_mstm_constants, only: init
  use bem_mstm_special, only: vcfunc, panel_factors, panel_coupling
  use bem_mstm_average, only: scattering_rotations
  use ieee_arithmetic, only: ieee_is_finite
  implicit none
  real(8) :: v(0:728), rot(4,0:600)
  ! Independent Clebsch-Gordan values for the nearly stretched pair (554,494),(174,143).
  ! One-sided recursion can give ~1e44 at J=644 for this input.
  real(8), parameter :: cg(5) = [4.02201105790001d-10, -5.0258690824819664d-5, &
       -.13136150832522822d0, -.1629072741138085d0, .08437555472321173d0]
  integer, parameter :: degrees(5) = [637,644,691,718,728]
  ! d^600 at cos(theta)=0.123 from Jacobi polynomials, indices (0,0),(2,0),(2,-2),(2,2).
  real(8), parameter :: expected(4) = [.007184326628044031d0,-.007171184332629505d0, &
       .006943830248894637d0,.0073719283040107764d0]
  ! The projected bullet uses orders through 440, hence 880 in SO(3).
  ! Check the large coupled degrees as well as the independent values below.
  call init(512)
  call check_panel(256,256,-256,256)
  call check_panel(0,0,1,1)
  call check_panel(0,123,0,123)
  call check_panel(61,188,-138,202)
  call init(880)
  call check_panel(156,880,-167,440)
  call check_panel(0,440,0,440)
  call check_panel(494,554,143,174)
  block
    real(8) :: extended(0:1320), angular(4,0:880)
    call vcfunc(156,880,-167,440,extended)
    if (.not.all(ieee_is_finite(extended)).or.abs(dot_product(extended,extended)-1d0)>1d-12) &
         error stop "invalid restricted high-order coupling"
    call scattering_rotations(-1d0,880,angular)
    if (.not.all(ieee_is_finite(angular)).or.maxval(abs(angular(:,880)-[1d0,0d0,1d0,0d0]))>1d-10) &
         error stop "invalid high-order backscatter rotation"
  end block
  call vcfunc(494,554,143,174,v)
  if (.not.all(ieee_is_finite(v))) error stop "nonfinite angular coupling"
  if (maxval(abs(v(degrees)-cg))>3d-13.or.abs(dot_product(v,v)-1d0)>3d-13) &
       error stop "incorrect high-order angular coupling"
  call scattering_rotations(.123d0,600,rot)
  if (.not.all(ieee_is_finite(rot)).or.maxval(abs(rot(:,600)-expected))>3d-12) &
       error stop "incorrect high-order rotation functions"
contains
  subroutine check_panel(m,n,k,l)
    integer,intent(in)::m,n,k,l
    integer::lo
    real(8)::ref(0:n+l),actual(0:n+l),factors(3,0:n+l)
    lo=max(abs(n-l),abs(m+k))
    call vcfunc(m,n,k,l,ref)
    call panel_factors(n,l,factors)
    call panel_coupling(m,n,k,l,factors,actual)
    if(.not.all(ieee_is_finite(actual(lo:))).or.maxval(abs(actual(lo:)-ref(lo:)))>1.d-11) &
       error stop "panel changed the angular coupling"
  end subroutine
end program
