! Derived from MSTM by Daniel Mackowski, MIT license; see LICENSE.
! Upstream commit a0c982121cf9ac352531f4816639a07d814385bd.
module bem_mstm_constants
implicit none
real(8), allocatable :: bcof(:,:),fnr(:),invfnr(:)
integer :: initialized_order=0
contains
subroutine init(n)
integer,intent(in)::n
integer::nbc,i,j,last_sum
if(n<=initialized_order)return
initialized_order=n
nbc=2*n+4
if(allocated(bcof))deallocate(bcof,fnr,invfnr)
allocate(bcof(0:nbc,0:nbc),fnr(0:2*nbc),invfnr(1:2*nbc))
fnr(0)=0d0
do i=1,2*nbc
 fnr(i)=sqrt(dble(i))
 invfnr(i)=1d0/fnr(i)
enddo
! vcfunc couples degrees at most n and n/2 in the SO(3) contraction.
! Entries beyond their largest seed (2*(n+n/2)+1) are never read.
! Filling the far unused corner overflows binary64 above particle order 256.
! The matched recurrence at n>512 does not use large binomial seeds.
! Keep only bounded entries, including the rotation diagonal.
last_sum=merge(2*n,3*n+2,n>512)
bcof(0,0)=1d0
do i=0,nbc-1
 do j=i+1,min(nbc,last_sum-i)
  bcof(i,j)=fnr(i+j)*bcof(i,j-1)/fnr(j)
  bcof(j,i)=bcof(i,j)
 enddo
 if(2*(i+1)>last_sum)exit
 bcof(i+1,i+1)=fnr(2*i+2)*fnr(2*i+1)*bcof(i,i)/fnr(i+1)/fnr(i+1)
enddo
end subroutine
end module
module bem_mstm_special
use bem_mstm_constants
implicit none
contains
! The two angular momenta are constant throughout a panel. Only the
! magnetic orders change. Split 1/alpha(j) into a degree factor and
! sqrt(j+M)*sqrt(j-M), with M=m+k. gamma(j) = 1/alpha(j-1).
subroutine panel_factors(n,l,f)
 integer,intent(in)::n,l
 real(8),intent(out)::f(3,0:*)
 integer::j
 do j=abs(n-l)+1,n+l
    f(1,j)=2*j*fnr(2*j+1)*fnr(2*j-1)/(fnr(n-l+j)*fnr(l-n+j)*fnr(n+l-j+1)*fnr(n+l+j+1))
    f(2,j)=1d0/f(1,j)
    f(3,j)=0.5d0/(dble(j)*max(1,j-1))
 enddo
end subroutine

! Same two-endpoint normalization as matched_coupling, with no division
! in either recurrence. The inner sums only use lo:hi, including at a pole.
subroutine panel_coupling(m,n,k,l,f,v)
 integer,intent(in)::m,n,k,l
 real(8),intent(in)::f(3,0:*)
 real(8),intent(out)::v(0:n+l)
 integer::lo,hi,p,j,mk
 real(8)::up(0:n+l),b,r,ratio,center,shift,dx,prev,cur,peak,pair
 mk=m+k
 hi=n+l
 lo=max(abs(n-l),abs(mk))
 if(initialized_order<=512)then
!   The bounded binomial seeds are available. Match the switching
!   criterion in vcfunc and reuse its lower endpoint recurrence.
    v(hi)=bcof(n+m,l+k)*bcof(n-m,l-k)/bcof(n+n,l+l)
    if(lo==hi)return
    v(hi-1)=v(hi)*(l*m-k*n)*fnr(2*hi-1)/fnr(l)/fnr(n)/fnr(hi+mk)/fnr(hi-mk)
    peak=abs(v(hi))+abs(v(hi-1))
    shift=dble(mk)*(l-n)*(l+n+1)
    dx=dble(m-k)
    do j=hi,lo+2,-1
       b=(dx*j*(j-1)+shift)*f(3,j)
       prev=f(2,j)*fnr(j+mk)*fnr(j-mk)
       cur=f(1,j-1)*invfnr(j+mk-1)*invfnr(j-mk-1)
       v(j-2)=(b*v(j-1)-prev*v(j))*cur
       if(mod(hi-j,2)==1)then
          pair=abs(v(j-2))+abs(v(j-1))
          peak=max(peak,pair)
          if(pair<.01d0*peak)then
             if(j-2>lo)call vcfuncuprec(m,n,k,l,j-3,v)
             exit
          endif
       endif
    enddo
    return
 endif
 v(hi)=1d0
 if(lo==hi)return
 v(hi-1)=dble(l*m-k*n)*fnr(2*hi-1)/(fnr(l)*fnr(n)*fnr(hi+mk)*fnr(hi-mk))
 if(hi-lo>1)then
    center=dble(n)*(n+1)+dble(l)*(l+1)+2d0*m*k
    p=max(lo+1,min(hi-1,nint(sqrt(center+.25d0)-.5d0)))
    shift=dble(mk)*(l-n)*(l+n+1)
    dx=dble(m-k)
    prev=f(2,hi)*fnr(hi+mk)*fnr(hi-mk)
    do j=hi,p+1,-1
       b=(dx*j*(j-1)+shift)*f(3,j)
       cur=f(1,j-1)*invfnr(j+mk-1)*invfnr(j-mk-1)
       v(j-2)=(b*v(j-1)-prev*v(j))*cur
       if(abs(v(j-2))>1d100)v(j-2:hi)=v(j-2:hi)*1d-100
       prev=f(2,j-1)*fnr(j+mk-1)*fnr(j-mk-1)
    enddo
    up(lo)=1d0
    j=lo+1
    b=merge(dx*0.5d0,(dx*j*(j-1)+shift)*f(3,j),j==1)
    up(j)=b*f(1,j)*invfnr(j+mk)*invfnr(j-mk)
    do j=lo+2,p
       b=(dx*j*(j-1)+shift)*f(3,j)
       prev=f(2,j-1)*fnr(j+mk-1)*fnr(j-mk-1)
       cur=f(1,j)*invfnr(j+mk)*invfnr(j-mk)
       up(j)=cur*(b*up(j-1)-prev*up(j-2))
       if(abs(up(j))>1d100)up(lo:j)=up(lo:j)*1d-100
    enddo
    r=1d0/max(abs(up(p-1)),abs(up(p)))
    up(lo:p)=up(lo:p)*r
    r=1d0/max(abs(v(p-1)),abs(v(p)))
    v(p-1:hi)=v(p-1:hi)*r
    ratio=dot_product(up(p-1:p),v(p-1:p))/dot_product(up(p-1:p),up(p-1:p))
    v(lo:p-1)=ratio*up(lo:p-1)
 endif
 r=1d0/sqrt(dot_product(v(lo:hi),v(lo:hi)))
 v(lo:hi)=v(lo:hi)*r
end subroutine

! Two endpoint recursions meet in the oscillatory region. Fix their
! relative sign at two adjacent degrees (one may be a node), and use
! sum_J |<n m,l k|J,m+k>|^2=1 for the normalization.
subroutine matched_coupling(m,n,k,l,v)
 integer,intent(in)::m,n,k,l
 real(8),intent(out)::v(0:n+l)
 integer::lo,hi,p,w,mk
 real(8)::up(0:n+l),a,b,c,upper,lower,ratio,center
 mk=m+k
 hi=n+l
 lo=max(abs(n-l),abs(mk))
 v=0d0
 v(hi)=1d0
 if(lo==hi)return
 v(hi-1)=dble(l*m-k*n)*fnr(2*hi-1)/(fnr(l)*fnr(n)*fnr(hi+mk)*fnr(hi-mk))
 if(hi-lo>1)then
   center=dble(n)*(n+1)+dble(l)*(l+1)+2d0*m*k
   p=max(lo+1,min(hi-1,nint(sqrt(center+.25d0)-.5d0)))
   do w=hi,p+1,-1
     call recurrence(w,a,b,c)
     v(w-2)=(b*v(w-1)-v(w)/a)/c
     if(abs(v(w-2))>1d100)v(w-2:hi)=v(w-2:hi)*1d-100
   enddo
   up(lo)=1d0
   do w=lo+1,p
     call recurrence(w,a,b,c)
     up(w)=a*b*up(w-1)
     if(w>lo+1)up(w)=up(w)-a*c*up(w-2)
     if(abs(up(w))>1d100)up(lo:w)=up(lo:w)*1d-100
   enddo
   lower=max(abs(up(p-1)),abs(up(p)))
   upper=max(abs(v(p-1)),abs(v(p)))
   up(lo:p)=up(lo:p)/lower
   v(p-1:hi)=v(p-1:hi)/upper
   ratio=dot_product(up(p-1:p),v(p-1:p))/dot_product(up(p-1:p),up(p-1:p))
   v(lo:p-1)=ratio*up(lo:p-1)
 endif
 v(lo:hi)=v(lo:hi)/sqrt(dot_product(v(lo:hi),v(lo:hi)))
contains
 subroutine recurrence(j,alpha,beta,gamma)
   integer,intent(in)::j
   real(8),intent(out)::alpha,beta,gamma
   alpha=2*j*fnr(2*j+1)*fnr(2*j-1)/(fnr(j+mk)*fnr(j-mk)*fnr(n-l+j)*fnr(l-n+j)*fnr(hi-j+1)*fnr(hi+j+1))
   if(j==1)then
     beta=.5d0*(m-k)
   else
     beta=(dble(m-k)*j*(j-1)-dble(mk)*n*(n+1)+dble(mk)*l*(l+1))/(2d0*j*(j-1))
   endif
   gamma=0d0
   if(j>lo+1)gamma=fnr(j-mk-1)*fnr(j+mk-1)*fnr(l-n+j-1)*fnr(n-l+j-1)*fnr(hi-j+2)*fnr(hi+j)/(2d0*(j-1)*fnr(2*j-3)*fnr(2*j-1))
 end subroutine
end subroutine

         subroutine vcfunc(m,n,k,l,vcn)
         use bem_mstm_constants
         implicit none
         integer :: m,n,k,l,wmax,wmin,w,mk
         real(8) :: vcn(0:n+l),t1,t2,t3,vcmax,vctest,rat
         if(initialized_order>512)then
            call matched_coupling(m,n,k,l,vcn)
            return
         endif
         vcn=0.d0
         wmax=n+l
         wmin=max(abs(n-l),abs(m+k))
         vcn(wmax)=bcof(n+m,l+k)*bcof(n-m,l-k)/bcof(n+n,l+l)
         if(wmin.eq.wmax) return
         vcn(wmax-1)=vcn(wmax)*(l*m-k*n)*fnr(2*(l+n)-1)/fnr(l)/fnr(n)&
        &  /fnr(n+l+m+k)/fnr(n+l-m-k)
         if(wmin.eq.wmax-1) return
         mk=m+k
         vcmax=abs(vcn(wmax))+abs(vcn(wmax-1))
!
!  a downwards recurrence is used initially
!
         do w=wmax,wmin+2,-1
            t1=2*w*fnr(w+w+1)*fnr(w+w-1)/(fnr(w+mk)*fnr(w-mk)&
        &     *fnr(n-l+w)*fnr(l-n+w)*fnr(n+l-w+1)*fnr(n+l+w+1))
            t2=dble((m-k)*w*(w-1)-mk*n*(n+1)+mk*l*(l+1))&
        &    /dble(2*w*(w-1))
            t3=fnr(w-mk-1)*fnr(w+mk-1)*fnr(l-n+w-1)*fnr(n-l+w-1)&
        &     *fnr(n+l-w+2)*fnr(n+l+w)/(dble(2*(w-1))*fnr(2*w-3)&
        &     *fnr(2*w-1))
            vcn(w-2)=(t2*vcn(w-1)-vcn(w)/t1)/t3
            if(mod(wmax-w,2).eq.1) then
               vctest=abs(vcn(w-2))+abs(vcn(w-1))
               vcmax=max(vcmax,vctest)
               rat=vctest/vcmax
!
!  if/when the coefficients start to decrease in magnitude, an upwards recurrence takes over
!
               if(rat.lt.0.01d0) exit
            endif
         enddo
         if(w-2.gt.wmin) then
            wmax=w-3
            call vcfuncuprec(m,n,k,l,wmax,vcn)
         endif
         end subroutine vcfunc

         subroutine vcfuncuprec(m,n,k,l,wmax,vcn)
         use bem_mstm_constants
         implicit none
         integer :: m,n,k,l,wmax,w,mk,nl,m1,n1,l1,k1,w1,w2
         real(8) :: vcn(0:n+l),t1,t2,t3,vc1
         mk=abs(m+k)
         nl=abs(n-l)
         if(nl.ge.mk) then
            w=nl
            if(n.ge.l) then
               m1=m
               n1=n
               l1=l
               k1=k
            else
               m1=k
               n1=l
               k1=m
               l1=n
            endif
            vc1=(-1)**(k1+l1)*bcof(l1+k1,w-m1-k1) &
               *bcof(l1-k1,w+m1+k1)/bcof(l1+l1,w+w+1)
         else
            w=mk
            if(m+k.ge.0) then
               vc1=(-1)**(n+m)*bcof(n-l+w,l-k)*bcof(l-n+w,n-m) &
                  /bcof(w+w+1,n+l-w)
            else
               vc1=(-1)**(l+k)*bcof(n-l+w,l+k)*bcof(l-n+w,n+m) &
                 /bcof(w+w+1,n+l-w)
            endif
         endif
         w1=w
         vcn(w)=vc1
         w=w1+1
         mk=m+k
         w2=min(wmax,n+l)
         if(w2.gt.w1) then
            t1=2*w*fnr(w+w+1)*fnr(w+w-1)/(fnr(w+mk)*fnr(w-mk) &
              *fnr(n-l+w)*fnr(l-n+w)*fnr(n+l-w+1)*fnr(n+l+w+1))
            if(w1.eq.0) then
               t2=.5*dble(m-k)
            else
               t2=dble((m-k)*w*(w-1)-mk*n*(n+1)+mk*l*(l+1)) &
                 /dble(2*w*(w-1))
            endif
            vcn(w)=t1*t2*vcn(w1)
         endif
         do w=w1+2,w2
            t1=2*w*fnr(w+w+1)*fnr(w+w-1)/(fnr(w+mk)*fnr(w-mk) &
              *fnr(n-l+w)*fnr(l-n+w)*fnr(n+l-w+1)*fnr(n+l+w+1))
            t2=dble((m-k)*w*(w-1)-mk*n*(n+1)+mk*l*(l+1)) &
             /dble(2*w*(w-1))
            t3=fnr(w-mk-1)*fnr(w+mk-1)*fnr(l-n+w-1)*fnr(n-l+w-1) &
              *fnr(n+l-w+2)*fnr(n+l+w)/(dble(2*(w-1))*fnr(2*w-3) &
              *fnr(2*w-1))
            vcn(w)=t1*(t2*vcn(w-1)-t3*vcn(w-2))
         enddo
         end subroutine vcfuncuprec

         subroutine rotcoef(cbe,kmax,nmax,dc)
         use bem_mstm_constants
         implicit none
         integer :: kmax,nmax,k,m,sin,n,knmax,nn1,kn,im,m1
         real(8) :: cbe,sbe,dc(-kmax:kmax,0:nmax*(nmax+2)),cbe2,sbe2,dk0(-nmax-1:nmax+1),&
                    dk01(-nmax-1:nmax+1),sben,dkt,fmn,dkm0,dkm1,dkn1
!if(light_up) then
!write(*,'('' rot1 '',3es13.5)') cbe
!call flush(6)
!endif
         dc=0.d0
         if(abs(cbe).ge.1.d0) then
            sbe=0.d0
         else
            sbe=dsqrt(abs((1.d0+cbe)*(1.d0-cbe)))
         endif
         cbe2=.5d0*(1.d0+cbe)
         sbe2=.5d0*(1.d0-cbe)
         sin=1
         dk0(0)=1.d0
         sben=1.d0
         dc(0,0)=1.d0
         dk01(0)=0.d0
!if(light_up) then
!write(*,'('' rot2 '',3es13.5)') cbe,sbe
!call flush(6)
!endif
         do n=1,nmax
            knmax=min(n,kmax)
            nn1=n*(n+1)
            sin=-sin
            sben=sben*sbe/2.d0
            if(sben.lt.1.d-30) sben=0.d0
            dk0(n)=sin*sben*bcof(n,n)
            dk0(-n)=sin*dk0(n)
            dk01(n)=0.d0
            dk01(-n)=0.d0
            dc(0,nn1+n)=dk0(n)
            dc(0,nn1-n)=dk0(-n)
!if(light_up.and.abs(cbe).gt.0.99999d0) then
!write(*,'('' rot2b '',i5,3es13.5)') n,sben
!call flush(6)
!endif
            do k=-n+1,n-1
               kn=nn1+k
               dkt=dk01(k)
               dk01(k)=dk0(k)
               dk0(k)=(cbe*dble(n+n-1)*dk01(k)-fnr(n-k-1)*fnr(n+k-1)*dkt)&
                     /(fnr(n+k)*fnr(n-k))
               dc(0,kn)=dk0(k)
            enddo
            im=1
            do m=1,knmax
               im=-im
               fmn=1.d0/fnr(n-m+1)/fnr(n+m)
               m1=m-1
               dkm0=0.d0
               do k=-n,n
                  kn=nn1+k
                  dkm1=dkm0
                  dkm0=dc(m1,kn)
                  if(k.eq.n) then
                     dkn1=0.d0
                  else
                     dkn1=dc(m1,kn+1)
                  endif
                  dc(m,kn)=(fnr(n+k)*fnr(n-k+1)*cbe2*dkm1 &
                          -fnr(n-k)*fnr(n+k+1)*sbe2*dkn1  &
                          -dble(k)*sbe*dc(m1,kn))*fmn
                  dc(-m,nn1-k)=dc(m,kn)*(-1)**(k)*im
               enddo
            enddo
         enddo
!if(light_up) then
!write(*,'('' rot3 '',3es13.5)') cbe
!call flush(6)
!endif
         end subroutine rotcoef

end module
