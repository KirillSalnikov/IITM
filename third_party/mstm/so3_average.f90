! Derived from MSTM by Daniel Mackowski, MIT license; see LICENSE.
! Upstream commit a0c982121cf9ac352531f4816639a07d814385bd.
#ifndef BEM_SO3_STORAGE_KIND
#define BEM_SO3_STORAGE_KIND 8
#endif
module bem_mstm_average
use bem_mstm_special
implicit none
#ifdef IITM_BLAS_SO3
integer,parameter::batch=32
#else
integer,parameter::batch=12
#endif
abstract interface
 subroutine degree_reader(path,order,vmax,offset,phase,coeff)
  character(*),intent(in)::path
  integer,intent(in)::order,vmax
  integer(8),intent(in)::offset(-order:,-vmax:,:)
  complex(8),intent(in)::phase(:)
  complex(8),intent(out)::coeff(:,:,:)
 end subroutine
end interface
contains
subroutine coefficients(nodr,tc,sm,cyclic_order,compact_rows,read_degree,input_path,mirror_polarization,vertical_pairs,azimuth_limit,azimuth_batch)
         integer,intent(in)::nodr,cyclic_order
         integer,optional,intent(in)::azimuth_limit,azimuth_batch
         integer::mcap
         logical,optional,intent(in)::compact_rows,mirror_polarization,vertical_pairs
         logical::single_incident,paired,progress,d6h
         character(16)::progress_env
         integer::vfirst,step,npositive,partner,ku0
         procedure(degree_reader),optional::read_degree
         character(*),optional,intent(in)::input_path
         complex(BEM_SO3_STORAGE_KIND),optional,intent(inout)::tc(:,:,:,:)
         integer::row_index(nodr*(nodr+2)),counts(0:cyclic_order-1),sector
         real(8),intent(out)::sm(4,4,0:2*nodr)
         complex(8),parameter::ci=(0d0,1d0)
         integer::nodrw,nblk,n,m,l,k,p,p1,kl,mn,w,u,v,t,tn,slot,first,last,nv, &
             ku,ik,ik1,n1,n1s,n1e,ns,n1max,m1,in,i,lo,hi
         complex(8)::a,b,phase(nodr),pp(nodr)
         complex(8),allocatable::am(:,:,:,:),panel(:,:,:,:,:),dm(:,:,:,:,:,:),fm(:,:,:,:,:)
         complex(8)::aw(0:2,-1:1,0:2*nodr),bw(0:2,-1:1,0:2*nodr),cw(0:2*nodr),dw(0:2*nodr)
         real(8)::vc(0:4*nodr+2),fl,fl2

#ifdef IITM_BLAS_SO3
         integer::vmax,vq,lstart,ldpanel,qlo,qhi,qend,qspan
         integer(8)::count_l
         integer(8),allocatable::degree_offset(:,:,:)
         complex(8),allocatable::packed_degree(:,:,:),conjpanel(:,:,:,:,:)
         complex(8)::sum1,sum2
         real(8)::coupling(nodr),factors(3,0:3*nodr)
#endif
         call get_environment_variable('IITM_SO3_PROGRESS',progress_env)
         progress=trim(progress_env)=='1'
         paired=.false.
         if(present(vertical_pairs))paired=vertical_pairs
         single_incident=.false.
         if(present(mirror_polarization))single_incident=mirror_polarization
         if(single_incident.and.(.not.present(read_degree).or.modulo(cyclic_order,2)/=0)) &
           error stop "mirror polarization requires native even-order sectors"
         if(paired.and.(.not.present(read_degree).or.cyclic_order/=6)) &
           error stop 'vertical pairing requires native sixfold blocks'
         d6h=paired.and.single_incident
         ku0=merge(2,1,d6h)
         mcap=nodr
         if(present(azimuth_limit))then
            if(azimuth_limit>0.and.(.not.paired.or.d6h))error stop 'restricted basis requires vertical pairing'
            if(azimuth_limit>0)mcap=min(nodr,azimuth_limit)
         endif
         nodrw=2*nodr
         nblk=nodr*(nodr+2)
         row_index=[(i,i=1,nblk)]
         if(present(tc).eqv.present(read_degree))error stop "choose one T matrix input"
         if(present(compact_rows))then
           if(compact_rows)then
             counts=0
             do l=1,nodr
               do m=-l,l
                 sector=modulo(m,cyclic_order); counts(sector)=counts(sector)+1
                 row_index(l*(l+1)+m)=counts(sector)
               enddo
             enddo
             if(size(tc,2)/=maxval(counts))error stop 'wrong compact row count'
           endif
         endif
         call init(nodrw)
         sm=0d0
         do l=1,nodr
            phase(l)=ci**l*fnr(2*l+1)
            pp(l)=-0.5d0*ci**(l+1)*fnr(2*l+1)
         enddo
         if(present(tc))then
!        Convert the incident polarization basis with contiguous row accesses.
!$omp parallel do schedule(dynamic) private(m,kl,mn,p,a,b)
         do l=1,nodr
            do m=-l,l
               kl=l*(l+1)+m
               do mn=1,size(tc,2)
                  do p=1,2
                     a=tc(p,mn,1,kl)*pp(l)
                     b=tc(p,mn,2,kl)*pp(l)
                     tc(p,mn,1,kl)=a-b
                     tc(p,mn,2,kl)=-a-b
                  enddo
               enddo
            enddo
         enddo
!$omp end parallel do
         endif

         allocate(dm(nodr,nodr,2,2,ku0:3,-nodr-1:nodr+1))
         allocate(panel(nodr,2,2,-nodr-1:nodr+1,batch),am(2,2,nodr,batch))
#ifdef IITM_BLAS_SO3
         allocate(conjpanel(nodr,2,2,-nodr-1:nodr+1,batch))
         ldpanel=4*nodr*(2*nodr+3)
#endif
         dm=0d0
#ifdef IITM_BLAS_SO3
!        Place all incident degrees for an (n,t,v) triple next to each other.
!        The same rows are then read many times for different total degrees w.
         vmax=2*nodr/cyclic_order
         allocate(degree_offset(-nodr:nodr,-vmax:vmax,nodr))
         qend=2*mcap/cyclic_order
         qspan=2*vmax+1
         if(present(azimuth_limit))then
!           Different v contribute independent outer products to dm. Only
!           the paired +/- v need to be resident together, never all v.
            if(azimuth_limit>0)qspan=8
         endif
!        For D6h the helicity accumulator is shared by all batches. Only
!        the input coefficients for the present nonnegative v/6 are live.
         if(d6h.and.present(azimuth_batch))then
            if(azimuth_batch>0)qspan=azimuth_batch
         endif
         do qlo=merge(0,-vmax,paired),qend,qspan
         qhi=min(qend,qlo+qspan-1)
         if(progress.and.qspan<=qend)then
            write(*,'(A,I0,A,I0,A,I0)') 'SO3 azimuth groups ',qlo,'..',qhi,'/',qend
            flush(6)
         endif
         degree_offset=-int(nodr,8)-1
         count_l=0
         do n=1,nodr
          do vq=qlo,qhi
           v=vq*cyclic_order
           do t=-min(n,mcap),min(n,mcap)
            if(abs(t-v)>mcap)cycle
            lstart=max(1,abs(t-v))
            degree_offset(t,vq,n)=count_l+1-lstart
            count_l=count_l+max(0,nodr-lstart+1)
           enddo
          enddo
         enddo
         allocate(packed_degree(2,merge(1,2,single_incident),count_l))
         if(present(read_degree))then
            if(.not.present(input_path))error stop 'missing degree input path'
            call read_degree(input_path,nodr,vmax,degree_offset,pp,packed_degree)
         else
!$omp parallel do schedule(dynamic) private(vq,v,t,tn,l,kl)
         do n=1,nodr
          do vq=-vmax,vmax
           v=vq*cyclic_order
           do t=-n,n
            tn=n*(n+1)+t
            do l=max(1,abs(t-v)),nodr
             kl=l*(l+1)+t-v
             packed_degree(:,:,degree_offset(t,vq,n)+l)=tc(:,row_index(tn),:,kl)
            enddo
           enddo
          enddo
         enddo
!$omp end parallel do
         endif
#endif
         do w=0,nodrw
            last=(w/cyclic_order)*cyclic_order
            vfirst=merge(0,-last,paired)
#ifdef IITM_BLAS_SO3
            if(paired)then
               vfirst=qlo*cyclic_order
               last=min(last,qhi*cyclic_order)
               if(last<vfirst)cycle
            endif
#endif
            step=merge(batch/2,batch,paired.and..not.d6h)
            do first=vfirst,last,step*cyclic_order
               npositive=min(step,(last-first)/cyclic_order+1)
               nv=npositive
               if(paired.and..not.d6h)nv=2*npositive-merge(1,0,first==0)
!              Reuse the second coupling coefficient across all v in a batch.
#ifdef IITM_BLAS_SO3
!$omp parallel do schedule(dynamic) private(slot,v,t,tn,l,m,k,u,lo,hi,vc,am,kl,fl,sum1,sum2,coupling,partner,factors)
#else
!$omp parallel do schedule(dynamic) private(slot,v,t,tn,l,m,k,u,lo,hi,vc,am,kl,fl)
#endif
               do n=max(1,w-nodr),nodr
                  lo=max(1,abs(w-n))
                  hi=min(nodr,w+n)
#ifdef IITM_BLAS_SO3
                  if(paired)call panel_factors(w,n,factors)
#endif
                  am(:,:,lo:hi,1:npositive)=0d0
                  do slot=1,npositive
                     v=first+(slot-1)*cyclic_order
                     do t=-min(n,mcap),min(n,mcap)
!                       No incident degree exists when |v-t| exceeds hi.
!                       Skip the empty sum before seeding the recurrence.
                        if(abs(v-t)>min(hi,mcap))cycle
                        tn=n*(n+1)+t
#ifdef IITM_BLAS_SO3
                        if(paired)then
                           call panel_coupling(v,w,-t,n,factors,vc)
                        else
#endif
                           call vcfunc(v,w,-t,n,vc)
#ifdef IITM_BLAS_SO3
                        endif
#endif
#ifdef IITM_BLAS_SO3
                        if(single_incident)then
                          do l=max(lo,abs(v-t)),hi
                            am(:,2,l,slot)=am(:,2,l,slot)+vc(l)*packed_degree(:,1,degree_offset(t,v/cyclic_order,n)+l)
                          enddo
                        else
                          do l=max(lo,abs(v-t)),hi
                            am(:,:,l,slot)=am(:,:,l,slot)+vc(l)*packed_degree(:,:,degree_offset(t,v/cyclic_order,n)+l)
                          enddo
                        endif
#else
                        do l=max(lo,abs(v-t)),hi
                          kl=l*(l+1)+t-v
                          am(:,:,l,slot)=am(:,:,l,slot)+vc(l)*tc(:,row_index(tn),:,kl)
                        enddo
#endif
                     enddo
                  enddo
#ifdef IITM_BLAS_SO3
!                    ip = mod(l + n + op,2) for the native mirror-parity sectors.
!                    This sign is constant throughout the sum over azimuth t.
                  if(single_incident.and..not.d6h)then
                    do slot=1,nv
                      do l=lo,hi
                        fl=merge(1d0,-1d0,modulo(l+n,2)==1)
                        am(1,1,l,slot)= fl*am(1,2,l,slot)
                        am(2,1,l,slot)=-fl*am(2,2,l,slot)
                      enddo
                    enddo
                  endif
#endif
!                 Let P denote panel(n,p,k,u,v). Horizontal parity and
!                 C(w,-a;n,-b|l)=(-1)^(w+n+l) C(w,a;n,b|l) imply
!                 P(p,1,-u,v)=(-1)^(w+p) P(p,2,u,v). Vertical reflection
!                 then gives P(p,k,u,-v)=(-1)^w P(p,k,u,v). Their outer
!                 products agree, so only k=2 and v>=0 need contraction.
                  do k=ku0,2
                     do m=-n,n
                        u=m-(2*k-3)
                        if(abs(u)>w)cycle
#ifdef IITM_BLAS_SO3
                        if(paired)then
                           call panel_coupling(-u,w,m,n,factors,vc)
                        else
#endif
                           call vcfunc(-u,w,m,n,vc)
#ifdef IITM_BLAS_SO3
                        endif
#endif
#ifdef IITM_BLAS_SO3
                        do l=lo,hi
                           coupling(l)=-(-1)**l*vc(l)/dble(2*l+1)
                        enddo
                        do slot=1,npositive
                           sum1=0;sum2=0
                           do l=lo,hi
                              sum1=sum1+am(1,k,l,slot)*coupling(l)
                              sum2=sum2+am(2,k,l,slot)*coupling(l)
                           enddo
                           panel(n,1,k,u,slot)=phase(n)*sum1
                           panel(n,2,k,u,slot)=phase(n)*sum2
                           conjpanel(n,:,k,u,slot)=conjg(panel(n,:,k,u,slot))
!                          C6v vertical reflection swaps incident helicities.
!                          Reversing all orders in the two CG factors gives
!                          the same (-1)^(w+n+l) twice. Only the outgoing
!                          polarization sign survives. v=0 is not doubled.
                           if(d6h)then
!                            GEMM doubles each v pair. The v=0 term is unique.
                             if(first==0.and.slot==1)conjpanel(n,:,k,u,slot)=0.5d0*conjpanel(n,:,k,u,slot)
                           else if(paired.and.(first/=0.or.slot>1))then
                             partner=npositive+slot-merge(1,0,first==0)
                             panel(n,1,3-k,-u,partner)=-panel(n,1,k,u,slot)
                             panel(n,2,3-k,-u,partner)= panel(n,2,k,u,slot)
                             conjpanel(n,:,3-k,-u,partner)=conjg(panel(n,:,3-k,-u,partner))
                           endif
                        enddo
#else
                        panel(n,:,k,u,1:nv)=0d0
                        do l=lo,hi
                           fl=-(-1)**l*vc(l)/dble(2*l+1)
                           do slot=1,nv
                              panel(n,:,k,u,slot)=panel(n,:,k,u,slot)+am(:,k,l,slot)*fl
                           enddo
                        enddo
                        panel(n,:,k,u,1:nv)=phase(n)*panel(n,:,k,u,1:nv)
#endif
                     enddo
                  enddo
               enddo
!$omp end parallel do
!              Each u owns a disjoint slice. Keep n1 contiguous in the outer
!              products and accumulate directly into one shared tensor.
!$omp parallel do schedule(dynamic) private(ku,ik,ik1,ns,n1s,p,p1,n,n1,slot,a,partner)
               do u=-min(w,nodr+1),min(w,nodr+1)
                  do ku=ku0,3
                     if(d6h.and.ku==3.and.u<0)cycle
                     ik=merge(1,2,ku==1)
                     ik1=merge(2,1,ku==2)
                     ns=max(1,w-nodr,abs(u+2*ik-3))
                     n1s=max(1,w-nodr,abs(u+2*ik1-3))
                     do p=1,2
                        do p1=1,2
#ifdef IITM_BLAS_SO3
                           if(ns<=nodr.and.n1s<=nodr)then
                             a=dcmplx(-2*w-1)
                             partner=u
                             if(d6h)then
                                a=2d0*a
                                if(ku==3)then
                                   partner=-u
                                   ik1=2
                                   if(mod(w+p1,2)==1)a=-a
                                endif
                             endif
#ifdef SCIPY_BLAS
                             call scipy_zgemm('N','T',nodr-n1s+1,nodr-ns+1,nv,a, &
#else
                             call zgemm('N','T',nodr-n1s+1,nodr-ns+1,nv,a, &
#endif
                               conjpanel(n1s,p1,ik1,partner,1),ldpanel,panel(ns,p,ik,u,1),ldpanel, &
                               (1d0,0d0),dm(n1s,ns,p1,p,ku,u),nodr)
                           endif
#else
                           do n=ns,nodr
                              do slot=1,nv
                                 a=-dble(2*w+1)*panel(n,p,ik,u,slot)
                                 do n1=n1s,nodr
                                    dm(n1,n,p1,p,ku,u)=dm(n1,n,p1,p,ku,u)+a*conjg(panel(n1,p1,ik1,u,slot))
                                 enddo
                              enddo
                           enddo
#endif
                        enddo
                     enddo
                  enddo
               enddo
!$omp end parallel do
            enddo
            if(progress.and.(mod(w,8)==0.or.w==nodrw))then
               write(*,'(A,I0,A,I0)') 'SO3 coupled degree ',w,'/',nodrw
               flush(6)
            endif
         enddo
#ifdef IITM_BLAS_SO3
         deallocate(packed_degree)
         enddo
         deallocate(degree_offset,conjpanel)
#endif
         deallocate(am,panel)
!        The opposite cross-helicity block is the signed adjoint.
         if(d6h)then
!$omp parallel do schedule(static) private(p,p1)
            do u=1,nodr+1
               do p=1,2
                  do p1=1,2
                     dm(:,:,p1,p,3,-u)=(-1)**(p+p1)*conjg(transpose(dm(:,:,p,p1,3,u)))
                  enddo
               enddo
            enddo
!$omp end parallel do
         endif
         allocate(fm(3,nodr,2,nodr,2))
            aw=0.d0
            bw=0.d0
            cw=0.d0
            dw=0.d0
            !$omp parallel do schedule(dynamic) private(n,n1,n1s,n1e,k,p,p1,u,m,ik,ns,n1max,m1,in,i,fl,fl2) private(vc,fm)
            do w=0,nodrw
               do n=1,nodr
                  n1s=max(1,abs(n-w))
                  n1e=min(nodr,n+w)
                  do n1=n1s,n1e
                     do k=1,3
                        do p=1,2
                           do p1=1,2
                              fm(k,n,p,n1,p1)=0.
                           enddo
                        enddo
                     enddo
                  enddo
               enddo
               do u=-nodr-1,nodr+1
                  do k=2*ku0-3,1,2
                     m=u+k
                     ik=(k+1)/2+1
                     ns=max(1,abs(m))
                     do n=ns,nodr
                        n1max=min(w+n,nodr)
                        call vcfunc(m,n,0,w,vc)
                        do n1=ns,nodr
                           if((n+n1.lt.w).or.(abs(n-n1).gt.w)) cycle
                           fl=-(-1)**n*vc(n1)*fnr(w+w+1)/fnr(n1+n1+1)
                           do p=1,2
                              do p1=1,2
                                 fm(ik,n,p,n1,p1)=fm(ik,n,p,n1,p1) &
                                    +dm(n1,n,p1,p,ik,u)*fl
                              enddo
                           enddo
                        enddo
                     enddo
                  enddo
                  if(w.lt.2) cycle
                  m=u+1
                  m1=u-1
                  ns=max(1,abs(m))
                  n1s=max(1,abs(m1))
                  do n=ns,nodr
                     n1max=min(w+n,nodr)
                     call vcfunc(m,n,-2,w,vc)
                     do n1=n1s,nodr
                        if((n+n1.lt.w).or.(abs(n-n1).gt.w)) cycle
                        fl=-(-1)**n*vc(n1)*fnr(w+w+1)/fnr(n1+n1+1)
                        do p=1,2
                           do p1=1,2
                              fm(3,n,p,n1,p1)=fm(3,n,p,n1,p1) &
                                 +dm(n1,n,p1,p,3,u)*fl
                           enddo
                        enddo
                     enddo
                  enddo
               enddo
               do n=1,nodr
                  n1s=max(1,abs(n-w))
                  n1e=min(nodr,n+w)
                  in=(-1)**n
                  n1max=min(w+n,nodr)
                  call vcfunc(1,n,0,w,vc)
                  do n1=n1s,n1e
!                    Substitute -u for u in the k=-1 sum and reflect
!                    its final coupling. This also removes dm(:,:,:,:,1,:).
                     if(d6h)then
                        do p=1,2
                           do p1=1,2
                              fm(1,n,p,n1,p1)=(-1)**(p+p1+n+n1+w)*fm(2,n,p,n1,p1)
                           enddo
                        enddo
                     endif
                     fl=2.d0*in*vc(n1)*fnr(w+w+1)/fnr(n1+n1+1)
                     i=mod(n+n1-w,2)+1
                     do p=1,2
                        p1=(2-i)*p+(i-1)*(3-p)
                        do k=-1,1,2
                           ik=(k+1)/2+1
                           aw(0,k,w)=aw(0,k,w)+fm(ik,n,p,n1,p1)*fl
                           bw(0,k,w)=bw(0,k,w)+fm(ik,n,p,n1,3-p1)*fl
                        enddo
                        bw(2,0,w)=bw(2,0,w)+fm(3,n,p,n1,3-p1)*fl
                        aw(2,0,w)=aw(2,0,w)+fm(3,n,p,n1,p1)*fl
                     enddo
                  enddo
                  if(w.lt.2) cycle
                  call vcfunc(1,n,-2,w,vc)
                  do n1=n1s,n1e
                     fl=2.d0*in*vc(n1)*fnr(w+w+1)/fnr(n1+n1+1)
                     i=mod(n+n1-w,2)+1
                     do p=1,2
                        p1=(2-i)*p+(i-1)*(3-p)
                        do k=-1,1,2
                           ik=(k+1)/2+1
                           aw(2,k,w)=aw(2,k,w)+fm(ik,n,p,n1,p1)*fl*(-1)**p1
                           bw(2,k,w)=bw(2,k,w)+fm(ik,n,p,n1,3-p1)*fl*(-1)**(3-p1)
                        enddo
                     enddo
                     fl2=2.*(-1)**(n1+w)*vc(n1)*fnr(w+w+1)/fnr(n1+n1+1)
                     do p=1,2
                        do p1=1,2
                           cw(w)=cw(w)+fm(3,n,p,n1,p1)*fl*(-1)**p1
                           dw(w)=dw(w)+fm(3,n,p,n1,p1)*fl2*(-1)**p
                        enddo
                     enddo
                  enddo
               enddo
            enddo
!$omp end parallel do
            do n=0,nodrw
               sm(1,1,n)=aw(0,-1,n)+aw(0,1,n)
               sm(1,2,n)=aw(2,-1,n)+aw(2,1,n)
               sm(1,3,n)=2.d0*dimag(aw(2,0,n))
               sm(1,4,n)=aw(0,1,n)-aw(0,-1,n)
               sm(2,2,n)=dw(n)
               sm(2,3,n)=dimag(dw(n))
               sm(2,4,n)=aw(2,1,n)-aw(2,-1,n)
               sm(3,1,n)=-dimag(bw(2,-1,n)+bw(2,1,n))
               sm(3,2,n)=dimag(cw(n))
               sm(3,3,n)=cw(n)
               sm(3,4,n)=dimag(bw(2,-1,n)-bw(2,1,n))
               sm(4,1,n)=bw(0,-1,n)+bw(0,1,n)
               sm(4,2,n)=2.*bw(2,0,n)
               sm(4,4,n)=bw(0,1,n)-bw(0,-1,n)


            enddo
end subroutine coefficients
! Only four rotation functions enter the Mueller expansion. At high degree
! advance each fixed pair of indices directly (Wigner small-d recurrence).
subroutine scattering_rotations(x,degree,rot)
 real(8),intent(in)::x
 integer,intent(in)::degree
 real(8),intent(out)::rot(4,0:degree)
 real(8)::j,a,b,den
 integer::i,k
 integer,parameter::m(4)=[0,2,2,2], q(4)=[0,0,-2,2]
 rot=0d0
 rot(1,0)=1d0
 if(degree>=1)rot(1,1)=x
 if(degree>=2)then
   rot(2,2)=sqrt(6d0)*(1d0-x)*(1d0+x)/4
   rot(3,2)=((1d0-x)/2)**2
   rot(4,2)=((1d0+x)/2)**2
 endif
 do k=1,4
   do i=max(2,m(k)+1),degree
     j=dble(i)
     den=sqrt((j*j-m(k)**2)*(j*j-q(k)**2))
     a=(2*j-1)*(j*x-dble(m(k)*q(k))/(j-1))/den
     b=j/(j-1)*sqrt(((j-1)**2-m(k)**2)*((j-1)**2-q(k)**2))/den
     rot(k,i)=a*rot(k,i-1)-b*rot(k,i-2)
   enddo
 enddo
end subroutine

subroutine legacy_scattering_rotations(x,degree,rot)
 real(8),intent(in)::x
 integer,intent(in)::degree
 real(8),intent(out)::rot(4,0:degree)
 real(8),allocatable::dc(:,:)
 integer::n,k
 allocate(dc(-2:2,0:degree*(degree+2)))
 call rotcoef(x,2,degree,dc)
 rot=0d0
 do n=0,degree
   k=n*(n+1)
   rot(1,n)=dc(0,k)
   if(n>=2)rot(2:4,n)=[dc(2,k),dc(2,k-2),dc(2,k+2)]
 enddo
end subroutine

         subroutine ranorienscatmatrixcalc(ct,smc,nodrexp,sm)
         implicit none
         integer :: nodrexp,n
         real(8) :: smc(4,4,0:nodrexp),sm(4,4),rot(4,0:nodrexp),ct
         if(nodrexp>512)then
           call scattering_rotations(ct,nodrexp,rot)
         else
           call legacy_scattering_rotations(ct,nodrexp,rot)
         endif
         sm=0.d0
         do n=0,nodrexp
            sm(1,1)=sm(1,1)+rot(1,n)*smc(1,1,n)
            sm(1,4)=sm(1,4)+rot(1,n)*smc(1,4,n)
            sm(4,1)=sm(4,1)+rot(1,n)*smc(4,1,n)
            sm(4,4)=sm(4,4)+rot(1,n)*smc(4,4,n)
            if(n.ge.2) then
               sm(1,2)=sm(1,2)+rot(2,n)*smc(1,2,n)
               sm(2,4)=sm(2,4)+rot(2,n)*smc(2,4,n)
               sm(3,4)=sm(3,4)+rot(2,n)*smc(3,4,n)
               sm(1,3)=sm(1,3)+rot(2,n)*smc(1,3,n)
               sm(3,1)=sm(3,1)+rot(2,n)*smc(3,1,n)
               sm(4,2)=sm(4,2)+rot(2,n)*smc(4,2,n)
               sm(2,2)=sm(2,2)+rot(3,n)*smc(2,2,n)+rot(4,n)*smc(3,3,n)
               sm(2,3)=sm(2,3)+rot(3,n)*smc(2,3,n)+rot(4,n)*smc(3,2,n)
               sm(3,3)=sm(3,3)-rot(3,n)*smc(2,2,n)+rot(4,n)*smc(3,3,n)
               sm(3,2)=sm(3,2)+rot(3,n)*smc(2,3,n)-rot(4,n)*smc(3,2,n)
            endif
         enddo
         sm(2,1)=sm(1,2)
         sm(4,3)=-sm(3,4)
!
!  discontiued scaling option: now done in main program
!
!            if(iscale.eq.1) then
!               do j=1,4
!                  do k=j,4
!                     if(j.ne.1.or.k.ne.1) then
!                        sm(j,k,i)=sm(j,k,i)/sm(1,1,i)
!                     endif
!                  enddo
!               enddo
!            endif
!
!    here are the VV and HH differential cross sections
!
!            gvv=.25*(sm(1,1)+sm(2,2)-2.*sm(1,2))
!            ghh=.25*(sm(1,1)+sm(2,2)+2.*sm(1,2))
!
         return
         end subroutine ranorienscatmatrixcalc

end module
