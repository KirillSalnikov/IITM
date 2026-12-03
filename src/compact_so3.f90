#ifndef BEM_SO3_STORAGE_KIND
#define BEM_SO3_STORAGE_KIND 8
#endif
program bem_so3
use bem_mstm_average
implicit none
logical::compact
integer::n,nt,blk,j,cyclic,rows,l,m
integer,allocatable::counts(:)
character(4096)::file,arg
complex(BEM_SO3_STORAGE_KIND),allocatable::tc(:,:,:,:)
real(8),allocatable::theta(:),smc(:,:,:),mueller(:,:,:)
call get_command_argument(1,arg)
if(trim(arg)=='--workspace')then
 write(*,'(A,I0)') 'shared_dm_panel ',batch
 stop
endif
read(arg,*)n
call get_command_argument(2,arg);read(arg,*)nt
blk=n*(n+2)
if(n<1.or.n>256.or.nt<1)error stop 'invalid order/angular count'
call get_command_argument(6,arg);read(arg,*)cyclic
if(cyclic<1)error stop "invalid symmetry order"
call get_command_argument(7,arg);compact=trim(arg)=='compact'
if(len_trim(arg)>0.and..not.compact)error stop 'unknown storage layout'
rows=blk
if(compact)then
 allocate(counts(0:cyclic-1));counts=0
 do l=1,n
  do m=-l,l
   counts(modulo(m,cyclic))=counts(modulo(m,cyclic))+1
  enddo
 enddo
 rows=maxval(counts)
endif
allocate(tc(2,rows,2,blk),theta(nt),smc(4,4,0:2*n),mueller(4,4,nt))
call get_command_argument(3,file)
open(10,file=trim(file),access='stream',form='unformatted',status='old',action='read')
read(10)tc
close(10)
call get_command_argument(4,file)
open(10,file=trim(file),access='stream',form='unformatted',status='old',action='read')
read(10)theta
close(10)
call coefficients(n,tc,smc,cyclic,compact)
do j=1,nt
 call ranorienscatmatrixcalc(cos(theta(j)),smc,2*n,mueller(:,:,j))
enddo
call get_command_argument(5,file)
open(10,file=trim(file),access='stream',form='unformatted',status='replace')
write(10)mueller
close(10)
end program
