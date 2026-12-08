// Included by dense_cuda.cu so the general mesh and prism share CUDA handles.
#include "mesh_cuda.hpp"
#include <array>
#include <cstring>
namespace {
__device__ C mesh_z(MeshComplex z){return make_cuDoubleComplex(z.x,z.y);}
__device__ double mesh_sum(double v){
    for(int delta=16;delta;delta/=2)v+=__shfl_down_sync(0xffffffffu,v,delta);
    return v;
}
struct MeshPinned {
    void* data=nullptr;size_t capacity=0,offset=0;
    ~MeshPinned(){if(data)cudaFreeHost(data);}
    void reserve(size_t size){if(size<=capacity)return;if(data)CHECK(cudaFreeHost(data));
        CHECK(cudaHostAlloc(&data,size,cudaHostAllocDefault));capacity=size;}
    template<class T> void upload(Buffer<T>& target,const T* input,size_t count){
        offset=(offset+15)/16*16;const size_t bytes=count*sizeof(T);
        if(offset+bytes>capacity)throw std::runtime_error("pinned mesh staging overflow");
        auto* source=static_cast<unsigned char*>(data)+offset;std::memcpy(source,input,bytes);offset+=bytes;
        target.reserve(count);CHECK(cudaMemcpyAsync(target.p,source,bytes,cudaMemcpyHostToDevice));
    }
};
struct MeshStorage {
    Buffer<MeshCudaMode> modes;
    Buffer<double> pi,tau,angular,weights;
    Buffer<C> moments,den,q,hh,jh,hj,jj;
    Buffer<C> resident;
    Buffer<C> action_rhs,action_vh,action_feedback;
    Buffer<double> ratios;
    std::array<MeshPinned,8> pinned;
    size_t packet=0;
};
MeshStorage& mesh_storage(){static MeshStorage storage;return storage;}
__global__ void mesh_assemble(const MeshCudaMode* ms,int n,int k,const double* pi,
    const double* tau,const double* angular,const double* weights,const C* moments,
    int nt,int order,int vertical,C factor,C radial_factor,C* den,C* q){
    const size_t pair=(size_t(blockIdx.x)*blockDim.x+threadIdx.x)/32;
    if(pair>=size_t(n)*n)return;
    const int lane=threadIdx.x%32,i=pair%n,j=pair/n;
    const auto a=ms[i],b=ms[j];double tr=0,ti=0,rr=0,ri=0;
    for(int sa=0;sa<(vertical>=0 && a.m?2:1);++sa)
    for(int sb=0;sb<(vertical>=0 && b.m?2:1);++sb){
        const int harmonic=(sb?-b.m:b.m)-(sa?-a.m:a.m);
        const double da=sa && a.m%2?-1.:1.,db=sb && b.m%2?-1.:1.;
        const double ca=vertical>=0 && a.m?(sa && (vertical+a.pol+a.m)%2?-1.:1.)*.7071067811865475244:1.;
        const double cb=vertical>=0 && b.m?(sb && (vertical+b.pol+b.m)%2?-1.:1.)*.7071067811865475244:1.;
        const double scale=ca*cb*(abs(harmonic)%2?-1.:1.);
        for(int t=lane;t<nt;t+=32){
            const C v=moments[size_t(t)*(2*order+1)+abs(harmonic)];
            const double wr=weights[t]*v.x*scale,wi=weights[t]*v.y*(harmonic<0?-1.:1.)*scale;
            const double p=pi[a.row*nt+t]*da*(sa?-1.:1.),s=tau[a.row*nt+t]*da;
            const double pp=pi[b.row*nt+t]*db*(sb?-1.:1.),ss=tau[b.row*nt+t]*db;
            const double tangent=a.pol==b.pol?p*pp+s*ss:p*ss+s*pp;
            tr+=wr*tangent;ti+=wi*tangent;
            if(a.pol && b.pol){const double radial=angular[a.row*nt+t]*da*angular[b.row*nt+t]*db;rr+=wr*radial;ri+=wi*radial;}
        }
    }
    tr=mesh_sum(tr);ti=mesh_sum(ti);rr=mesh_sum(rr);ri=mesh_sum(ri);
    if(lane)return;
    C tang=cuCmul(factor,make_cuDoubleComplex(a.norm*b.norm*tr,a.norm*b.norm*ti));
    if(a.pol!=b.pol)tang=cuCmul(tang,make_cuDoubleComplex(0,a.pol?1.:-1.));
    const double radial_norm=a.norm*b.norm*sqrt(double(a.l*(a.l+1))*double(b.l*(b.l+1)));
    const C rad=cuCmul(radial_factor,make_cuDoubleComplex(radial_norm*rr,radial_norm*ri));
    for(int h=0;h<=a.pol;++h)for(int z=0;z<=b.pol;++z){
        const C v=h?rad:tang;const size_t index=a.offset+h+size_t(k)*(b.offset+z);
        q[index]=h==z?v:make_cuDoubleComplex(0,0);
        den[index]=cuCsub(make_cuDoubleComplex(i==j && h==z?1.:0.,0),cuCmul(v,mesh_z(b.g[h][z])));
    }
}
__global__ void mesh_scale_resident(C* matrix,int n,const double* ratios){
    const size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i<size_t(n)*n){const double a=ratios[i%n],b=ratios[i/n];
        matrix[i].x=(matrix[i].x*a)*b;matrix[i].y=(matrix[i].y*a)*b;}
}
__global__ void mesh_finite(const C* matrix,size_t count,int* error){
    const size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i<count && (!isfinite(matrix[i].x) || !isfinite(matrix[i].y)))atomicOr(error,1);
}
__global__ void mesh_dress(const MeshCudaMode* ms,int n,int k,const C* q,C* hh,C* jh,C* hj,C* jj){
    const size_t index=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(index>=size_t(n)*n)return;
    const int i=index%n,j=index/n;const auto a=ms[i],b=ms[j];
    C vjj=make_cuDoubleComplex(0,0),vjh=vjj,vhj=vjj,vhh=vjj;
    for(int h=0;h<=a.pol;++h)for(int z=0;z<=b.pol;++z){
        const C value=q[a.offset+h+size_t(k)*(b.offset+z)];
        const C v=make_cuDoubleComplex(-value.y,value.x);
        vjj=cuCadd(vjj,cuCmul(make_cuDoubleComplex(a.j[h],0),cuCmul(v,make_cuDoubleComplex(b.j[z],0))));
        vjh=cuCadd(vjh,cuCmul(make_cuDoubleComplex(a.j[h],0),cuCmul(v,mesh_z(b.h[z]))));
        vhj=cuCadd(vhj,cuCmul(mesh_z(a.h[h]),cuCmul(v,make_cuDoubleComplex(b.j[z],0))));
        vhh=cuCadd(vhh,cuCmul(mesh_z(a.h[h]),cuCmul(v,mesh_z(b.h[z]))));
    }
    jj[index]=vjj;hh[index]=vhh;
    jh[index]=cuCadd(vjh,make_cuDoubleComplex(i==j?1.:0.,0));
    hj[index]=cuCadd(vhj,make_cuDoubleComplex(i==j?1.:0.,0));
}
// Woodbury form of the same Johnson update: one k-by-k solve, rather
// than forming q=(I-UG)^-1 U followed by another n-by-n solve.
__global__ void mesh_action_input(const MeshCudaMode* ms,int n,int k,const C* u,C* vh,C* rhs){
    const size_t index=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(index>=size_t(k)*n)return;
    const int row=index%k,j=index/k;const auto b=ms[j];
    C h=make_cuDoubleComplex(0,0),v=h;
    for(int c=0;c<=b.pol;++c){
        const C q=u[row+size_t(k)*(b.offset+c)];
        h=cuCadd(h,cuCmul(q,mesh_z(b.h[c])));
        v=cuCadd(v,cuCmul(q,make_cuDoubleComplex(b.j[c],0)));
    }
    vh[index]=h;rhs[index]=v;
}
__global__ void mesh_action_dress(const MeshCudaMode* ms,int n,int k,const C* feedback,C* den,C* rhs){
    const size_t index=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(index>=size_t(k)*n)return;
    const int row=index%k,j=index/k;const auto b=ms[j];const C f=feedback[index];
    rhs[index]=cuCadd(rhs[index],f);
    for(int c=0;c<=b.pol;++c){
        const C v=cuCmul(f,mesh_z(b.h[c]));
        const size_t target=row+size_t(k)*(b.offset+c);
        den[target]=cuCsub(den[target],make_cuDoubleComplex(-v.y,v.x));
    }
}
__global__ void mesh_action_contract(const MeshCudaMode* ms,int n,int k,const C* x,C* hj,C* jj){
    const size_t index=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(index>=size_t(n)*n)return;
    const int i=index%n,j=index/n;const auto a=ms[i];
    C h=make_cuDoubleComplex(0,0),v=h;
    for(int c=0;c<=a.pol;++c){
        const C q=x[a.offset+c+size_t(k)*j];
        h=cuCadd(h,cuCmul(mesh_z(a.h[c]),q));
        v=cuCadd(v,cuCmul(make_cuDoubleComplex(a.j[c],0),q));
    }
    hj[index]=make_cuDoubleComplex(-h.y,h.x);jj[index]=make_cuDoubleComplex(-v.y,v.x);
}
__global__ void mesh_action_add(C* matrix,const C* increment,size_t count){
    const size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i<count)matrix[i]=cuCadd(matrix[i],increment[i]);
}
template<class T> void mesh_upload(Buffer<T>& target,const std::vector<T>& value){
    target.reserve(value.size());CHECK(cudaMemcpy(target.p,value.data(),value.size()*sizeof(T),cudaMemcpyHostToDevice));
}
}
void cuda_mesh_layer(Matrix& T,const std::vector<MeshCudaMode>& modes,int k,const Angular& angular,
    const std::vector<Z>& moments,const std::vector<double>& weights,int order,int vertical,Z factor,Z radial_factor,
    const std::vector<double>& ratios,bool first,bool checkpoint){
    auto& d=device();auto& s=mesh_storage();const int n=T.n,nt=angular.half;
    if(std::getenv("IITM_MESH_BATCH_LAYERS")){
        d.batched=true;
        if(first){
            s.packet=0;d.upload(s.resident,T);d.batch_error.reserve(1);
            CHECK(cudaMemsetAsync(d.batch_error.p,0,sizeof(int)));
        }
        if(s.packet && s.packet%8==0)CHECK(cudaStreamSynchronize(0));
        auto& pin=s.pinned[s.packet%8];
        const size_t bytes=modes.size()*sizeof(MeshCudaMode)+
            (angular.pi.size()+angular.tau.size()+angular.d.size()+weights.size()+ratios.size())*sizeof(double)+moments.size()*sizeof(C)+256;
        pin.reserve(bytes);pin.offset=0;
        pin.upload(s.modes,modes.data(),modes.size());pin.upload(s.pi,angular.pi.data(),angular.pi.size());
        pin.upload(s.tau,angular.tau.data(),angular.tau.size());pin.upload(s.angular,angular.d.data(),angular.d.size());
        pin.upload(s.weights,weights.data(),weights.size());
        pin.upload(s.moments,reinterpret_cast<const C*>(moments.data()),moments.size());
        pin.upload(s.ratios,ratios.data(),ratios.size());
        s.den.reserve(size_t(k)*k);s.q.reserve(size_t(k)*k);
        mesh_scale_resident<<<(size_t(n)*n+255)/256,256>>>(s.resident.p,n,s.ratios.p);
        mesh_assemble<<<(size_t(n)*n+3)/4,128>>>(s.modes.p,n,k,s.pi.p,s.tau.p,s.angular.p,s.weights.p,s.moments.p,
            nt,order,vertical,make_cuDoubleComplex(factor.real(),factor.imag()),make_cuDoubleComplex(radial_factor.real(),radial_factor.imag()),s.den.p,s.q.p);
        CHECK(cudaGetLastError());
        if(std::getenv("IITM_MESH_SINGLE_LU")){
            const size_t kn=size_t(k)*n,nn=size_t(n)*n;
            s.action_rhs.reserve(kn);s.action_vh.reserve(kn);s.action_feedback.reserve(kn);
            mesh_action_input<<<(kn+255)/256,256>>>(s.modes.p,n,k,s.q.p,s.action_vh.p,s.action_rhs.p);
            const C one=make_cuDoubleComplex(1,0),zero=make_cuDoubleComplex(0,0);
            CHECK(d.zgemm(CUBLAS_OP_N,CUBLAS_OP_N,k,n,n,&one,s.action_vh.p,k,s.resident.p,n,&zero,s.action_feedback.p,k));
            mesh_action_dress<<<(kn+255)/256,256>>>(s.modes.p,n,k,s.action_feedback.p,s.den.p,s.action_rhs.p);
            CHECK(cudaGetLastError());factor_solve(d,s.den,s.action_rhs,k,n);
            s.hj.reserve(nn);s.jj.reserve(nn);
            mesh_action_contract<<<(nn+255)/256,256>>>(s.modes.p,n,k,s.action_rhs.p,s.hj.p,s.jj.p);
            multiply(d,n,s.resident,s.hj,s.jj,1.,1.);
            mesh_action_add<<<(nn+255)/256,256>>>(s.resident.p,s.jj.p,nn);
        }else{
        factor_solve(d,s.den,s.q,k,k);
        s.hh.reserve(size_t(n)*n);s.jh.reserve(size_t(n)*n);s.hj.reserve(size_t(n)*n);s.jj.reserve(size_t(n)*n);
        mesh_dress<<<(size_t(n)*n+255)/256,256>>>(s.modes.p,n,k,s.q.p,s.hh.p,s.jh.p,s.hj.p,s.jj.p);
        CHECK(cudaGetLastError());d.c.reserve(size_t(n)*n);d.a.reserve(size_t(n)*n);
        identity<<<256,256>>>(d.c.p,n);CHECK(cudaGetLastError());
        multiply(d,n,s.resident,s.hh,d.c,-1.,1.);factor_solve(d,d.c,s.resident,n,n);
        multiply(d,n,s.jh,s.resident,d.a,1.,0.);multiply(d,n,d.a,s.hj,s.jj,1.,1.);
        std::swap(s.resident.p,s.jj.p);std::swap(s.resident.cap,s.jj.cap);
        }
        mesh_finite<<<(size_t(n)*n+255)/256,256>>>(s.resident.p,size_t(n)*n,d.batch_error.p);
        CHECK(cudaGetLastError());++s.packet;
        if(checkpoint){
            int error=0;CHECK(cudaMemcpy(&error,d.batch_error.p,sizeof(int),cudaMemcpyDeviceToHost));
            if(error)throw std::runtime_error("CUDA batch residual/finite check failed; resume checkpoint on CPU, flags="+std::to_string(error));
            d.download(T,s.resident);
        }
        return;
    }
    d.batched=false;
    mesh_upload(s.modes,modes);mesh_upload(s.pi,angular.pi);mesh_upload(s.tau,angular.tau);mesh_upload(s.angular,angular.d);
    mesh_upload(s.weights,weights);s.moments.reserve(moments.size());
    CHECK(cudaMemcpy(s.moments.p,moments.data(),moments.size()*sizeof(C),cudaMemcpyHostToDevice));
    s.den.reserve(size_t(k)*k);s.q.reserve(size_t(k)*k);
    mesh_assemble<<<(size_t(n)*n+3)/4,128>>>(s.modes.p,n,k,s.pi.p,s.tau.p,s.angular.p,s.weights.p,s.moments.p,
        nt,order,vertical,make_cuDoubleComplex(factor.real(),factor.imag()),make_cuDoubleComplex(radial_factor.real(),radial_factor.imag()),s.den.p,s.q.p);
    CHECK(cudaGetLastError());factor_solve(d,s.den,s.q,k,k);
    s.hh.reserve(size_t(n)*n);s.jh.reserve(size_t(n)*n);s.hj.reserve(size_t(n)*n);s.jj.reserve(size_t(n)*n);
    mesh_dress<<<(size_t(n)*n+255)/256,256>>>(s.modes.p,n,k,s.q.p,s.hh.p,s.jh.p,s.hj.p,s.jj.p);
    CHECK(cudaGetLastError());d.upload(d.a,T);d.c.reserve(size_t(n)*n);
    identity<<<256,256>>>(d.c.p,n);CHECK(cudaGetLastError());
    multiply(d,n,d.a,s.hh,d.c,-1.,1.);factor_solve(d,d.c,d.a,n,n);
    multiply(d,n,s.jh,d.a,d.c,1.,0.);multiply(d,n,d.c,s.hj,s.jj,1.,1.);d.download(T,s.jj);
}
