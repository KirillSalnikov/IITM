"""Reproduce the sample trace of one CPU block; stores only scalar diagnostics."""
from pathlib import Path
import csv
import os
import subprocess
import tempfile
import numpy as np
from scipy.integrate import quad
from scipy.special import spherical_jn, spherical_yn

doc = Path(__file__).resolve().parent
worker = doc.parents[1] / "build/iitm_hex_cpu"
order, nr, nt, aspect, index, ka = 12,24,64,1.6495721976846451,1.3116,6.
flat = ka*(4*np.pi/(3*(np.sqrt(3)/2)*aspect))**(1/3)
b, s, h = flat/2,flat/np.sqrt(3),flat*aspect/2
r0, end = min(b,h),np.hypot(s,h)
cuts = sorted({r0,end,*[v for v in (s,h,np.hypot(b,h)) if r0<v<end]})
radii = []
assigned = 0
for lo,hi in zip(cuts[:-1],cuts[1:]):
    cumulative = int(np.floor((nr-2*(len(cuts)-1))*(hi-r0)/(end-r0)+.5))
    nodes,_ = np.polynomial.legendre.leggauss(2+cumulative-assigned)
    radii.extend((hi+lo)/2+(hi-lo)*nodes/2)
    assigned=cumulative
def covered(r):
    def arc(mu):
        rho = r*np.sqrt(1-mu**2)
        if r*mu>h or rho>=s:
            return 0.
        return np.pi/6 if rho<=b else np.pi/6-np.arccos(b/rho)
    boundaries = [h/r]+[np.sqrt(max(0.,1-(v/r)**2)) for v in (s,b)]
    return 6/np.pi*quad(arc,0,1,points=[x for x in boundaries if 0<x<1],epsabs=1e-10)[0]
def core(l,p):
    def val(func,u):
        return func(l,u),func(l-1,u)-l*func(l,u)/u
    j,dj=val(spherical_jn,r0);y,dy=val(spherical_yn,r0)
    ji,di=val(spherical_jn,index*r0)
    f=index if p==0 else 1/index
    return -(f*di*j-ji*dj)/(f*di*(j+1j*y)-ji*(dj+1j*dy))
modes=[(l,(l+m)%2) for l in range(1,order+1) for m in range(-l,l+1) if m%6==1]
prev=np.diag([core(*m) for m in modes])
with tempfile.TemporaryDirectory() as name,(doc/"data/layers.csv").open("w") as stream:
    folder=Path(name);w=csv.writer(stream); w.writerow(["layer","r","coverage","T_norm","delta_norm"])
    w.writerow([0,r0,1.,np.linalg.norm(prev),0.])
    env=dict(os.environ,OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",IITM_FAST_LAYERS="1")
    def solve(path,stop):
        subprocess.run([worker,str(ka),str(index),str(aspect),str(order),str(nr),str(nt),"1","0","cpu",path,str(stop),"fitted"],env=env,stdout=subprocess.DEVNULL,check=True)
        with (path/"s1p0.bin").open("rb") as f:
            f.readline();assert int(f.readline())==stop
            return np.fromfile(f,np.complex128).reshape(prev.shape,order="F")
    for step,r in enumerate(radii,1):
        block=solve(folder,step)
        w.writerow([step,r,covered(r),np.linalg.norm(block),np.linalg.norm(block-prev)])
        prev=block
    reference=solve(folder/"independent",nr)
    assert np.linalg.norm(prev-reference)/np.linalg.norm(reference)<1e-10
