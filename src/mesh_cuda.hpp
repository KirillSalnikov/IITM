#pragma once
#include "special.hpp"
// Plain doubles keep host/device layout independent of complex-number alignment.
struct MeshComplex { double x,y; };
struct MeshCudaMode {
    int l,m,pol,offset,row;
    double norm,j[2];
    MeshComplex h[2],g[2][2];
};
void cuda_mesh_layer(Matrix&,const std::vector<MeshCudaMode>&,int,const Angular&,
                     const std::vector<Z>&,const std::vector<double>&,int,int,Z,Z,
                     const std::vector<double>&,bool,bool);
