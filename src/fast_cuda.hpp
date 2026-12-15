#pragma once
#include "dense.hpp"
// Power-of-two modal scaling keeps even evanescent waves representable in FP32.
struct ShellMode {
    int m, pol, off, index, mirror;
    double norm, angular_momentum, scale;
    float j[2], hr[2], hi[2], gr[4], gi[4];
};
void cuda_prepare_angular(const std::vector<double> &x, int order, int sector, int rows, bool first_layer, int mmax);
bool cuda_shell_action(Matrix &t, const std::vector<ShellMode> &modes, int k, int eigen,
                       const std::vector<double> &pi, const std::vector<double> &tau,
                       const std::vector<double> &angular_d, const std::vector<double> &fourier, int nt, int begin, int end,
                       double material, double inv_eps, bool resident, bool first_layer, bool checkpoint, bool reuse_angles);
