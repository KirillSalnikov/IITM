#pragma once
#include <vector>
#include <complex>
#include <functional>
// Lossless layers in a real standing-wave chart that stays on the device.
// The chart holds N real solutions as coefficients of regular and irregular
// waves. A layer costs real FP32 matrix products; every few layers (adapted to
// the measured condition number) the chart is re-orthonormalized. Any invertible
// change of the columns leaves the T-matrix unchanged.
// Rows use the device ordering: electric modes first, then magnetic modes.
struct ChartMode {
    int m, pol;        // azimuthal index and wave type
    int index;         // row of the mode in the angular tables
    int shift;         // binary exponent of old row scale / new row scale
    float jt, yt;      // balanced tangential regular and irregular radial factors
    float jr, yr;      // the same for the radial component of electric modes
    float c;           // coupling between tangential and radial components
    double norm;       // angular normalization (FP64: the same in every layer)
    double momentum;   // sqrt(l(l+1))
    float weight;      // 1/scale^2 of the row: T conversion and the unitary Gram metric
};
struct ChartGroup {
    int row, count, start, rank, offset, electric;
};
struct ChartInterpolation {
    int band = -1, q = 0;
    std::vector<ChartGroup> blocks;
    std::vector<int> rows;
    std::vector<float> h;
};
struct ChartLayer {
    int eigen;                   // 0, or the vertical-mirror eigenvalue of the basis
    int nodes;                   // polar nodes on the half sphere
    int begin, end;              // nodes where the azimuthal harmonics are nonzero
    double material, inv_eps;    // dr r^2 (eps-1) 6/pi and 1/eps
    bool new_weights;            // upload the Fourier weights of this layer
    bool orthonormalize;         // re-orthonormalize before the layer
    double spectral_bound;       // negative unless using spectral radial polynomials
    double concentration;        // optional dimensionless vector mode energy cutoff
    const ChartInterpolation *interpolation;
    bool check_no_pivot;         // skip pivot search only for a verified dominant radial system
};
// part selects one of two charts (the two mirror eigenbases of sectors 0 and 3).
void cuda_chart_upload(int part, int n, int q, std::vector<float> &regular,
                       std::vector<float> &irregular, const std::vector<int> &same_m_pairs);
// Returns the ratio of the largest to the smallest Cholesky pivot when the
// layer re-orthonormalized the chart, otherwise 0.
double cuda_chart_layer(int part, const std::vector<ChartMode> &modes, const ChartLayer &layer,
                        const std::vector<double> &fourier);
// Save the current device state without an extra orthonormalization.
void cuda_chart_snapshot(int part, std::vector<float> &regular, std::vector<float> &irregular);
// T-matrix of the chart in device row order, Y = -i B (A + i B/scale^2)^-1,
// with A, B the balanced regular and irregular coefficients. Returned
// transposed and in FP32: y[e + n d] = Y(d, e). The device chart stays valid.
// An optional sink receives completed FP64 columns of the transpose in bounded tiles.
using ChartSink = std::function<void(int first, int count, const std::complex<double> *tile)>;
using ChartSink32 = std::function<void(int first, int count, const float *tile)>;
double cuda_chart_matrix(int part, const std::vector<ChartMode> &modes, std::vector<float> &y,
                         const ChartSink &sink = {}, const ChartSink32 &sink32 = {});
// One-time conditioning for a dense, lossless FP64 checkpoint without a saved chart.
void cuda_chart_condition(int n, std::vector<double> &regular, std::vector<double> &irregular);
