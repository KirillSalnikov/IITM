// Real standing-wave chart of a lossless particle, kept on the device.
// Included at the end of dense_cuda.cu: it shares the handles, the buffers
// and the angular tables of the fast shell solver.
#include "chart_cuda.hpp"
#include "radial_series.hpp"
#include <cstdio>
#include <map>
namespace {
constexpr int chart_tile = 16;  // modes per tile edge in the assembly
constexpr int chart_chunk = 32; // polar nodes staged in shared memory
struct PolarGroups {
    std::vector<int> m, offset, electric, block;
    Buffer<int> perm, rank, group_m;
    Buffer<int3> address; // grouped index, group length, start of the complete-circle block
};
struct ChartPart {
    PolarGroups groups;
    Buffer<float> regular, irregular;
    // Above the resident limit only the current columns are on the card.
    std::vector<float> host_a, host_b;
    bool spill() const { return !host_a.empty(); }
    Buffer<int> pairs;
    size_t pair_count = 0;
    int n = 0, q = 0;
};
#include "chart_transfer.inc"
struct ChartStorage {
    ChartPart part[2];
    Buffer<ChartMode> modes, selected;
    Buffer<int> active_rows, row_inverse;
    Buffer<float> occupation;
    std::vector<float> row_energy;
    std::vector<int> row_indices;
    Buffer<float> weights, vt, field, x, vr, coupled, response, radial_field, radial_x, work, column;
    ChartTransfers transfers;
    // The last triangular solve leaves the entire regular matrix in vt.
    // Until flushed, vt is authoritative and host_a may be stale.
    ChartPart *cached = nullptr;
    void flush_regular() {
        if (!cached) return;
        CHECK(cudaMemcpy(cached->host_a.data(),vt.p,cached->host_a.size()*sizeof(float),cudaMemcpyDeviceToHost));
        cached = nullptr;
    }
};
ChartStorage &chart_storage() {
    static ChartStorage storage;
    return storage;
}
// Tangential pair (u,v): (pi,tau) for magnetic and (tau,pi) for electric modes.
// Then u u' + v v' is the tangential product for equal and for mixed types.
__global__ void chart_assemble(const ChartMode *modes, int n, int q, int eigen, const double *pi,
                               const double *tau, const double *ang, const float *weight, int nt, int begin,
                               int end, double material, double inv_eps, float *vt, float *vr) {
    const int a = blockIdx.y, b = blockIdx.x;
    if (a > b)
        return;
    const int ty = threadIdx.y, tx = threadIdx.x;
    const int i = chart_tile * a + ty, j = chart_tile * b + tx;
    // One padding column: the inner loops read [tx][t] and [ty][t] for a fixed t, so without
    // it the 16 values of tx in a warp all hit the same shared-memory bank (16-way conflict).
    constexpr int pitch = chart_chunk + 1;
    __shared__ float ru[chart_tile][pitch], rv[chart_tile][pitch], rd[chart_tile][pitch];
    __shared__ float cu[chart_tile][pitch], cv[chart_tile][pitch], cd[chart_tile][pitch];
    const bool active = i < n && j < n && i <= j;
    int row_m = 0, col_m = 0, row_pol = 0, col_pol = 0;
    if (active) {
        row_m = modes[i].m;
        col_m = modes[j].m;
        row_pol = modes[i].pol;
        col_pol = modes[j].pol;
    }
    const bool mirror = eigen && active && row_m && col_m;
    const bool radial = active && row_pol && col_pol;
    const float *w0 = weight + size_t(abs(row_m - col_m) / 6) * nt;
    const float *w1 = weight + size_t(abs(row_m + col_m) / 6) * nt;
    // After the electric component swap and the incident reflection phase,
    // u and d acquire -eigen*(-1)^m, while v has the opposite sign. Reuse
    // the same two products for m and -m, keeping the FP32 partial sums
    // separate until their FP64 accumulation (see grouped_material.hpp).
    const float sign = (col_m & 1) ? eigen : -eigen;
    double tang = 0., rad = 0.;
    for (int base = begin; base < end; base += chart_chunk) {
        const int count = min(chart_chunk, end - base);
        for (int e = ty * chart_tile + tx; e < chart_tile * chart_chunk; e += chart_tile * chart_tile) {
            const int mode = e / chart_chunk, node = e % chart_chunk;
            if (node >= count)
                continue;
            const int ri = chart_tile * a + mode, ci = chart_tile * b + mode;
            if (ri < n) {
                const ChartMode &v = modes[ri];
                const size_t p = size_t(v.index) * nt + base + node;
                const float pp = float(pi[p]), tt = float(tau[p]);
                ru[mode][node] = v.pol ? tt : pp;
                rv[mode][node] = v.pol ? pp : tt;
                rd[mode][node] = v.pol ? float(ang[p]) : 0.f;
            }
            if (ci < n) {
                const ChartMode &v = modes[ci];
                const size_t p = size_t(v.index) * nt + base + node;
                const float pp = float(pi[p]), tt = float(tau[p]);
                cu[mode][node] = v.pol ? tt : pp;
                cv[mode][node] = v.pol ? pp : tt;
                cd[mode][node] = v.pol ? float(ang[p]) : 0.f;
            }
        }
        __syncthreads();
        if (active) {
            float s0 = 0.f, r0 = 0.f, s1 = 0.f, r1 = 0.f;
            for (int t = 0; t < count; ++t) {
                const float w = w0[base + t];
                const float uu = ru[ty][t] * cu[tx][t], vv = rv[ty][t] * cv[tx][t];
                s0 += w * (uu + vv);
                if (radial)
                    r0 += w * rd[ty][t] * cd[tx][t];
                if (mirror) {
                    const float reflected = w1[base + t];
                    s1 += reflected * (uu - vv);
                    if (radial)
                        r1 += reflected * rd[ty][t] * cd[tx][t];
                }
            }
            tang += double(s0) + double(sign) * s1;
            rad += double(r0) + double(sign) * r1;
        }
        __syncthreads();
    }
    if (!active)
        return;
    double factor = double(material) * modes[i].norm * modes[j].norm;
    if (eigen && ((row_m == 0) != (col_m == 0)))
        factor *= 1.4142135623730950488;
    const float value = float(factor * tang);
    vt[i + size_t(n) * j] = value;
    vt[j + size_t(n) * i] = value;
    if (radial) {
        const float r = float(factor * rad * modes[i].momentum * modes[j].momentum * inv_eps);
        vr[i + size_t(q) * j] = r;
        vr[j + size_t(q) * i] = r;
    }
}
// Modes with equal azimuthal index also couple through the complete circles,
// outside the node range of the partial arcs. One warp per pair reads the
// angular tables along the nodes, so the loads are coalesced.
__global__ void chart_same_m(const ChartMode *modes, int n, int q, const int *pairs, size_t count, const int *inverse,
                             const double *pi, const double *tau, const double *ang, const float *weight,
                             int nt, int begin, int end, double material, double inv_eps, float *vt, float *vr) {
    const size_t id = (size_t(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
    if (id >= count)
        return;
    const int lane = threadIdx.x % 32;
    int i = pairs[2 * id], j = pairs[2 * id + 1];
    if (inverse) {i=inverse[i]; j=inverse[j];}
    if (i < 0 || j < 0 || i >= n || j >= n) return; // only the electric block for a factored layer
    const ChartMode row = modes[i], col = modes[j];
    const double *iu = (row.pol ? tau : pi) + size_t(row.index) * nt;
    const double *iv = (row.pol ? pi : tau) + size_t(row.index) * nt;
    const double *ju = (col.pol ? tau : pi) + size_t(col.index) * nt;
    const double *jv = (col.pol ? pi : tau) + size_t(col.index) * nt;
    const double *id_ = ang + size_t(row.index) * nt, *jd = ang + size_t(col.index) * nt;
    const bool radial = row.pol && col.pol;
    // FP32 products, FP64 sums: near-orthogonal pairs cancel over the nodes.
    double tang = 0., rad = 0.;
    for (int t = lane; t < nt; t += 32) {
        if (t >= begin && t < end)
            continue;
        const float w = weight[t];
        tang += double(w * (float(iu[t]) * float(ju[t]) + float(iv[t]) * float(jv[t])));
        if (radial)
            rad += double(w * float(id_[t]) * float(jd[t]));
    }
    for (int delta = 16; delta; delta /= 2) {
        tang += __shfl_down_sync(0xffffffffu, tang, delta);
        rad += __shfl_down_sync(0xffffffffu, rad, delta);
    }
    if (lane)
        return;
    const double factor = double(material) * row.norm * col.norm;
    const float value = float(factor * tang);
    vt[i + size_t(n) * j] += value;
    if (i != j)
        vt[j + size_t(n) * i] += value;
    if (radial) {
        const float r = float(factor * rad * row.momentum * col.momentum * inv_eps);
        vr[i + size_t(q) * j] += r;
        if (i != j)
            vr[j + size_t(q) * i] += r;
    }
}
// coupled = C Vt_ee C for the radial response (I + Vr C Vt_ee C)^-1 Vr.
__global__ void chart_coupled(const ChartMode *modes, const float *vt, int n, int q, float *out) {
    const size_t id = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (id >= size_t(q) * q)
        return;
    const int i = id % q, j = id / q;
    out[id] = modes[i].c * vt[i + size_t(n) * j] * modes[j].c;
}
__global__ void chart_add_identity(float *a, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        a[i + size_t(n) * i] += 1.f;
}
// A = I + Vr C Vt_ee C. Strict column diagonal dominance is preserved
// by elimination, so partial pivoting would leave the rows in place. Require
// a factor-two margin in every column and reject nonfinite entries. The
// reduction is read-only and uses one block per contiguous matrix column.
__global__ void chart_check_dominance(const float *a, int q, int *reject) {
    const int j = blockIdx.x, lane = threadIdx.x;
    const float *column = a + size_t(j) * q;
    float sum = 0.f;
    for (int i = lane; i < q; i += blockDim.x)
        if (i != j)
            sum += fabsf(column[i]);
    __shared__ float partial[256];
    partial[lane] = sum;
    __syncthreads();
    for (int stride = 128; stride; stride /= 2) {
        if (lane < stride)
            partial[lane] += partial[lane + stride];
        __syncthreads();
    }
    if (!lane && !(isfinite(column[j]) && fabsf(column[j]) > 2.f * partial[0]))
        atomicExch(reject, 1);
}
__global__ void chart_field(const ChartMode *modes, const float *regular, const float *irregular, int n, int q, int cols,
                            float *field, float *radial, const int *rows, int stride) {
    const size_t id = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (id >= size_t(n) * cols)
        return;
    const int i = id % n, j = id / n;
    const ChartMode &v = modes[i];
    const size_t src = rows ? rows[i]+size_t(j)*stride : id;
    const float a = regular[src], b = irregular[src];
    field[id] = v.jt * a + v.yt * b;
    if (i < q)
        radial[i + size_t(q) * j] = v.jr * a + v.yr * b;
}
// radial(a,j) = (radial(a,j) - c_a x(a,j)) on the way in, c_a radial_x(a,j) on the way out.
__global__ void chart_radial_rhs(const ChartMode *modes, const float *x, int n, int q, int cols, float *radial) {
    const size_t id = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (id >= size_t(q) * cols)
        return;
    const int a = id % q, j = id / q;
    radial[id] -= modes[a].c * x[a + size_t(n) * j];
}
__global__ void chart_radial_scale(const ChartMode *modes, const float *radial_x, int n, int q, int cols, float *out) {
    const size_t id = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (id >= size_t(q) * cols)
        return;
    out[id] = modes[id % q].c * radial_x[id];
}
__global__ void chart_update(const ChartMode *modes, const float *x, const float *radial_x, int n, int q, int cols,
                             float *regular, float *irregular, int *invalid, const int *rows=nullptr, int stride=0) {
    const size_t id = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (id >= size_t(n) * cols)
        return;
    const int i = id % n, j = id / n;
    const ChartMode &v = modes[i];
    float da = v.yt * x[id], db = v.jt * x[id];
    if (i < q) {
        const float r = radial_x[i + size_t(q) * j];
        da += v.yr * r;
        db += v.jr * r;
    }
    const size_t dst = rows ? rows[i]+size_t(j)*stride : id;
    const float a = regular[dst] + da, b = irregular[dst] - db;
    regular[dst] = a;
    irregular[dst] = b;
    if (!isfinite(a) || !isfinite(b))
        atomicExch(invalid, 1);
}
__global__ void chart_rescale(const ChartMode *modes, int n, int cols, float *regular, float *irregular) {
    const size_t id = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (id >= size_t(n) * cols)
        return;
    const int shift = modes[id % n].shift;
    if (shift) {
        regular[id] = ldexpf(regular[id], shift);
        irregular[id] = ldexpf(irregular[id], -shift);
    }
}
// The Gram metric of the chart. The balanced metric counts the regular and the
// irregular coefficients alike, as FP32 stores them; the unitary metric weights
// the irregular part by 1/scale^2 and hides it for strongly evanescent modes.
__global__ void chart_weighted(const ChartMode *modes, const float *irregular, int n, float *out) {
    const size_t id = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (id < size_t(n) * n)
        out[id] = irregular[id] * modes[id % n].weight;
}
// Exact power-of-two column factors from the diagonal of the Gram matrix.
__global__ void chart_column_factors(const float *gram, int n, float *factor) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n)
        return;
    const float d = gram[j + size_t(n) * j];
    factor[j] = d > 0.f && isfinite(d) ? ldexpf(1.f, -ilogbf(sqrtf(d))) : 1.f;
}
__global__ void chart_scale_gram(float *gram, const float *factor, int n) {
    const size_t id = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (id < size_t(n) * n && id % n <= id / n)
        gram[id] *= factor[id % n] * factor[id / n];
}
__global__ void chart_scale_columns(float *regular, float *irregular, const float *factor, int n) {
    const size_t id = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (id >= size_t(n) * n)
        return;
    const float f = factor[id / n];
    regular[id] *= f;
    if (irregular) irregular[id] *= f;
}
__global__ void chart_diagonal(const float *a, int n, float *out) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < n)
        out[j] = a[j + size_t(n) * j];
}
// M = A + i W with W = B/scale^2, and R = (-i B)^T for the transposed solve.
__global__ void chart_finish_input(const ChartMode *modes, const float *regular, const float *irregular, int n,
                                   cuFloatComplex *m, cuFloatComplex *r) {
    const size_t id = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (id >= size_t(n) * n)
        return;
    const int i = id % n, j = id / n;
    const float b = irregular[id];
    m[id] = make_cuFloatComplex(regular[id], b * modes[i].weight);
    if (r) r[j + size_t(n) * i] = make_cuFloatComplex(0.f, -b);
}
__global__ void chart_finish_rhs32(const float *irregular, int n, int first, int count, cuFloatComplex *r) {
    const size_t id = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (id >= size_t(n)*count) return;
    const int j = id % n, i = first + int(id / n);
    r[id] = make_cuFloatComplex(0.f, -irregular[i + size_t(n)*j]);
}
// The same M in FP64 (from the FP32 chart), for the FP64 conversion.
__global__ void chart_finish_matrix64(const ChartMode *modes, const float *regular, const float *irregular, int n,
                                      cuDoubleComplex *m) {
    const size_t id = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (id >= size_t(n) * n)
        return;
    m[id] = make_cuDoubleComplex(regular[id], double(irregular[id]) * modes[id % n].weight);
}
// Columns first .. first + count - 1 of R = (-i B)^T, for a chunk of the FP64 solve.
__global__ void chart_finish_rhs64(const float *irregular, int n, int first, int count, cuDoubleComplex *r) {
    const size_t id = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (id >= size_t(n) * count)
        return;
    const int j = id % n, i = first + int(id / n);
    r[id] = make_cuDoubleComplex(0., -double(irregular[i + size_t(n) * j]));
}
inline unsigned chart_blocks(size_t count) { return unsigned((count + 255) / 256); }
#include "chart_factored.inc"
// Right-multiply the chart by the inverse Cholesky factor of its weighted Gram matrix.
double chart_orthonormalize(ChartStorage &s, ChartPart &p, bool keep_regular = false) {
    auto &d = device();
    const int n = p.n;
    const size_t nn = size_t(n) * n;
    const float one = 1.f, zero = 0.f;
    s.field.reserve(nn);
    s.column.reserve(n);
    static const bool balanced = [] {
        const char *setting = std::getenv("IITM_CHART_METRIC");
        return !setting || std::string(setting) != "unitary";
    }();
    const float *irregular = p.irregular.p;
    if (!balanced) {
        s.x.reserve(nn);
        chart_weighted<<<chart_blocks(nn), 256>>>(s.modes.p, irregular, n, s.x.p);
        CHECK(cudaGetLastError());
        irregular = s.x.p;
    }
    // One dense temporary suffices for both terms of A^T A + B^T B.
    if (p.spill()) {
        s.vt.reserve(nn);
        upload_array(s.vt, p.host_a);
    }
    CHECK(cublasSsyrk(d.blas, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_T, n, n, &one,
                      p.spill() ? s.vt.p : p.regular.p, n, &zero, s.field.p, n));
    if (p.spill()) {
        upload_array(s.vt, p.host_b);
        irregular = s.vt.p;
    }
    CHECK(cublasSsyrk(d.blas, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_T, n, n, &one, irregular, n, &one, s.field.p, n));
    chart_column_factors<<<chart_blocks(n), 256>>>(s.field.p, n, s.column.p);
    chart_scale_gram<<<chart_blocks(nn), 256>>>(s.field.p, s.column.p, n);
    if (!p.spill())
        chart_scale_columns<<<chart_blocks(nn), 256>>>(p.regular.p, p.irregular.p, s.column.p, n);
    CHECK(cudaGetLastError());
    int lwork = 0;
    CHECK(cusolverDnSpotrf_bufferSize(d.solver, CUBLAS_FILL_MODE_UPPER, n, s.field.p, n, &lwork));
    s.work.reserve(lwork);
    CHECK(cusolverDnSpotrf(d.solver, CUBLAS_FILL_MODE_UPPER, n, s.field.p, n, s.work.p, lwork, d.info.p));
    int info = 0;
    CHECK(cudaMemcpy(&info, d.info.p, sizeof(info), cudaMemcpyDeviceToHost));
    if (info)
        throw std::runtime_error("chart Gram matrix is not positive definite; orthonormalize more often");
    if (p.spill()) {
        // B is already resident. Reuse its buffer for A after the solve.
        for (auto *block : {&p.host_b, &p.host_a}) {
            if (block == &p.host_a) upload_array(s.vt, *block);
            chart_scale_columns<<<chart_blocks(nn), 256>>>(s.vt.p, nullptr, s.column.p, n);
            CHECK(cudaGetLastError());
            CHECK(cublasStrsm(d.blas, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_N,
                              CUBLAS_DIAG_NON_UNIT, n, n, &one, s.field.p, n, s.vt.p, n));
            if (keep_regular && block == &p.host_a)
                s.cached = &p;
            else
                CHECK(cudaMemcpy(block->data(), s.vt.p, nn*sizeof(float), cudaMemcpyDeviceToHost));
        }
    }
    chart_diagonal<<<chart_blocks(n), 256>>>(s.field.p, n, s.column.p);
    CHECK(cudaGetLastError());
    std::vector<float> diagonal(n);
    CHECK(cudaMemcpy(diagonal.data(), s.column.p, n * sizeof(float), cudaMemcpyDeviceToHost));
    float low = diagonal[0], high = diagonal[0];
    for (float v : diagonal) {
        low = std::min(low, v);
        high = std::max(high, v);
    }
    if (p.spill()) return double(high) / low;
    CHECK(cublasStrsm(d.blas, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, n, n,
                      &one, s.field.p, n, p.regular.p, n));
    CHECK(cublasStrsm(d.blas, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, n, n,
                      &one, s.field.p, n, p.irregular.p, n));
    return double(high) / low;
}
bool chart_modes(ChartStorage &s, ChartPart &p, const std::vector<ChartMode> &modes, bool defer = false) {
    if (int(modes.size()) != p.n)
        throw std::invalid_argument("chart mode count differs from the uploaded chart");
    upload_array(s.modes, modes);
    bool shifted = false;
    for (const auto &v : modes)
        shifted = shifted || v.shift;
    if (shifted && p.spill()) {
        // Apply the same exact powers of two as chart_rescale, before Gram.
        const int n = p.n;
        if (defer) {
            for (const auto &mode : modes)
                if (std::abs(mode.shift)>126) throw std::runtime_error("excessive chart rescaling");
            return true;
        }
        std::vector<float> fa(n), fb(n);
        for (int i=0; i<n; ++i) {
            if (std::abs(modes[i].shift)>126) throw std::runtime_error("excessive chart rescaling");
            fa[i] = std::ldexp(1.f,modes[i].shift);
            fb[i] = std::ldexp(1.f,-modes[i].shift);
        }
#pragma omp parallel for schedule(static)
        for (int j=0; j<n; ++j) {
            float *a = p.host_a.data()+size_t(j)*n, *b = p.host_b.data()+size_t(j)*n;
#pragma omp simd
            for (int i=0; i<n; ++i) {
                a[i] *= fa[i];
                b[i] *= fb[i];
            }
        }
    } else if (shifted) {
        chart_rescale<<<chart_blocks(size_t(p.n) * p.n), 256>>>(s.modes.p, p.n, p.n, p.regular.p, p.irregular.p);
        CHECK(cudaGetLastError());
    }
    return false;
}
#include "chart_series.inc"
#include "chart_concentration.inc"
#include "chart_id.inc"
#include "chart_inner.inc"
} // namespace
void cuda_chart_upload(int part, int n, int q, std::vector<float> &regular,
                       std::vector<float> &irregular, const std::vector<int> &same_m_pairs) {
    auto &p = chart_storage().part[part];
    const size_t nn = size_t(n) * n;
    if (regular.size() != nn || irregular.size() != nn || q > n)
        throw std::invalid_argument("chart upload dimensions");
    angular_id(part).band = -1;
    p.groups.m.clear();
    p.n = n;
    p.q = q;
    const char *limit = std::getenv("IITM_CHART_HOST_FROM");
    if (limit && n >= std::stoi(limit)) {
        if (!std::getenv("IITM_CHART_TILE") || std::getenv("IITM_CHART_METRIC"))
            throw std::invalid_argument("host charts require tiled columns and the default balanced metric");
        p.host_a.swap(regular);
        p.host_b.swap(irregular);
    } else {
        upload_array(p.regular, regular);
        upload_array(p.irregular, irregular);
    }
    p.pair_count = same_m_pairs.size() / 2;
    if (p.pair_count)
        upload_array(p.pairs, same_m_pairs);
}
double cuda_chart_layer(int part, const std::vector<ChartMode> &modes, const ChartLayer &layer,
                        const std::vector<double> &fourier) {
    auto &s = chart_storage();
    auto &shell = shell_storage();
    auto &d = device();
    auto &p = s.part[part];
    const int full = p.n, nt = layer.nodes;
    const float one = 1.f, zero = 0.f;
    const char *tile_env = std::getenv("IITM_CHART_TILE");
    const int width = tile_env ? std::min(full, std::stoi(tile_env)) : full;
    if (width <= 0) throw std::invalid_argument("IITM_CHART_TILE must be positive");
    PolarProduct polar;
    const bool factored = polar.prepare(p, modes, layer, width);
    const char *pipeline = std::getenv("IITM_CHART_PIPELINE");
    // Restricted to unsplit host-backed polar products. A dense layer or
    // change of part must first recover the current host state.
    const bool stream = factored && p.spill() && !layer.eigen && pipeline &&
                        std::string(pipeline) == "1" && (layer.orthonormalize || s.cached == &p) &&
                        s.transfers.prepare(size_t(full)*width);
    if (!stream || layer.orthonormalize) s.flush_regular();
    const bool rescale_tile = chart_modes(s,p,modes,stream && !layer.orthonormalize);
    double spread = 0.;
    if (layer.orthonormalize)
        spread = chart_orthonormalize(s, p, stream);
    if (layer.new_weights) {
        std::vector<float> weights(fourier.begin(), fourier.end());
        upload_array(s.weights, weights);
    }
    ChartSelection active{full,p.q,s.modes.p};
    AngularID *id = layer.interpolation ? &angular_id(part) : nullptr;
    if (id)
        id->prepare(full, *layer.interpolation, active, s);
    else if (!factored)
        active.select(s, shell, layer);
    const int n=active.n, q=active.q;
    const bool inner = id && id->band >= 10;
    const size_t nn = size_t(full) * full, qq = size_t(q) * q, qn = size_t(id ? p.q : q) * full;
    // Gram is dead before assembly. Once Vr contains the radial response,
    // the two q by q temporary matrices become column buffers for the march.
    const size_t nw = size_t(full) * width, qw = size_t(id ? p.q : q) * width;
    s.field.reserve(nn);
    if (!factored && !p.spill()) s.vr.reserve(qq);
    float *vt = s.field.p, *vr = s.vr.p;
    float *host_a_tile = nullptr, *host_b_tile = nullptr;
    float *field, *x, *radial, *rx, *response;
    float *coupled = nullptr;
    if (factored) {
        // Four q x q radial buffers fit inside the Gram workspace except for
        // a slight imbalance of electric and magnetic counts in sector zero.
        s.field.reserve(std::max(nn,4*qq));
        vr = s.field.p;
        vt = vr + qq;
        coupled = vt + qq;
        response = coupled + qq;
    } else if (p.spill()) {
        // Share the orthogonalization workspace between Vr, the radial
        // factors, and the column tiles. The first qq entries remain live.
        s.vt.reserve(std::max({nn, 3*qq, qq+4*nw+2*qw}));
        vr = s.vt.p;
        response = vr + 2*qq;
        field = vr + qq;
        x = field + nw;
        radial = x + nw;
        rx = radial + qw;
        host_a_tile = rx + qw;
        host_b_tile = host_a_tile + nw;
    } else if (tile_env) {
        s.coupled.reserve(std::max(2*qq, 2*(nw+qw)));
        response = s.coupled.p + qq;
        field = s.coupled.p;
        x = field + nw;
        radial = x + nw;
        rx = radial + qw;
    } else {
        s.vt.reserve(nn);
        s.x.reserve(nn);
        s.coupled.reserve(inner ? 4 * qq : qq);
        s.response.reserve(inner ? 4 * qq : qq);
        s.radial_field.reserve(qn);
        s.radial_x.reserve(inner ? std::max(qn, 2 * size_t(q) * full) : qn);
        response = s.response.p;
        field = s.vt.p;
        x = s.x.p;
        radial = s.radial_field.p;
        rx = s.radial_x.p;
    }
    if (!factored) coupled = p.spill() ? vr+qq : s.coupled.p;
    const bool spectral = q && !inner && layer.spectral_bound >= 0.;
    const auto poly = spectral ? radial_polynomial(q, layer.spectral_bound) : RadialPolynomial{};
    const double inv_eps = layer.inv_eps * (poly.count == 1 ? poly.c0 : 1.);
    const int dim = factored ? q : n;
    const unsigned tiles = unsigned((dim + chart_tile - 1) / chart_tile);
    chart_assemble<<<dim3(tiles, tiles), dim3(chart_tile, chart_tile)>>>(
        active.modes, dim, q, layer.eigen, shell.pi.p, shell.tau.p, shell.angular.p, s.weights.p, nt, layer.begin,
        layer.end, layer.material, inv_eps, vt, vr);
    CHECK(cudaGetLastError());
    if (!inner && p.pair_count && (layer.begin > 0 || layer.end < nt)) {
        chart_same_m<<<chart_blocks(32 * p.pair_count), 256>>>(
            active.modes, dim, q, p.pairs.p, p.pair_count, active.inverse, shell.pi.p, shell.tau.p, shell.angular.p, s.weights.p, nt,
            layer.begin, layer.end, layer.material, inv_eps, vt, vr);
        CHECK(cudaGetLastError());
    }
    if (!inner && q && poly.count != 1) {
        // response = (I + Vr C Vt_ee C)^-1 Vr, formed once for all incident columns.
        if (id) {
            // A = H_e^T C H_e is symmetric. The compact tangential
            // matrix leaves room in the full workspace for a q by q transpose.
            if (size_t(n) * n + qq > nn)
                throw std::runtime_error("no room for ID coupling");
            float *trans = vt + size_t(n) * n;
            id->product<2>(vt, n, response, q, q, true);
            CHECK(cublasSgeam(d.blas, CUBLAS_OP_T, CUBLAS_OP_T, q, q, &one, response, q, &zero, response, q, trans, q));
            id->product<2>(trans, q, coupled, q, q, true);
        } else {
            chart_coupled<<<chart_blocks(qq), 256>>>(active.modes, vt, dim, q, coupled);
            CHECK(cudaGetLastError());
        }
        CHECK(cublasSgemm(d.blas, CUBLAS_OP_N, CUBLAS_OP_N, q, q, q, &one, vr, q, coupled, q, &zero,
                          response, q));
        const bool approximated = spectral
                                      ? chart_polynomial_response(q, response, vr, coupled, poly)
                                      : radial_series_tolerance() && chart_series_response(q, response, vr, coupled);
        if (!approximated) {
            chart_add_identity<<<chart_blocks(q), 256>>>(response, q);
            CHECK(cudaGetLastError());
            int lwork = 0;
            CHECK(cusolverDnSgetrf_bufferSize(d.solver, q, q, response, q, &lwork));
            // The product Vt_ee has already been consumed by the GEMM.
            float *lu_work = coupled;
            if (size_t(lwork) > qq) {
                s.work.reserve(lwork);
                lu_work = s.work.p;
            }
            bool no_pivot = false;
            if (layer.check_no_pivot) {
                CHECK(cudaMemset(d.info.p, 0, sizeof(int)));
                chart_check_dominance<<<q, 256>>>(response, q, d.info.p);
                CHECK(cudaGetLastError());
                int reject;
                CHECK(cudaMemcpy(&reject, d.info.p, sizeof(int), cudaMemcpyDeviceToHost));
                no_pivot = reject == 0;
                if (std::getenv("IITM_CHART_LOG"))
                    std::fprintf(stderr, "radial LU q=%d %s\n", q, no_pivot ? "dominant" : "pivoted");
            }
            if (!no_pivot)
                d.piv.reserve(q);
            CHECK(cusolverDnSgetrf(d.solver, q, q, response, q, lu_work, no_pivot ? nullptr : d.piv.p, d.info.p));
            d.check_info();
            if (no_pivot) {
                CHECK(cublasStrsm(d.blas, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N,
                                  CUBLAS_DIAG_UNIT, q, q, &one, response, q, vr, q));
                CHECK(cublasStrsm(d.blas, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_N,
                                  CUBLAS_DIAG_NON_UNIT, q, q, &one, response, q, vr, q));
            } else {
                CHECK(cusolverDnSgetrs(d.solver, CUBLAS_OP_N, q, q, response, q, d.piv.p, vr, q, d.info.p));
                d.check_info();
            }
        }
    }
    shell.invalid.reserve(1);
    CHECK(cudaMemset(shell.invalid.p, 0, sizeof(int)));
    if (inner) {
        inner_layer(*id, layer, p, s.modes.p, n, q, vt, vr, response, coupled, field, x, radial, rx, shell.invalid.p);
    } else if (factored) {
        polar.advance(s, p, layer, vr, stream, rescale_tile);
    } else
        for (int first = 0; first < full; first += width) {
            const int cols = std::min(width, full - first);
            const unsigned blocks = chart_blocks(size_t(n) * cols);
            const size_t base = size_t(first) * full, bytes = size_t(cols) * full * sizeof(float);
            float *a = p.spill() ? host_a_tile : p.regular.p + base;
            float *b = p.spill() ? host_b_tile : p.irregular.p + base;
            if (p.spill()) {
                CHECK(cudaMemcpy(a, p.host_a.data() + base, bytes, cudaMemcpyHostToDevice));
                CHECK(cudaMemcpy(b, p.host_b.data() + base, bytes, cudaMemcpyHostToDevice));
            }
            if (id) {
                chart_field<<<chart_blocks(size_t(full) * cols), 256>>>(s.modes.p, a, b, full, p.q, cols, x, rx,
                                                                        nullptr, full);
                CHECK(cudaGetLastError());
                id->product<0>(x, full, field, n, cols);
                id->product<0>(rx, p.q, radial, q, cols, true);
            } else {
                chart_field<<<blocks, 256>>>(active.modes, a, b, n, q, cols, field, radial, active.rows, full);
                CHECK(cudaGetLastError());
            }
            CHECK(cublasSgemm(d.blas, CUBLAS_OP_N, CUBLAS_OP_N, n, cols, n, &one, vt, n, field, n, &zero, x, n));
            if (q) {
                const unsigned rb = chart_blocks(size_t(q) * cols);
                if (id)
                    id->product<2, true>(x, n, radial, q, cols, true);
                else {
                    chart_radial_rhs<<<rb, 256>>>(active.modes, x, n, q, cols, radial);
                    CHECK(cudaGetLastError());
                }
                CHECK(cublasSgemm(d.blas, CUBLAS_OP_N, CUBLAS_OP_N, q, cols, q, &one, vr, q, radial, q, &zero, rx, q));
                if (id)
                    id->product<2>(rx, q, radial, q, cols, true);
                else {
                    chart_radial_scale<<<rb, 256>>>(active.modes, rx, n, q, cols, radial);
                    CHECK(cudaGetLastError());
                }
                CHECK(cublasSgemm(d.blas, CUBLAS_OP_N, CUBLAS_OP_N, n, cols, q, &one, vt, n, radial, q, &one, x, n));
            }
            if (id) {
                id->product<1>(x, n, field, full, cols);
                id->product<1>(rx, q, radial, p.q, cols, true);
                chart_update<<<chart_blocks(size_t(full) * cols), 256>>>(s.modes.p, field, radial, full, p.q, cols, a,
                                                                         b, shell.invalid.p);
            } else
                chart_update<<<blocks, 256>>>(active.modes, x, rx, n, q, cols, a, b, shell.invalid.p, active.rows,
                                              full);
            CHECK(cudaGetLastError());
            if (p.spill()) {
                CHECK(cudaMemcpy(p.host_a.data() + base, a, bytes, cudaMemcpyDeviceToHost));
                CHECK(cudaMemcpy(p.host_b.data() + base, b, bytes, cudaMemcpyDeviceToHost));
            }
        }
    int invalid = 0;
    CHECK(cudaMemcpy(&invalid, shell.invalid.p, sizeof(invalid), cudaMemcpyDeviceToHost));
    if (invalid)
        throw std::runtime_error("nonfinite CUDA chart layer");
    return spread;
}
void cuda_chart_snapshot(int part, std::vector<float> &regular, std::vector<float> &irregular) {
    // Intermediate saves only read the chart and never perturb the layer recurrence.
    chart_storage().flush_regular();
    auto &p = chart_storage().part[part];
    const size_t nn = size_t(p.n) * p.n;
    if (p.spill()) {
        regular = p.host_a;
        irregular = p.host_b;
        return;
    }
    regular.resize(nn);
    irregular.resize(nn);
    CHECK(cudaMemcpy(regular.data(), p.regular.p, nn * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(irregular.data(), p.irregular.p, nn * sizeof(float), cudaMemcpyDeviceToHost));
}
double cuda_chart_matrix(int part, const std::vector<ChartMode> &modes, std::vector<float> &y,
                         const ChartSink &sink, const ChartSink32 &sink32) {
    auto &s = chart_storage();
    auto &d = device();
    auto &p = s.part[part];
    const int n = p.n;
    const size_t nn = size_t(n) * n;
    s.flush_regular();
    s.transfers.release();
    chart_modes(s, p, modes);
    const double spread = chart_orthonormalize(s, p);
    // Free the layer buffers: the two complex matrices need their room.
    for (auto *b : {&s.vt, &s.field, &s.x, &s.vr, &s.coupled, &s.response, &s.radial_field, &s.radial_x})
        b->release();
    if (p.spill()) {
        if (sink || !sink32) throw std::invalid_argument("host charts require projected FP32 output");
        // Construct M in slabs. Neither a full complex RHS nor a second
        // copy of the full complex solution is required on the host.
        const int chunk = std::min(n, 512);
        Buffer<cuFloatComplex> m, rhs, work;
        m.reserve(nn);
        std::vector<float> tile(2*size_t(chunk)*n);
        for (int first=0; first<n; first+=chunk) {
            const int cols = std::min(chunk,n-first);
#pragma omp parallel for schedule(static)
            for (int j=0; j<cols; ++j)
                for (int i=0; i<n; ++i) {
                    const size_t k = size_t(j)*n+i, id = size_t(first)*n+k;
                    tile[2*k] = p.host_a[id];
                    tile[2*k+1] = p.host_b[id]*modes[i].weight;
                }
            CHECK(cudaMemcpy(m.p+size_t(first)*n,tile.data(),size_t(cols)*n*sizeof(cuFloatComplex),cudaMemcpyHostToDevice));
        }
        int lwork=0;
        CHECK(cusolverDnCgetrf_bufferSize(d.solver,n,n,m.p,n,&lwork));
        work.reserve(lwork);
        d.piv.reserve(n);
        CHECK(cusolverDnCgetrf(d.solver,n,n,m.p,n,work.p,d.piv.p,d.info.p));
        d.check_info();
        work.release();
        rhs.reserve(size_t(chunk)*n);
        for (int first=0; first<n; first+=chunk) {
            const int cols = std::min(chunk,n-first);
#pragma omp parallel for schedule(static)
            for (int j=0; j<n; ++j)
                for (int i=0; i<cols; ++i) {
                    const size_t k = size_t(i)*n+j;
                    tile[2*k] = 0;
                    tile[2*k+1] = -p.host_b[size_t(j)*n+first+i];
                }
            const size_t bytes = size_t(cols)*n*sizeof(cuFloatComplex);
            CHECK(cudaMemcpy(rhs.p, tile.data(), bytes, cudaMemcpyHostToDevice));
            CHECK(cusolverDnCgetrs(d.solver,CUBLAS_OP_T,n,cols,m.p,n,d.piv.p,rhs.p,n,d.info.p));
            d.check_info();
            CHECK(cudaMemcpy(tile.data(),rhs.p,bytes,cudaMemcpyDeviceToHost));
            sink32(first,cols,tile.data());
        }
        return spread;
    }
    if (sink) {
        // LU and transposed solve adapted from bigflyy/IITM 0d9c83d.
        // Transfer directly in FP64 without allocating a second host matrix.
        Buffer<cuDoubleComplex> m, r, work;
        m.reserve(nn);
        chart_finish_matrix64<<<chart_blocks(nn), 256>>>(s.modes.p, p.regular.p, p.irregular.p, n, m.p);
        CHECK(cudaGetLastError());
        int lwork = 0;
        CHECK(cusolverDnZgetrf_bufferSize(d.solver, n, n, m.p, n, &lwork));
        work.reserve(lwork);
        d.piv.reserve(n);
        CHECK(cusolverDnZgetrf(d.solver, n, n, m.p, n, work.p, d.piv.p, d.info.p));
        d.check_info();
        work.release();
        const int chunk = int(std::max<size_t>(1, std::min<size_t>(n, (size_t(128) << 20) / (16 * size_t(n)))));
        r.reserve(size_t(n) * chunk);
        std::vector<Z> host(size_t(n) * chunk);
        for (int first = 0; first < n; first += chunk) {
            const int count = std::min(chunk, n - first);
            const size_t size = size_t(n) * count;
            chart_finish_rhs64<<<chart_blocks(size), 256>>>(p.irregular.p, n, first, count, r.p);
            CHECK(cudaGetLastError());
            // Y M = -i B  <=>  M^T Y^T = (-i B)^T, column by column of (-i B)^T.
            CHECK(cusolverDnZgetrs(d.solver, CUBLAS_OP_T, n, count, m.p, n, d.piv.p, r.p, n, d.info.p));
            d.check_info();
            CHECK(cudaMemcpy(host.data(), r.p, size * sizeof(Z), cudaMemcpyDeviceToHost));
            sink(first, count, host.data());
        }
        return spread;
    }
    const bool tiled = std::getenv("IITM_CHART_TILE") != nullptr;
    const int chunk = tiled ? std::min(n, 1024) : n;
    Buffer<cuFloatComplex> m, r;
    if (tiled) s.work.release();
    m.reserve(nn);
    if (!tiled) r.reserve(nn);
    chart_finish_input<<<chart_blocks(nn), 256>>>(s.modes.p, p.regular.p, p.irregular.p, n, m.p, r.p);
    CHECK(cudaGetLastError());
    // Keep A intact for the next checkpoint but free its device space during LU.
    std::vector<float> saved;
    if (tiled) {
        saved.resize(nn);
        CHECK(cudaMemcpy(saved.data(), p.regular.p, nn*sizeof(float), cudaMemcpyDeviceToHost));
        p.regular.release();
    }
    int lwork = 0;
    CHECK(cusolverDnCgetrf_bufferSize(d.solver, n, n, m.p, n, &lwork));
    Buffer<cuFloatComplex> work;
    work.reserve(lwork);
    d.piv.reserve(n);
    CHECK(cusolverDnCgetrf(d.solver, n, n, m.p, n, work.p, d.piv.p, d.info.p));
    d.check_info();
    work.release();
    // Y M = -i B  <=>  M^T Y^T = (-i B)^T.
    y.resize(sink32 ? 2*size_t(n)*chunk : 2*nn);
    r.reserve(size_t(n)*chunk);
    for (int first = 0; first < n; first += chunk) {
        const int cols = std::min(chunk, n-first);
        const size_t count = size_t(n)*cols;
        if (tiled) {
            chart_finish_rhs32<<<chart_blocks(count), 256>>>(p.irregular.p, n, first, cols, r.p);
            CHECK(cudaGetLastError());
        }
        CHECK(cusolverDnCgetrs(d.solver, CUBLAS_OP_T, n, cols, m.p, n, d.piv.p, r.p, n, d.info.p));
        d.check_info();
        CHECK(cudaMemcpy(y.data()+(sink32 ? 0 : 2*size_t(first)*n), r.p, count*sizeof(cuFloatComplex), cudaMemcpyDeviceToHost));
        if (sink32) sink32(first,cols,y.data());
    }
    if (tiled) {
        m.release();
        upload_array(p.regular, saved);
    }
    return spread;
}

// A projection of a dense lossless T onto one real phase can have nearly
// dependent columns. Forming its Gram matrix after casting to float can lose
// positive definiteness. Condition this one handoff in FP64; later layers
// start with an orthogonal basis and use only the ordinary FP32 recurrence.
void cuda_chart_condition(int n, std::vector<double> &regular, std::vector<double> &irregular) {
    auto &d = device();
    const size_t count = size_t(n) * n;
    if (regular.size() != count || irregular.size() != count || !n)
        throw std::invalid_argument("invalid FP64 chart dimensions");
    Buffer<double> a, b, gram, work;
    upload_array(a, regular);
    upload_array(b, irregular);
    gram.reserve(count);
    const double one = 1., zero = 0.;
    CHECK(cublasDsyrk(d.blas, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_T, n, n, &one, a.p, n, &zero, gram.p, n));
    CHECK(cublasDsyrk(d.blas, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_T, n, n, &one, b.p, n, &one, gram.p, n));
    int lwork = 0;
    CHECK(cusolverDnDpotrf_bufferSize(d.solver, CUBLAS_FILL_MODE_UPPER, n, gram.p, n, &lwork));
    work.reserve(lwork);
    CHECK(cusolverDnDpotrf(d.solver, CUBLAS_FILL_MODE_UPPER, n, gram.p, n, work.p, lwork, d.info.p));
    int info = 0;
    CHECK(cudaMemcpy(&info, d.info.p, sizeof(info), cudaMemcpyDeviceToHost));
    if (info)
        throw std::runtime_error("FP64 chart Gram factorization failed");
    for (double *matrix : {a.p, b.p})
        CHECK(cublasDtrsm(d.blas, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_N,
                          CUBLAS_DIAG_NON_UNIT, n, n, &one, gram.p, n, matrix, n));
    CHECK(cudaMemcpy(regular.data(), a.p, count * sizeof(double), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(irregular.data(), b.p, count * sizeof(double), cudaMemcpyDeviceToHost));
}
