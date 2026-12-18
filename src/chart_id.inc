// Device counterpart of chart_id.hpp. A group never crosses a polarization
// or an azimuthal order. Compact and physical rows are consecutive in both.
struct AngularID {
    int band = -1;
    Buffer<int> rows, inverse;
    Buffer<ChartGroup> groups;
    Buffer<int2> reduce, expand;
    Buffer<float> table, h, coupling;
    int group_count = 0, max_rows = 0, electric_groups = 0;
    int reductions = 0, expansions = 0, radial_reductions = 0, radial_expansions = 0;
    void prepare(int full, const ChartInterpolation &plan, ChartSelection &active, ChartStorage &s);
    // type 0 compresses H^T, type 1 expands H, type 2 applies H^T C H.
    template <int type, bool subtract = false>
    void product(const float *in, int ld, float *out, int ldo, int cols, bool electric = false);
};

__global__ void chart_id_weights(const ChartGroup *groups, const int *rows, const ChartMode *modes, const float *table,
                                 float *h) {
    const ChartGroup b = groups[blockIdx.x];
    // The principal material matrix already includes the pivot dispersion factors.
    for (int i = threadIdx.x; i < b.count * b.rank; i += blockDim.x) {
        const auto m = modes[b.row + i % b.count], p = modes[rows[b.start + i / b.count]];
        const double a = m.momentum * m.momentum, z = p.momentum * p.momentum;
        const double scale = m.norm / p.norm * sqrt((a * sqrt(4. * z + 1.)) / (z * sqrt(4. * a + 1.)));
        h[b.offset + i] = float(scale * table[b.offset + i]);
    }
}
__global__ void chart_id_coupling(const ChartGroup *groups, const ChartMode *modes, const float *h, float *c) {
    const ChartGroup b = groups[blockIdx.x];
    // Symmetric, column-major, using the same leading dimension as H.
    for (int k = blockIdx.y * blockDim.x + threadIdx.x; k < b.rank * b.rank; k += blockDim.x * gridDim.y) {
        const int i = k % b.rank, j = k / b.rank;
        if (j < i)
            continue;
        float sum = 0.f;
        for (int t = 0; t < b.count; ++t)
            sum += h[b.offset + t + b.count * i] * modes[b.row + t].c * h[b.offset + t + b.count * j];
        c[b.offset + i + b.count * j] = c[b.offset + j + b.count * i] = sum;
    }
}
void AngularID::prepare(int full, const ChartInterpolation &plan, ChartSelection &active, ChartStorage &s) {
    if (band != plan.band) {
        std::vector<int2> up, down;
        std::vector<int> inv(full, -1);
        for (int i = 0; i < int(plan.rows.size()); ++i)
            inv[plan.rows[i]] = i;
        group_count = int(plan.blocks.size());
        electric_groups = 0;
        max_rows = 0;
        for (int i = 0; i < group_count; ++i) {
            const ChartGroup &b = plan.blocks[i];
            max_rows = std::max(max_rows, b.count);
            for (int row = 0; row < b.count; row += 32)
                up.push_back(make_int2(i, row));
            for (int row = 0; row < b.rank; row += 32)
                down.push_back(make_int2(i, row));
            if (b.electric) {
                electric_groups = i + 1;
                radial_reductions = int(down.size());
                radial_expansions = int(up.size());
            }
        }
        reductions = int(down.size());
        expansions = int(up.size());
        upload_array(groups, plan.blocks);
        upload_array(rows, plan.rows);
        upload_array(inverse, inv);
        upload_array(table, plan.h);
        upload_array(reduce, down);
        upload_array(expand, up);
        h.reserve(plan.h.size());
        coupling.reserve(plan.h.size());
        band = plan.band;
    }
    active.n = int(plan.rows.size());
    active.q = plan.q;
    s.selected.reserve(full);
    chart_pack_modes<<<chart_blocks(active.n), 256>>>(active.modes, s.selected.p, rows.p, inverse.p, active.n);
    CHECK(cudaGetLastError());
    chart_id_weights<<<group_count, 256>>>(groups.p, rows.p, active.modes, table.p, h.p);
    CHECK(cudaGetLastError());
    if (band < 10)
        chart_id_coupling<<<dim3(electric_groups, (max_rows * max_rows + 127) / 128), 128>>>(groups.p, active.modes,
                                                                                             h.p, coupling.p);
    CHECK(cudaGetLastError());
    active.modes = s.selected.p;
    active.rows = rows.p;
    active.inverse = inverse.p;
    if (std::getenv("IITM_CHART_LOG"))
        std::fprintf(stderr, "angular id n=%d kept=%d electric=%d band=%d\n", full, active.n, active.q, band);
}

// 32 x 64 output tile. One dispatch covers all m, including unequal
// group sizes and rank-zero groups (their expanded field is exactly zero).
template <int type, bool subtract>
__global__ void chart_id_apply(const ChartGroup *blocks, const int2 *tiles, const float *coeff, const float *in, int ld,
                               float *out, int ldo, int cols) {
    const int2 job = tiles[blockIdx.x];
    const ChartGroup b = blocks[job.x];
    const int start = job.y, base = 64 * blockIdx.y;
    const int rows = type == 1 ? b.count : b.rank, depth = type == 0 ? b.count : b.rank;
    const int src = type == 0 ? b.row : b.start, dst = type == 1 ? b.row : b.start;
    const int x = threadIdx.x % 16, y = threadIdx.x / 16;
    __shared__ float w[16][33], v[64][17];
    float acc[8][2] = {};
    for (int k = 0; k < depth; k += 16) {
        for (int i = threadIdx.x; i < 32 * 16; i += 128) {
            const int a = i % 32, d = i / 32;
            const int row = start + a, t = k + d;
            w[d][a] =
                (row < rows && t < depth) ? coeff[b.offset + (type == 0 ? t + row * b.count : row + t * b.count)] : 0.f;
        }
        for (int i = threadIdx.x; i < 16 * 64; i += 128) {
            const int d = i % 16, j = i / 16;
            v[j][d] = (k + d < depth && base + j < cols) ? in[src + k + d + size_t(base + j) * ld] : 0.f;
        }
        __syncthreads();
#pragma unroll
        for (int t = 0; t < 16; ++t) {
            const float a = w[t][x], c = w[t][x + 16];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float val = v[y + 8 * j][t];
                acc[j][0] += a * val;
                acc[j][1] += c * val;
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int col = base + y + 8 * j;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int row = start + x + 16 * i;
            if (row < rows && col < cols) {
                float &value = out[dst + row + size_t(col) * ldo];
                value = subtract ? value - acc[j][i] : acc[j][i];
            }
        }
    }
}

template <int type, bool subtract>
void AngularID::product(const float *in, int ld, float *out, int ldo, int cols, bool electric) {
    const int jobs =
        type == 1 ? (electric ? radial_expansions : expansions) : (electric ? radial_reductions : reductions);
    chart_id_apply<type, subtract><<<dim3(jobs, (cols + 63) / 64), 128>>>(
        groups.p, type == 1 ? expand.p : reduce.p, type == 2 ? coupling.p : h.p, in, ld, out, ldo, cols);
    CHECK(cudaGetLastError());
}
AngularID &angular_id(int part) {
    static AngularID basis[2];
    return basis[part];
}
