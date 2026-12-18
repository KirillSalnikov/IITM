// Inner layers of a prism with half-height >= circumradius.
// Write the material as a homogeneous sphere minus equatorial air patches.
// Eliminate the homogeneous sphere exactly before compressing the patches.
__device__ float sphere_diagonal(ChartMode m, double strength) {
    double ll = m.momentum * m.momentum;
    return float(strength * m.norm * m.norm * 2. * ll / sqrt(4. * ll + 1.));
}
__global__ void inner_diagonal(const ChartMode *modes, int n, double strength, float *diagonal) {
    const int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < n)
        diagonal[i] = sphere_diagonal(modes[i], strength);
}
__global__ void inner_feedback(const ChartGroup *groups, const ChartMode *modes, const float *h, int q, float *f,
                               const float *diagonal, float inv_eps) {
    const ChartGroup b = groups[blockIdx.x];
    // Order of the reduced feedback is radial followed by electric-tangential.
    for (int k = blockIdx.y * blockDim.x + threadIdx.x; k < b.rank * b.rank; k += blockDim.x * gridDim.y) {
        const int i = k % b.rank, j = k / b.rank;
        float a = 0.f, s = 0.f;
        for (int t = 0; t < b.count; ++t) {
            const auto v = modes[b.row + t];
            const float cc = v.c * diagonal[b.row + t];
            const float term =
                h[b.offset + t + b.count * i] * h[b.offset + t + b.count * j] * v.c / (1.f + cc * cc * inv_eps);
            a += term;
            s += term * cc;
        }
        const int pos = b.start + i + (b.start + j) * 2 * q;
        f[pos] = s;
        f[pos + q] = -a;
        f[pos + 2 * q * q] = a;
        f[pos + 2 * q * q + q] = s * inv_eps;
    }
}

template <bool finish>
__global__ void inner_fields(const ChartMode *modes, int n, int q, const float *diagonal, float inv_eps, float *regular,
                             float *irregular, float *t, float *r, int *invalid) {
    const size_t id = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (id >= size_t(n) * n)
        return;
    const int row = id % n;
    const auto v = modes[row];
    const float d = diagonal[row], a = regular[id], b = irregular[id];
    const float ft = v.jt * a + v.yt * b;
    float xt = ft, xr = 0.f;
    if (row < q) {
        const size_t rpos = row + size_t(q) * (id / n);
        const float u = d * v.c;
        const float fr = v.jr * a + v.yr * b;
        const float den = 1.f + u * u * inv_eps;
        xt = (ft + u * inv_eps * fr) / den;
        xr = (fr - u * ft) / den;
        if (finish) {
            const float z = t[id], w = r[rpos];
            xt = d * xt - (z + u * w) / den;
            xr = d * inv_eps * xr - (w - u * inv_eps * z) / den;
        } else
            r[rpos] = xr;
    } else if (finish)
        xt = d * ft - t[id];
    if (finish) {
        const float ra = a + (v.yt * xt + v.yr * xr);
        const float rb = b - (v.jt * xt + v.jr * xr);
        regular[id] = ra;
        irregular[id] = rb;
        if (!isfinite(ra) || !isfinite(rb))
            atomicExch(invalid, 1);
    } else
        t[id] = xt;
}

// With B=diag(Vr,Vt_ee) of the air patch and F the local feedback,
// compute U=(I-F B)^-1 F by three doublings (powers 0 through 7).
// Existing dense buffers are reused before the field projection.
void inner_layer(AngularID &id, const ChartLayer &layer, const ChartPart &p, const ChartMode *modes, int n, int q,
                 float *vt, float *vr, float *feedback, float *power, float *field, float *x, float *radial, float *rx,
                 int *invalid) {
    const int l = 2 * q, full = p.n, stride = n + q;
    if (stride > full)
        throw std::runtime_error("inner projection exceeds workspace");
    const double strength = layer.material * (3.14159265358979323846 / 6.);
    auto &d = device();
    const float zero = 0.f, one = 1.f;
    auto mm = [&](int rows, int cols, int depth, const float *a, int lda, const float *b, int ldb, float *dst, int ldc,
                  bool add = false) {
        CHECK(cublasSgemm(d.blas, CUBLAS_OP_N, CUBLAS_OP_N, rows, cols, depth, &one, a, lda, b, ldb, add ? &one : &zero,
                          dst, ldc));
    };
    auto &column = chart_storage().column;
    column.reserve(full);
    inner_diagonal<<<chart_blocks(full), 256>>>(modes, full, strength, column.p);
    CHECK(cudaGetLastError());
    CHECK(cudaMemset(feedback, 0, size_t(l) * l * sizeof(float)));
    inner_feedback<<<dim3(id.electric_groups, (id.max_rows * id.max_rows + 127) / 128), 128>>>(
        id.groups.p, modes, id.h.p, q, feedback, column.p, float(layer.inv_eps));
    CHECK(cudaGetLastError());
    mm(l, q, q, feedback, l, vr, q, power, l);
    mm(l, q, q, feedback + size_t(l) * q, l, vt, n, power + size_t(l) * q, l);
    // U <- U + M U. Use beta=1 on a separate copy, never alias a GEMM input.
    float *next = field, *scratch = x;
    for (int step = 0; step < 3; ++step) {
        CHECK(cudaMemcpy(next, feedback, size_t(l) * l * sizeof(float), cudaMemcpyDeviceToDevice));
        mm(l, l, l, power, l, feedback, l, next, l, true);
        std::swap(feedback, next);
        if (step < 2) {
            mm(l, l, l, power, l, power, l, scratch, l);
            std::swap(power, scratch);
        }
    }
    // The final odd doubling left U in the original field buffer.
    // Move it out before overwriting the full field.
    CHECK(cudaMemcpy(next, feedback, size_t(l) * l * sizeof(float), cudaMemcpyDeviceToDevice));
    feedback = next;
    inner_fields<false><<<chart_blocks(size_t(full) * full), 256>>>(modes, full, p.q, column.p, float(layer.inv_eps),
                                                                    p.regular.p, p.irregular.p, x, rx, invalid);
    CHECK(cudaGetLastError());
    id.product<0>(x, full, field, n, full);
    id.product<0>(rx, p.q, radial, q, full, true);
    mm(q, full, q, vr, q, radial, q, x, stride);
    mm(n, full, n, vt, n, field, n, x + q, stride);
    mm(l, full, l, feedback, l, x, stride, rx, l);
    mm(q, full, q, vr, q, rx, l, x, stride, true);
    mm(n, full, q, vt, n, rx + q, l, x + q, stride, true);
    id.product<1>(x + q, stride, field, full, full);
    id.product<1>(x, stride, radial, p.q, full, true);
    inner_fields<true><<<chart_blocks(size_t(full) * full), 256>>>(modes, full, p.q, column.p, float(layer.inv_eps),
                                                                   p.regular.p, p.irregular.p, field, radial, invalid);
    CHECK(cudaGetLastError());
}
