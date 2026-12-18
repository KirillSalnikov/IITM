// Device estimate of ||A||_1. Sum absolute values in double and round the
// column bounds up to float before a nonnegative integer atomic maximum.
__global__ void chart_series_norm(const float *a, int q, int *bound) {
    const int lane = threadIdx.x;
    const float *column = a + size_t(blockIdx.x) * q;
    double sum = 0.;
    for (int i = lane; i < q; i += blockDim.x)
        sum += fabs(double(column[i]));
    __shared__ double partial[256];
    partial[lane] = sum;
    __syncthreads();
    for (int stride = 128; stride; stride /= 2) {
        if (lane < stride)
            partial[lane] += partial[lane + stride];
        __syncthreads();
    }
    if (!lane) {
        const float b = isfinite(partial[0]) ? __double2float_ru(partial[0] * (1. + 1.e-10)) : 1.f;
        atomicMax(bound, __float_as_int(b));
    }
}
__global__ void chart_series_difference(float *out, const float *vr, const float *av, size_t count) {
    const size_t k = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k < count)
        out[k] = vr[k] - av[k];
}
// The old coupled matrix is dead. Reuse it, even for host-backed and
// factored packets. Never modify vr or A if we fall back to LU.
bool chart_series_response(int q, const float *a, float *vr, float *work) {
    auto &d = device();
    CHECK(cudaMemset(d.info.p, 0, sizeof(int)));
    chart_series_norm<<<q, 256>>>(a, q, d.info.p);
    CHECK(cudaGetLastError());
    float bound;
    CHECK(cudaMemcpy(&bound, d.info.p, sizeof(float), cudaMemcpyDeviceToHost));
    const int count = radial_choice(q, bound);
    if (!count)
        return false;
    if (count > 1) {
        const float one = 1.f, zero = 0.f, neg = -1.f;
        const size_t qq = size_t(q) * q;
        CHECK(cublasSgemm(d.blas, CUBLAS_OP_N, CUBLAS_OP_N, q, q, q, &one, a, q, vr, q, &zero, work, q));
        chart_series_difference<<<chart_blocks(qq), 256>>>(count == 2 ? vr : work, vr, work, qq);
        CHECK(cudaGetLastError());
        if (count == 3)
            CHECK(cublasSgemm(d.blas, CUBLAS_OP_N, CUBLAS_OP_N, q, q, q, &neg, a, q, work, q, &one, vr, q));
    }
    return true;
}
__global__ void chart_series_linear(float *out, const float *vr, const float *av, size_t count, float c, float d) {
    const size_t k = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k < count)
        out[k] = c * vr[k] + d * av[k];
}
// Degree zero was folded into assembly. Higher degrees use Horner in the
// existing radial buffers. No device norm readback or square root of Vr.
bool chart_polynomial_response(int q, const float *a, float *vr, float *work, const RadialPolynomial &p) {
    if (!p.count)
        return false;
    auto &d = device();
    const float one = 1.f, zero = 0.f;
    const size_t qq = size_t(q) * q;
    CHECK(cublasSgemm(d.blas, CUBLAS_OP_N, CUBLAS_OP_N, q, q, q, &one, a, q, vr, q, &zero, work, q));
    if (p.count == 2) {
        chart_series_linear<<<chart_blocks(qq), 256>>>(vr, vr, work, qq, float(p.c0), float(p.c1));
    } else {
        chart_series_linear<<<chart_blocks(qq), 256>>>(work, vr, work, qq, float(p.c1), float(p.c2));
        CHECK(cudaGetLastError());
        const float c0 = float(p.c0);
        CHECK(cublasSgemm(d.blas, CUBLAS_OP_N, CUBLAS_OP_N, q, q, q, &one, a, q, work, q, &c0, vr, q));
    }
    CHECK(cudaGetLastError());
    return true;
}
