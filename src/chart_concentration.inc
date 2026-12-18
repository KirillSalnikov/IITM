// Occupation of one vector spherical wave on the current material patch.
// Normalize out contrast, cell size and radial 1/eps. The diagonal is
// independent of azimuth for a single complex m. For a mirror pair the
// sum of the two individual energies bounds either normalized combination.
__global__ void chart_occupation(const ChartMode *modes, int n, int nt, int eigen, const double *pi, const double *tau,
                                 const double *ang, const float *weights, float *energy) {
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (row >= n)
        return;
    const int lane = threadIdx.x & 31;
    const ChartMode mode = modes[row];
    double tang = 0., rad = 0.;
    const size_t base = size_t(mode.index) * nt;
    for (int t = lane; t < nt; t += 32) {
        const double a = pi[base + t], b = tau[base + t], c = ang[base + t];
        tang += weights[t] * (a * a + b * b);
        if (mode.pol)
            rad += weights[t] * c * c;
    }
    for (int stride = 16; stride; stride /= 2) {
        tang += __shfl_down_sync(0xffffffffu, tang, stride);
        rad += __shfl_down_sync(0xffffffffu, rad, stride);
    }
    if (!lane) {
        const double factor = mode.norm * mode.norm * (6. / 3.14159265358979323846) * (eigen && mode.m ? 2. : 1.);
        const double val = factor * fmax(tang, rad * mode.momentum * mode.momentum);
        energy[row] = isfinite(tang) && isfinite(rad) && isfinite(val) ? __double2float_ru(val) : 1.f;
    }
}

__global__ void chart_pack_modes(const ChartMode *in, ChartMode *out, const int *rows, int *inverse, int n) {
    const int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < n) {
        out[i] = in[rows[i]];
        inverse[rows[i]] = i;
    }
}

// Keep the full chart and all incident columns. Pack only the material
// interaction, after balancing and orthogonalizing the full basis.
struct ChartSelection {
    int n, q;
    ChartMode *modes;
    const int *rows = nullptr, *inverse = nullptr;
    void select(ChartStorage &s, ShellStorage &shell, const ChartLayer &layer) {
        if (layer.concentration <= 0. || n < 128 || !q)
            return;
        s.occupation.reserve(n);
        chart_occupation<<<chart_blocks(32ull * n), 256>>>(modes, n, layer.nodes, layer.eigen, shell.pi.p, shell.tau.p,
                                                           shell.angular.p, s.weights.p, s.occupation.p);
        CHECK(cudaGetLastError());
        s.row_energy.resize(n);
        CHECK(cudaMemcpy(s.row_energy.data(), s.occupation.p, n * sizeof(float), cudaMemcpyDeviceToHost));
        auto &keep = s.row_indices;
        keep.clear();
        double lost = 0.;
        auto append = [&](int first, int last) {
            int selected = 0;
            for (int i = first; i < last; ++i)
                selected += s.row_energy[i] > layer.concentration;
            // Keep a few extra rows to align both dimensions of the GEMMs.
            const int target = std::min(last - first, std::max(32, (selected + 31) & ~31));
            int padding = target - selected;
            for (int i = first; i < last; ++i) {
                if (s.row_energy[i] > layer.concentration)
                    keep.push_back(i);
                else if (padding > 0) {
                    keep.push_back(i);
                    --padding;
                } else
                    lost += s.row_energy[i];
            }
        };
        append(0, q);
        const int electric = int(keep.size());
        append(q, n);
        if (keep.size() * 100 >= size_t(n) * 96)
            return;
        s.selected.reserve(n);
        s.active_rows.reserve(n);
        s.row_inverse.reserve(n);
        CHECK(cudaMemset(s.row_inverse.p, 0xff, n * sizeof(int)));
        upload_array(s.active_rows, keep);
        chart_pack_modes<<<chart_blocks(keep.size()), 256>>>(modes, s.selected.p, s.active_rows.p, s.row_inverse.p,
                                                             int(keep.size()));
        CHECK(cudaGetLastError());
        if (std::getenv("IITM_CHART_LOG"))
            std::fprintf(stderr, "concentration n=%d q=%d kept=%zu electric=%d discarded=%.9g\n", n, q, keep.size(),
                         electric, lost);
        n = int(keep.size());
        q = electric;
        modes = s.selected.p;
        rows = s.active_rows.p;
        inverse = s.row_inverse.p;
    }
};
