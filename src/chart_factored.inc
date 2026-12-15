// Polar factorization for projected bullet charts, adapted from the MIT-licensed
// IITM cd6f67b (Kirill Salnikov, 2026). Only the electric block is assembled.
// The full tangential product is evaluated via the quadrature nodes and one
// complete-circle block per azimuth. Tiled host and resident charts share the
// Gram workspace. This path does not change quadrature or drop any modes.
// The tangential material matrix over the partial-arc nodes t in [begin, end) is
//   Vt(i,j) = material p(m_i,m_j) norm_i norm_j sum_t [ f_|m_i-m_j|/6(t) (u_i u_j + v_i v_j)(t)
//             + phase_j f_(m_i+m_j)/6(t) (u_i u~_j + v_i v~_j)(t) ],
// with the mirror tables u~ = s_u u and v~ = s_v v of the mode -m_j. The tables give
// pi_{l,-m} = -(-1)^m pi_{l,m}, tau_{l,-m} = (-1)^m tau_{l,m}; with the column phase eigen (magnetic)
// or -eigen (electric) both wave types get phase s_u = -eigen (-1)^m, phase s_v = eigen (-1)^m.
// So Vt G = sum over c in (u, v) of U_c . (W_c * (U_c^T G)): a GEMM from every m group to the nodes,
// node by node an M x M mix of the groups with W_c(t)[m,m'] = material p(m,m') (f_|m-m'|/6(t)
// + s_c(m') f_(m+m')/6(t)), and a GEMM back. The complete circles couple equal m only: one dense
// block per group. About 8 nt_p n^2 flops instead of 2 n^3.

// Kernel: the table U(g, t') = norm u(t') for t' < nodes and norm v(t' - nodes) after, rows in grouped
// order: both components side by side, so one GEMM serves both.
__global__ void chart_factor_tables(const ChartMode *modes, const int *perm, int n, int nodes, int begin, int nt,
                                    const double *pi, const double *tau, float *table) {
    const size_t id = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (id >= size_t(n) * nodes)
        return;
    const int g = int(id % n), t = int(id / n);
    const ChartMode mode = modes[perm[g]];
    const size_t p = size_t(mode.index) * nt + begin + t;
    const double a = pi[p], b = tau[p];
    table[id] = float(mode.norm * (mode.pol ? b : a));
    table[id + size_t(n) * nodes] = float(mode.norm * (mode.pol ? a : b));
}
// Kernel: the node-wise mixing matrices, stored transposed for Z_t = Y_t W_t^T: entry (b, a) of node t
// holds W(t)[m_a, m_b]; the v component's matrices follow the u component's (w1 = w0 + groups^2 nodes).
__global__ void chart_factor_mix(const int *group_m, int groups, int nodes, int begin, int nt, const float *weight,
                                 int eigen, double material, float *w0) {
    const size_t id = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (id >= size_t(groups) * groups * nodes)
        return;
    const int a = int(id % groups), b = int((id / groups) % groups), t = int(id / (size_t(groups) * groups));
    const int ma = group_m[a], mb = group_m[b];
    const double direct = weight[size_t(abs(ma - mb) / 6) * nt + begin + t];
    const double mirror = eigen && ma && mb ? double(weight[size_t(abs(ma + mb) / 6) * nt + begin + t]) : 0.;
    const double pair = eigen && ((ma == 0) != (mb == 0)) ? 1.4142135623730950488 : 1.;
    const double phase = double(eigen) * ((mb & 1) ? -1. : 1.);
    const size_t out = size_t(b) + size_t(groups) * a + size_t(groups) * groups * t;
    w0[out] = float(material * pair * (direct - phase * mirror));
    w0[out + size_t(groups) * groups * nodes] = float(material * pair * (direct + phase * mirror));
}
// Kernel: the complete-circle part of equal-m pairs into one dense block per m group (chart_same_m's sum).
__global__ void chart_same_m_blocks(const ChartMode *modes, const int *pairs, const int3 *address, size_t count, const double *pi,
                                    const double *tau, const float *weight, int nt, int begin, int end,
                                    double material, float *blocks) {
    const size_t id = (size_t(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
    if (id >= count)
        return;
    const int lane = threadIdx.x % 32;
    const int i = pairs[2 * id], j = pairs[2 * id + 1];
    const ChartMode row = modes[i], col = modes[j];
    const double *iu = (row.pol ? tau : pi) + size_t(row.index) * nt;
    const double *iv = (row.pol ? pi : tau) + size_t(row.index) * nt;
    const double *ju = (col.pol ? tau : pi) + size_t(col.index) * nt;
    const double *jv = (col.pol ? pi : tau) + size_t(col.index) * nt;
    double tang = 0.;
    for (int t = lane; t < nt; t += 32) {
        if (t >= begin && t < end)
            continue;
        const float w = weight[t];
        tang += double(w * (float(iu[t]) * float(ju[t]) + float(iv[t]) * float(jv[t])));
    }
    for (int delta = 16; delta; delta /= 2)
        tang += __shfl_down_sync(0xffffffffu, tang, delta);
    if (lane)
        return;
    const float value = float(double(material) * row.norm * col.norm * tang);
    const int3 a = address[i], b = address[j];
    blocks[a.z + a.x + b.x*a.y] = value;
    blocks[a.z + b.x + a.x*a.y] = value;
}
// Kernel: one column chunk of the field (jt A + yt B) in grouped row order, and its radial part (jr A + yr B)
// of the electric modes in device order. Threads follow the device rows, so the reads are coalesced.
__global__ void chart_factor_gather(const ChartMode *modes, const int *rank, const float *regular,
                                    const float *irregular, int n, int q, int first, int cols, float *grouped,
                                    float *radial) {
    const size_t id = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (id >= size_t(n) * cols)
        return;
    const int d = int(id % n), j = int(id / n);
    const ChartMode &v = modes[d];
    const size_t source = size_t(d) + size_t(n) * (first + j);
    const float a = regular[source], b = irregular[source];
    grouped[rank[d] + size_t(n) * j] = v.jt * a + v.yt * b;
    if (d < q)
        radial[d + size_t(q) * j] = v.jr * a + v.yr * b;
}
// Kernel: grouped rows back to device rows, written or added.
__global__ void chart_factor_scatter(const int *perm, const float *grouped, int n, int cols, bool add, float *x) {
    const size_t id = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (id >= size_t(n) * cols)
        return;
    const size_t out = size_t(perm[id % n]) + size_t(n) * (id / n);
    x[out] = add ? x[out] + grouped[id] : grouped[id];
}
// Kernel: c_a radial_x(a,j) into the electric rows of the grouped input (chart_radial_scale).
__global__ void chart_factor_radial_in(const ChartMode *modes, const int *rank, const float *radial_x, int n, int q,
                                       int cols, float *grouped) {
    const size_t id = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (id >= size_t(q) * cols)
        return;
    const int a = int(id % q), j = int(id / q);
    grouped[rank[a] + size_t(n) * j] = modes[a].c * radial_x[id];
}
static void group_polar_rows(ChartPart &p, const std::vector<ChartMode> &modes) {
    auto &g = p.groups;
    if (!g.m.empty()) return;
    std::map<int, std::vector<int>> by_m;
    for (int i=0; i<p.n; ++i) {
        if ((i < p.q) != (modes[i].pol == 1))
            throw std::logic_error("unexpected polarization order");
        by_m[modes[i].m].push_back(i);
    }
    std::vector<int> perm, rank(p.n);
    std::vector<int3> address(p.n);
    g.offset.assign(1,0);
    g.block.assign(1,0);
    g.electric.clear();
    for (const auto &entry: by_m) {
        int length = int(entry.second.size()), electric = 0, pos = 0;
        for (int i: entry.second) {
            address[i] = make_int3(pos++, length, g.block.back());
            rank[i] = int(perm.size());
            perm.push_back(i);
            electric += i < p.q;
        }
        g.m.push_back(entry.first);
        g.electric.push_back(electric);
        g.offset.push_back(int(perm.size()));
        g.block.push_back(g.block.back() + length*length);
    }
    upload_array(g.perm,perm);
    upload_array(g.rank,rank);
    upload_array(g.group_m,g.m);
    upload_array(g.address,address);
}

struct PolarProduct {
    int width = 0;
    bool circles = false;
    size_t tables = 0, mixes = 0, blocks = 0, depth = 0;
    float *table, *mix, *circle, *y, *z, *grouped_x;

    bool prepare(ChartPart &p, const std::vector<ChartMode> &modes, const ChartLayer &layer, int tile) {
        const char *enable = std::getenv("IITM_BULLET_FACTORED");
        if (!enable || std::string(enable)!="1" || !std::getenv("IITM_CHART_PROJECT") ||
            !std::getenv("IITM_CHART_TILE") || !p.q || p.n<256) return false;
        group_polar_rows(p,modes);
        const size_t n=p.n, q=p.q, groups=p.groups.m.size();
        const size_t nodes=layer.end-layer.begin;
        circles = p.pair_count && (layer.begin || layer.end<layer.nodes);
        blocks = circles ? p.groups.block.back() : 0;
        // The small group GEMMs need a margin compared with a single dense product.
        const double cost = 2.*nodes*(3*n+q+2*groups*groups)+2.*blocks;
        if (cost > .55*n*(n+q)) return false;
        depth = 2*groups*nodes;
        tables = 2*n*nodes;
        mixes = groups*depth;
        // After the radial solve only q*q entries of the Gram workspace remain live.
        const size_t used = q*q+tables+mixes+blocks;
        const size_t per = 3*n+2*q+2*depth+(p.spill()?2*n:0);
        const size_t available = std::max(n*n,4*q*q);
        if (used >= available) return false;
        width = int(std::min<size_t>(tile, (available-used)/per));
        width -= width%64;
        return width >= 128;
    }

    void apply(ChartPart &p, const float *grouped, int cols, int nodes,
               bool electric_only, bool same_m) {
        auto &d = device();
        const auto &g = p.groups;
        const int n = p.n, groups = int(g.m.size());
        const float one = 1.f, zero = 0.f;
        CHECK(cudaMemset(grouped_x, 0, size_t(n) * cols * sizeof(float)));
        if (nodes) {
            const int both = 2 * nodes; // the u nodes, then the v nodes
            if (electric_only)
                CHECK(cudaMemset(y, 0, size_t(cols) * groups * both * sizeof(float)));
            // Y(col, group, t') = sum over the group's rows of G(row, col) U(row, t').
            for (int k = 0; k < groups; ++k) {
                const int rows = electric_only ? g.electric[k] : g.offset[k + 1] - g.offset[k];
                if (rows)
                    CHECK(cublasSgemm(d.blas, CUBLAS_OP_T, CUBLAS_OP_N, cols, both, rows, &one, grouped + g.offset[k], n,
                                      table + g.offset[k], n, &zero, y + size_t(cols) * k, cols * groups));
            }
            // Node by node (u nodes with W_u, v nodes with W_v): Z_t' (cols x groups) = Y_t' W_t'^T.
            CHECK(cublasSgemmStridedBatched(d.blas, CUBLAS_OP_N, CUBLAS_OP_N, cols, groups, groups, &one, y, cols,
                                            (long long)cols * groups, mix, groups, (long long)groups * groups, &zero,
                                            z, cols, (long long)cols * groups, both));
            // X(group rows, col) = U(group rows, t') Z(col, group, t')^T, summed over both components.
            for (int k = 0; k < groups; ++k) {
                const int rows = g.offset[k + 1] - g.offset[k];
                CHECK(cublasSgemm(d.blas, CUBLAS_OP_N, CUBLAS_OP_T, rows, cols, both, &one, table + g.offset[k], n,
                                  z + size_t(cols) * k, cols * groups, &one, grouped_x + g.offset[k], n));
            }
        }
        if (same_m)
            for (int k = 0; k < groups; ++k) {
                const int rows = g.offset[k + 1] - g.offset[k], inner = electric_only ? g.electric[k] : rows;
                if (inner)
                    CHECK(cublasSgemm(d.blas, CUBLAS_OP_N, CUBLAS_OP_N, rows, cols, inner, &one, circle + g.block[k],
                                      rows, grouped + g.offset[k], n, &one, grouped_x + g.offset[k], n));
            }
    }
    void advance(ChartStorage &s, ChartPart &p, const ChartLayer &layer, float *vr, bool stream, bool rescale_tile) {
        auto &d = device();
        auto &shell = shell_storage();
        auto &g = p.groups;
        const int n=p.n, q=p.q, nt=layer.nodes, nodes=layer.end-layer.begin, groups=int(g.m.size());
        const float one=1.f, zero=0.f;
        table=vr+size_t(q)*q;
        mix=table+tables;
        circle=mix+mixes;
        y=circle+blocks;
        z=y+depth*width;
        grouped_x=z+depth*width;
        const size_t nw=size_t(n)*width, qw=size_t(q)*width;
        float *input=grouped_x+nw, *x=input+nw, *radial=x+nw, *rx=radial+qw;
        float *host_a=rx+qw;
        if (nodes) {
            chart_factor_tables<<<chart_blocks(size_t(n)*nodes),256>>>(s.modes.p,g.perm.p,n,nodes,layer.begin,
                nt,shell.pi.p,shell.tau.p,table);
            chart_factor_mix<<<chart_blocks(size_t(groups)*groups*nodes),256>>>(g.group_m.p,groups,nodes,
                layer.begin,nt,s.weights.p,layer.eigen,layer.material,mix);
            CHECK(cudaGetLastError());
        }
        if (circles) {
            chart_same_m_blocks<<<chart_blocks(32*p.pair_count),256>>>(s.modes.p,p.pairs.p,g.address.p,
                p.pair_count,shell.pi.p,shell.tau.p,s.weights.p,nt,layer.begin,layer.end,layer.material,circle);
            CHECK(cudaGetLastError());
        }
        if (std::getenv("IITM_CHART_LOG"))
            std::fprintf(stderr,"polar product n=%d q=%d nodes=%d columns=%d host=%d pipeline=%d\n",
                         n,q,nodes,width,int(p.spill()),int(stream));
        // Reuse the synchronous A,B buffers as two alternating B tiles.
        // A lives in the orthogonalization workspace between layers.
        int tiles = 0;
        if (stream) s.transfers.begin();
        for (int first=0; first<n; first+=width,++tiles) {
            const int cols=std::min(n-first,width);
            const size_t base=size_t(n)*first, bytes=size_t(n)*cols*sizeof(float);
            const unsigned nb=chart_blocks(size_t(n)*cols), rb=chart_blocks(size_t(q)*cols);
            float *a=p.spill()?host_a:p.regular.p+base;
            float *b=p.spill()?host_a+nw:p.irregular.p+base;
            auto &slot = s.transfers.slots[tiles&1];
            if (stream) {
                a = s.vt.p + base;
                b = host_a + (tiles&1)*nw;
                slot.upload(b,p.host_b.data()+base,size_t(cols)*n);
                if (rescale_tile) {
                    chart_rescale<<<nb,256>>>(s.modes.p,n,cols,a,b);
                    CHECK(cudaGetLastError());
                }
            } else if (p.spill()) {
                CHECK(cudaMemcpy(a,p.host_a.data()+base,bytes,cudaMemcpyHostToDevice));
                CHECK(cudaMemcpy(b,p.host_b.data()+base,bytes,cudaMemcpyHostToDevice));
            }
            chart_factor_gather<<<nb,256>>>(s.modes.p,g.rank.p,a,b,n,q,0,cols,input,radial);
            CHECK(cudaGetLastError());
            apply(p,input,cols,nodes,false,circles);
            chart_factor_scatter<<<nb,256>>>(g.perm.p,grouped_x,n,cols,false,x);
            chart_radial_rhs<<<rb,256>>>(s.modes.p,x,n,q,cols,radial);
            CHECK(cudaGetLastError());
            CHECK(cublasSgemm(d.blas,CUBLAS_OP_N,CUBLAS_OP_N,q,cols,q,&one,vr,q,radial,q,&zero,rx,q));
            chart_factor_radial_in<<<rb,256>>>(s.modes.p,g.rank.p,rx,n,q,cols,input);
            CHECK(cudaGetLastError());
            apply(p,input,cols,nodes,true,circles);
            chart_factor_scatter<<<nb,256>>>(g.perm.p,grouped_x,n,cols,true,x);
            chart_update<<<nb,256>>>(s.modes.p,x,rx,n,q,cols,a,b,shell.invalid.p);
            CHECK(cudaGetLastError());
            if (stream) {
                slot.download(b);
            } else if (p.spill()) {
                CHECK(cudaMemcpy(p.host_a.data()+base,a,bytes,cudaMemcpyDeviceToHost));
                CHECK(cudaMemcpy(p.host_b.data()+base,b,bytes,cudaMemcpyDeviceToHost));
            }
        }
        if (stream) s.transfers.finish(tiles);
    }
};
