#include "dense_layer.hpp"
#ifdef WITH_CUDA
#include "mesh_cuda.hpp"
#endif
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>

namespace fs = std::filesystem;
using V = std::array<double, 3>;
using Face = std::array<V, 3>;
using Line = std::array<Z, 2>;

static double dot(const V &a, const V &b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
static V minus_v(const V &a, const V &b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
static V cross(const V &a, const V &b) {
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}

// Fit nodes to changes in the intersection topology when the grid can resolve the panels.
static Grid panels(int count, double lo, double hi, std::vector<double> cuts) {
    std::sort(cuts.begin(), cuts.end());
    std::vector<double> ends{lo};
    const double eps = (hi - lo) * 1e-10;
    for (double v : cuts)
        if (v > ends.back() + eps && v < hi - eps)
            ends.push_back(v);
    ends.push_back(hi);
    int parts = int(ends.size()) - 1;
    if (2 * parts > count)
        return gauss(count, lo, hi);
    Grid out;
    int assigned = 0;
    for (int i = 1; i <= parts; i++) {
        const int cumulative = std::lround((count - 2 * parts) * (ends[i] - lo) / (hi - lo));
        auto g = gauss(2 + cumulative - assigned, ends[i - 1], ends[i]);
        out.x.insert(out.x.end(), g.x.begin(), g.x.end());
        out.w.insert(out.w.end(), g.w.begin(), g.w.end());
        assigned = cumulative;
    }
    return out;
}

struct Surface {
    std::vector<Face> faces;
    std::vector<double> z_levels, radial_cuts;
    std::vector<std::pair<double, double>> planes;
    void add(Face face) {
        faces.push_back(face);
        V norm = cross(minus_v(face[1], face[0]), minus_v(face[2], face[0]));
        const double length = std::sqrt(dot(norm, norm));
        for (auto &x : norm)
            x /= length;
        const double distance = dot(norm, face[0]);
        planes.emplace_back(distance, norm[2]);
        radial_cuts.push_back(std::abs(distance));
        for (int i = 0; i < 3; i++) {
            const V &a = face[i];
            V edge = minus_v(face[(i + 1) % 3], a);
            z_levels.push_back(a[2]);
            radial_cuts.push_back(std::sqrt(dot(a, a)));
            double u = -dot(a, edge) / dot(edge, edge);
            if (u > 0 && u < 1) {
                V q = a;
                for (int j = 0; j < 3; j++)
                    q[j] += u * edge[j];
                radial_cuts.push_back(std::sqrt(dot(q, q)));
            }
        }
    }
    Grid polar(double r, int nt) const {
        // Pair opposite nodes; parity-reduced and full calculations use identical quadrature.
        std::vector<double> cuts;
        for (auto z : z_levels)
            cuts.push_back(std::abs(z / r));
        for (auto [d, nz] : planes) {
            if (std::abs(d) >= r)
                continue;
            const double b = std::sqrt(std::max(0., (1 - nz * nz) * (1 - (d / r) * (d / r))));
            cuts.push_back(std::abs(d / r * nz + b));
            cuts.push_back(std::abs(d / r * nz - b));
        }
        auto g = panels(nt / 2, 0., 1., cuts);
        for (int i = nt / 2 - 1; i >= 0; i--) {
            g.x.push_back(-g.x[i]);
            g.w.push_back(g.w[i]);
        }
        return g;
    }
    std::vector<Line> section(double z) const {
        std::vector<Line> lines;
        for (const auto &face : faces) {
            Line s;
            int hits = 0;
            for (int j = 0; j < 3; j++) {
                const auto &a = face[j], &b = face[(j + 1) % 3];
                if ((a[2] > z) == (b[2] > z))
                    continue;
                const double t = (z - a[2]) / (b[2] - a[2]);
                s[hits++] = {a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])};
            }
            if (hits == 2 && s[0] != s[1])
                lines.push_back(s);
        }
        return lines;
    }
};

static bool inside(const std::vector<Line> &lines, Z p) {
    bool odd = false;
    for (auto [a, b] : lines) {
        if ((a.imag() > p.imag()) == (b.imag() > p.imag()))
            continue;
        const double x = a.real() + (p.imag() - a.imag()) * (b.real() - a.real()) / (b.imag() - a.imag());
        if (x > p.real())
            odd = !odd;
    }
    return odd;
}

// Exact integral of exp(i*q*phi) over occupied arcs of this horizontal circle.
static void moments(const std::vector<Line> &lines, double rho, int L, Z *out) {
    std::vector<double> cuts{0., 2 * M_PI};
    for (auto [a, b] : lines) {
        Z edge = b - a;
        double aa = std::norm(edge), ab = std::real(std::conj(edge) * a);
        double disc = ab * ab - aa * (std::norm(a) - rho * rho);
        if (disc <= 0)
            continue;
        for (double sign : {-1., 1.}) {
            double u = (-ab + sign * std::sqrt(disc)) / aa;
            if (u < 0 || u > 1)
                continue;
            double phi = std::arg(a + u * edge);
            cuts.push_back(phi < 0 ? phi + 2 * M_PI : phi);
        }
    }
    std::sort(cuts.begin(), cuts.end());
    for (size_t j = 1; j < cuts.size(); j++) {
        double left = cuts[j - 1], right = cuts[j], width = right - left;
        if (width < 1e-13 || !inside(lines, std::polar(rho, (left + right) * .5)))
            continue;
        out[0] += width;
        if (width == 2 * M_PI)
            continue;
        Z a = 1., b = 1., pa = std::polar(1., left), pb = std::polar(1., right);
        for (int q = 1; q <= 2 * L; q++) {
            a *= pa;
            b *= pb;
            out[q] += (b - a) / Z(0, q);
        }
    }
}

int run_block(int argc, char **argv) try {
    if (argc != 14)
        throw std::invalid_argument(
            "surface ka index L nr nt cyclic sector parity cpu|cuda block checkpoint_every digest");
    std::ifstream mesh(argv[1]);
    double r0, rmax;
    int core, nface;
    if (!(mesh >> r0 >> rmax >> core >> nface) || nface < 4)
        throw std::runtime_error("invalid mesh");
    double ka = std::stod(argv[2]);
    const Z index=material_index(argv[3]), epsilon=index*index;
    int L = std::stoi(argv[4]), nr = std::stoi(argv[5]), nt = std::stoi(argv[6]);
    int cyclic = std::stoi(argv[7]), sector = std::stoi(argv[8]), parity = std::stoi(argv[9]);
    const int vertical = std::getenv("IITM_MESH_VERTICAL_PARITY") ? std::atoi(std::getenv("IITM_MESH_VERTICAL_PARITY")) : -1;
    const bool scaled = std::getenv("IITM_MESH_WAVE_SCALE") && std::atoi(std::getenv("IITM_MESH_WAVE_SCALE"));
    if (vertical < -1 || vertical > 1 || (vertical >= 0 && cyclic != 2))
        throw std::invalid_argument("invalid self-mirror sector");
    if (scaled && core) throw std::invalid_argument("scaled mesh core is not implemented");
    const bool gpu = std::string(argv[10]) == "cuda";
    fs::path file = argv[11];
    int interval = std::stoi(argv[12]);
    if (!(ka > 0 && rmax > r0 && r0 >= 0 && L >= 1 && nr >= 1 && nt >= 2 && nt % 2 == 0 &&
          cyclic >= 1 && sector >= 0 && sector < cyclic && parity >= -1 && parity < 4 && interval > 0))
        throw std::invalid_argument("invalid mesh grid or sector");
    Surface surface;
    for (int i = 0; i < nface; i++) {
        Face f;
        for (auto &p : f)
            for (double &x : p) {
                if (!(mesh >> x))
                    throw std::runtime_error("truncated geometry");
                x *= ka;
            }
        surface.add(f);
    }
    r0 *= ka;
    rmax *= ka;
    std::vector<Mode> ms, unique;
    std::vector<int> angular_row;
    std::vector<double> norm;
    int offset = 0;
    for (int l = 1; l <= L; l++)
        for (int m = -l; m <= l; m++) {
            if ((m % cyclic + cyclic) % cyclic != sector)
                continue;
            if (vertical >= 0 && m < 0) continue;
            unique.push_back({l, m, 0, 0});
            for (int p = 0; p < 2; p++) {
                if (parity >= 0 && (l + (parity < 2 ? m : 0) + p) % 2 != parity % 2)
                    continue;
                if (vertical >= 0 && m==0 && p%2!=vertical) continue;
                ms.push_back({l, m, p, offset});
                offset += 1 + p;
                angular_row.push_back(int(unique.size()) - 1);
                norm.push_back(std::sqrt((2. * l + 1) / (2. * l * (l + 1))));
            }
        }
    int n = int(ms.size());
    Matrix T(n);
    int done = 0;
    std::ostringstream key;
    key << std::setprecision(17) << "IITMOBJ" << (vertical>=0 ? "V" : "") << (scaled ? "2 " : "1 ") << argv[13] << ' ' << ka << ' ' << index_token(index) << ' ' << L << ' '
        << nr << ' ' << nt << ' ' << cyclic << ' ' << sector << ' ' << parity << ' ' << n;
    if (vertical>=0) key << ' ' << vertical;
    if (fs::exists(file)) {
        std::ifstream in(file, std::ios::binary);
        std::string h, row;
        std::getline(in, h);
        std::getline(in, row);
        done = std::stoi(row);
        if (h != key.str() || done < 0 || done > nr || !in.read((char *)T.a.data(), T.a.size() * sizeof(Z)) ||
            in.peek() != EOF)
            throw std::runtime_error("incompatible mesh checkpoint");
    } else if (core) {
        std::vector<std::array<Z, 2>> core_modes(L + 1);
        for (int l = 1; l <= L; ++l)
            for (int pol = 0; pol < 2; ++pol)
                core_modes[l][pol] = mie(l, pol, r0, index);
        for (int i = 0; i < n; ++i)
            T(i, i) = core_modes[ms[i].l][ms[i].pol];
    }
    auto radii = panels(nr, r0, rmax, surface.radial_cuts);
    auto scales = [](const std::vector<Wave> &waves) {
        std::vector<double> d(waves.size(),1.);
        for (size_t i=0;i<waves.size();++i)
            for (int j=0;j<2;++j) d[i]=std::max(d[i],std::abs(waves[i].h[j]));
        return d;
    };
    std::vector<double> previous_scale(n,1.);
    if (scaled && done>0 && done<nr) previous_scale=scales(modal_waves(ms,radii.x[done-1]));
    int stop=nr;
    if(const char* limit=std::getenv("IITM_MESH_STOP_AFTER"))stop=std::min(nr,std::stoi(limit));
    for (int layer = done; layer < stop; layer++) {
        double r = radii.x[layer];
        auto theta = surface.polar(r, nt);
        bool half = parity >= 0;
        auto tab = angular(unique, theta, half);
        int ntuse = tab.half;
        std::vector<Z> f(size_t(ntuse) * (2 * L + 1));
#pragma omp parallel for schedule(static)
        for (int j = 0; j < ntuse; j++) {
            double mu = theta.x[j];
            moments(surface.section(r * mu), r * std::sqrt(1 - mu * mu), L, &f[size_t(j) * (2 * L + 1)]);
        }
        const Z factor = radii.w[layer] * r * r * (epsilon - 1.) * (half ? 2. : 1.) / (2 * M_PI);
        auto waves = modal_waves(ms, r);
        const bool batched_gpu=gpu && std::getenv("IITM_MESH_GPU_ASSEMBLY") && std::getenv("IITM_MESH_BATCH_LAYERS");
        std::vector<double> ratios(n,1.);
        for (int i=0;i<n;++i) for (int j=0;j<2;++j)
            if (!std::isfinite(waves[i].j[j]) || !std::isfinite(waves[i].h[j].real()) || !std::isfinite(waves[i].h[j].imag()))
                throw std::runtime_error("nonfinite radial wave at layer "+std::to_string(layer)+" l="+std::to_string(ms[i].l)+" r="+std::to_string(r));
        if (scaled) {
            auto d=scales(waves);
            for(int i=0;i<n;++i)ratios[i]=d[i]/previous_scale[i];
            if(!batched_gpu)for (int j=0;j<n;++j) for (int i=0;i<n;++i)
                T(i,j) = (T(i,j)*ratios[i])*ratios[j];
            for (int i=0;i<n;++i) for (int j=0;j<2;++j) {
                waves[i].j[j] *= d[i];
                waves[i].h[j] /= d[i];
            }
            previous_scale.swap(d);
        }
        bool on_device=false;
#ifdef WITH_CUDA
        if(gpu && std::getenv("IITM_MESH_GPU_ASSEMBLY")) {
            std::vector<MeshCudaMode> packed(n);
            for(int i=0;i<n;++i){
                auto &out=packed[i];const auto &in=ms[i];const auto &w=waves[i];
                out.l=in.l;out.m=in.m;out.pol=in.pol;out.offset=in.offset;out.row=angular_row[i];out.norm=norm[i];
                for(int h=0;h<2;++h){out.j[h]=w.j[h];out.h[h]={w.h[h].real(),w.h[h].imag()};
                    for(int c=0;c<2;++c)out.g[h][c]={w.g[h][c].real(),w.g[h][c].imag()};}
            }
            cuda_mesh_layer(T,packed,offset,tab,f,theta.w,L,vertical,factor,factor/epsilon,ratios,
                            layer==done,(layer+1)%interval==0 || layer+1==nr || layer+1==stop);
            on_device=true;
        }
#endif
        if(!on_device)dense_layer(T, ms, waves, gpu, [&](auto put) {
#pragma omp parallel for schedule(static)
            for (int j = 0; j < n; j++)
                for (int i = 0; i < n; i++) {
                    auto a = ms[i], b = ms[j];
                    int ai = angular_row[i] * ntuse, bi = angular_row[j] * ntuse;
                    Z tang{}, rad{};
                    for (int sa=0;sa<(vertical>=0 && a.m ? 2 : 1);++sa)
                    for (int sb=0;sb<(vertical>=0 && b.m ? 2 : 1);++sb) {
                    int q=(sb ? -b.m : b.m)-(sa ? -a.m : a.m);
                    const double da=sa && a.m%2 ? -1. : 1., db=sb && b.m%2 ? -1. : 1.;
                    const double ca=vertical>=0 && a.m ? (sa && (vertical+a.pol+a.m)%2 ? -1. : 1.)/std::sqrt(2.) : 1.;
                    const double cb=vertical>=0 && b.m ? (sb && (vertical+b.pol+b.m)%2 ? -1. : 1.)/std::sqrt(2.) : 1.;
                    Z local_t{},local_r{};
                    for (int t = 0; t < ntuse; t++) {
                        Z w = f[size_t(t) * (2 * L + 1) + std::abs(q)];
                        w = theta.w[t] * (q < 0 ? std::conj(w) : w);
                        double p = tab.pi[ai + t]*da*(sa ? -1. : 1.), s = tab.tau[ai + t]*da, pp = tab.pi[bi + t]*db*(sb ? -1. : 1.),
                               ss = tab.tau[bi + t]*db;
                        local_t += w * (a.pol == b.pol ? p * pp + s * ss : p * ss + s * pp);
                        if (a.pol && b.pol)
                            local_r += w * tab.d[ai + t]*da * tab.d[bi + t]*db;
                    }
                    const double mult=ca*cb*(std::abs(q)%2 ? -1. : 1.);
                    tang+=mult*local_t;rad+=mult*local_r;
                    }
                    Z scale = factor * norm[i] * norm[j];
                    put(i, j, scale * tang * (a.pol == b.pol ? Z(1) : Z(0, a.pol ? 1 : -1)),
                        scale * rad * std::sqrt(double(a.l * (a.l + 1)) * double(b.l * (b.l + 1))) /
                            epsilon);
                }
        });
        if (scaled) for (Z z:T.a)
            if (!std::isfinite(z.real()) || !std::isfinite(z.imag())) {
                std::ostringstream error;error<<"nonfinite scaled layer "<<layer<<" r="<<std::setprecision(17)<<r;
                throw std::runtime_error(error.str());
            }
        if ((layer + 1) % interval == 0 || layer + 1 == nr) {
            for (Z z : T.a)
                if (!std::isfinite(z.real()) || !std::isfinite(z.imag()))
                    throw std::runtime_error("nonfinite mesh layer");
            fs::path temp = file.string() + ".tmp";
            std::ofstream out(temp, std::ios::binary);
            out << key.str() << '\n' << layer + 1 << '\n';
            if (scaled && layer+1==nr) {
                Matrix physical=T;
                for (int j=0;j<n;++j) for (int i=0;i<n;++i)
                    physical(i,j)=physical(i,j)/previous_scale[i]/previous_scale[j];
                out.write((char *)physical.a.data(),physical.a.size()*sizeof(Z));
            } else out.write((char *)T.a.data(), T.a.size() * sizeof(Z));
            out.close();
            if (!out)
                throw std::runtime_error("checkpoint write failed");
            fs::rename(temp, file);
        }
    }
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}

int main(int argc,char** argv) {
    if(argc!=2 || std::string(argv[1])!="--server")return run_block(argc,argv);
    std::string line;
    while(std::getline(std::cin,line)) {
        std::istringstream input(line);std::vector<std::string> fields;std::string value;
        while(std::getline(input,value,'\t'))fields.push_back(value);
        if(fields.size()!=16){std::cerr<<"invalid mesh worker request"<<std::endl;return 1;}
        setenv("IITM_MESH_VERTICAL_PARITY",fields[0].c_str(),1);
        setenv("IITM_MESH_WAVE_SCALE",fields[1].c_str(),1);
        std::vector<char*> args;
        for(size_t i=2;i<fields.size();++i)args.push_back(fields[i].data());
        const int result=run_block(int(args.size()),args.data());
        std::cout<<"IITM_DONE\t"<<result<<std::endl;
    }
    return 0;
}
