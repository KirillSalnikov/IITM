// Axis-aligned C6 sections. Each knot gives (height, circumradius).
// Adjacent hexagons are joined by six planar faces, without a twist.
struct HexProfile {
    std::vector<std::pair<double,double>> knots;
    bool asymmetric = false;
    double core = 0., outer = 0.;
    std::vector<double> radial;
    static constexpr double c = .86602540378443864676;
    void init(const std::string &shape, double ka, double aspect) {
        if (shape == "bullet") {
            asymmetric = true;
            const double body = aspect * std::sqrt(3.);
            const double tip = c * std::tan(62.*M_PI/180.);
            const double h = body + tip;
            // Minimax centre of the base rim and the apex. A shorter bullet
            // also has to enclose the shoulder rim.
            const double centre = std::max(.5 * body, .5 * (h - 1./h));
            knots = {{-centre,1.},{body-centre,1.},{h-centre,0.}};
        } else if (shape == "droxtal") {
            const double a = 32.35*M_PI/180., b = 71.81*M_PI/180.;
            knots = {{-std::cos(a),std::sin(a)}, {-std::cos(b),std::sin(b)},
                     {std::cos(b),std::sin(b)}, {std::cos(a),std::sin(a)}};
        } else throw std::invalid_argument("unknown hexagonal profile");
        double volume = 0.;
        for (size_t i = 1; i < knots.size(); ++i) {
            auto [z,x] = knots[i-1]; auto [end,y] = knots[i];
            volume += c * (end-z)*(x*x+x*y+y*y);
        }
        const double scale = ka * std::cbrt(4.*M_PI/(3.*volume));
        for (auto &[z,x] : knots) { z *= scale; x *= scale; }
        core = std::min(-knots.front().first, knots.back().first);
        for (auto [z,x] : knots) {
            outer = std::max(outer,std::hypot(z,x));
            radial.push_back(std::abs(z));
            radial.push_back(std::hypot(z,x));
            radial.push_back(std::hypot(z,c*x));
        }
        segments([&](double lo,double hi,double m,double b,double factor) {
            const double z = std::clamp(-m*b/(1+m*m),lo,hi);
            const double r = std::hypot(z,m*z+b);
            if (factor == c) core = std::min(core,r);
            radial.push_back(r);
        });
    }
    template<class F> void segments(F f) const {
        for (size_t i=1; i<knots.size(); ++i) {
            auto [lo,a]=knots[i-1]; auto [hi,b]=knots[i];
            for (double factor : {1.,c}) {
                double m=factor*(b-a)/(hi-lo);
                f(lo,hi,m,factor*a-m*lo,factor);
            }
        }
    }
    double side(double z) const {
        if (z < knots.front().first) return 0.;
        for (size_t i=1; i<knots.size(); ++i) {
            auto [lo,a]=knots[i-1]; auto [hi,b]=knots[i];
            if (z <= hi) return a+(b-a)*((z-lo)/(hi-lo));
        }
        return 0.;
    }
    std::vector<double> polar_cuts(double r) const {
        const double upper = asymmetric ? 1. : 0.;
        std::vector<double> cuts{-1.,0.,upper};
        auto add = [&](double z) { if (z > -r && z < upper*r) cuts.push_back(z/r); };
        for (auto [z,x] : knots) add(z);
        // rho(z)^2 + z^2 = r^2 at both vertices and facet tangencies.
        segments([&](double lo,double hi,double m,double b,double) {
            double d=(1+m*m)*r*r-b*b;
            if (d<0.) return;
            for (double root : {-std::sqrt(d),std::sqrt(d)}) {
                double z=(root-m*b)/(1+m*m);
                if (lo<z && z<hi) add(z);
            }
        });
        return cuts;
    }
};
