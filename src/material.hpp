#pragma once
#include "dense.hpp"
#include <cmath>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>

// Passive index for outgoing h^(1) waves and the exp(-i omega t) convention.
inline Z material_index(const std::string &text) {
    size_t pos = 0;
    double real = std::stod(text, &pos), imag = 0.;
    if (pos < text.size()) {
        if (text[pos] != '+' || (text.back() != 'i' && text.back() != 'j'))
            throw std::invalid_argument("expected a passive refractive index (e.g. 1.31+10i)");
        auto tail = text.substr(pos, text.size() - pos - 1);
        size_t used = 0;
        imag = std::stod(tail, &used);
        if (used != tail.size()) throw std::invalid_argument("invalid imaginary index");
    }
    if (!std::isfinite(real) || !std::isfinite(imag) || real <= 0. || imag < 0.)
        throw std::invalid_argument("passive material requires Re(index)>0 and Im(index)>=0");
    return {real, imag};
}
inline std::string index_token(Z n) {
    std::ostringstream out;
    out << std::setprecision(17) << n.real();
    if (n.imag()) out << '+' << n.imag() << 'i';
    return out.str();
}
