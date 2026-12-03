// Full empirical SGNS, its squared-example-gradient penalty, and matched SGD.
// Each row is a center followed by six distinct active targets (positive first).
// Zero multiplicities mark skipped or combined negative proposals.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace {
constexpr int rank = 16;
constexpr int targets = 6;
using Vector = std::array<double, rank>;

inline double dot(const double* x, const double* y) {
    double a = 0, b = 0, c = 0, d = 0;
    for (int k = 0; k < rank; k += 4) {
        a += x[k] * y[k];
        b += x[k+1] * y[k+1];
        c += x[k+2] * y[k+2];
        d += x[k+3] * y[k+3];
    }
    return (a+b) + (c+d);
}

template<bool penalized, bool online, bool measure>
double pass(int n, int count, const int32_t* pairs, const uint8_t* multiplicities,
            const int32_t* order, double* factors, double* gradient,
            double eta, double rate) {
    double* context = factors + n * rank;
    double loss = 0;
    if constexpr (!online) std::fill(gradient, gradient+2*n*rank, 0.0);
    for (int i = 0; i < count; ++i) {
        const int e = online ? order[i] : i;
        const auto* row = pairs + (targets+1)*e;
        const auto* mult = multiplicities + targets*e;
        double* w = factors + rank*row[0];
        Vector g{};
        double errors[targets], curvatures[targets], delta[targets];
        double errors2 = 0;
        for (int j = 0; j < targets; ++j) {
            if (!mult[j]) continue;
            const double* v = context + rank*row[j+1];
            const double s = dot(w, v);
            const double p = 1.0/(1.0 + std::exp(-s));
            const double error = mult[j]*p - (j==0);
            errors[j] = error;
            for (int k = 0; k < rank; ++k) g[k] += error*v[k];
            if constexpr (penalized) {
                curvatures[j] = mult[j]*p*(1-p);
                errors2 += error*error;
            }
            if constexpr (measure)
                loss += mult[j]*(std::log1p(std::exp(-std::abs(s))) + std::max(0.0, s)) - (j==0 ? s : 0);
        }
        Vector gw = g;
        if constexpr (penalized) {
            const double w2 = dot(w, w);
            if constexpr (measure) loss += eta*0.25*(dot(g.data(),g.data()) + w2*errors2);
            for (int k = 0; k < rank; ++k) gw[k] += eta*0.5*errors2*w[k];
            for (int j = 0; j < targets; ++j) {
                if (!mult[j]) continue;
                const double* v = context + rank*row[j+1];
                // Hessian of this example applied to its own gradient.
                delta[j] = eta*0.5*curvatures[j]*(dot(v,g.data()) + errors[j]*w2);
                for (int k = 0; k < rank; ++k) gw[k] += delta[j]*v[k];
            }
        }
        for (int j = 0; j < targets; ++j) {
            if (!mult[j]) continue;
            double* gv = (online ? context : gradient+n*rank) + rank*row[j+1];
            const double error = errors[j];
            for (int k = 0; k < rank; ++k) {
                if constexpr (online) gv[k] -= rate*error*w[k];
                else if constexpr (penalized) gv[k] += (error+delta[j])*w[k] + eta*0.5*error*g[k];
                else gv[k] += error*w[k];
            }
        }
        double* out = online ? w : gradient + rank*row[0];
        for (int k = 0; k < rank; ++k) out[k] += online ? -rate*gw[k] : gw[k];
    }
    return loss;
}
}

extern "C" double full_gradient(int n, int count, const int32_t* pairs, const uint8_t* multiplicities,
                                 double* factors, double* gradient, double eta, int measure) {
    if (eta && measure) return pass<true,false,true>(n,count,pairs,multiplicities,nullptr,factors,gradient,eta,0);
    if (eta) return pass<true,false,false>(n,count,pairs,multiplicities,nullptr,factors,gradient,eta,0);
    if (measure) return pass<false,false,true>(n,count,pairs,multiplicities,nullptr,factors,gradient,0,0);
    return pass<false,false,false>(n,count,pairs,multiplicities,nullptr,factors,gradient,0,0);
}

extern "C" void stochastic_epoch(int n, int count, const int32_t* pairs, const uint8_t* multiplicities,
                                  const int32_t* order, double* factors, double rate) {
    pass<false,true,false>(n,count,pairs,multiplicities,order,factors,nullptr,0,rate);
}
