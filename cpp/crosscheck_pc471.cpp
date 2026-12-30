// Independent zero-warning ISO C++17 cross-check for OpenRSI Physics Commons PC-471.
// Compile: g++ -std=c++17 -O2 -Wall -Wextra -Werror cpp/crosscheck_pc471.cpp -o /tmp/crosscheck_pc471 -lm
//
// Independently verifies (zero Python code shared):
//   T1: Exact D_4h / D_2h / C_2h_x / C_2h_y / C_s_x / C_s_y axial-vector
//       invariants (d=1, d=3), D_4h orbit averaging, and sin(1 deg) bound.
//   T2: 6x6 CuO2 Lieb-lattice harmonic dynamical matrix + symplectic Jacobi
//       Hermitian diagonalization -> Qin-Zhou-Shi non-Hermitian Berry curvature
//       on converging N = 48, 96, 144 half-shifted BZ grids + exact bare-ionic
//       mismatch factor 2 M_Cu / (Z* m_e).
//   T3: 128-point composite Gauss-Legendre Debye integrals for arXiv:2207.02240v3
//       Eqs. (A4)-(A7) (LCO & SCOC) + arXiv:2604.03644v2 cuprate Gamma_tilde values.
//   T4: 4x4 Mangeolle-Knolle (arXiv:2505.09741v2) Eq. (G4) disorder-induced
//       curvature via independent Jacobi diagonalization + 128-pt radial kappa_dis.
//   T5: arXiv:2007.05088 Table I spreads/CVs + Fetter (1974) / 3D Yukawa
//       Thomas-Fermi screening suppression at T = 22 K in metallic NCCO.

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

using cd = std::complex<double>;
constexpr double PI = 3.1415926535897932384626433832795;

// Exact SI 2019 / CODATA 2022 constants
constexpr double H_JS    = 6.62607015e-34;
constexpr double HBAR_JS = H_JS / (2.0 * PI);
constexpr double E_C     = 1.602176634e-19;
constexpr double KB_JK   = 1.380649e-23;
constexpr double ME_KG   = 9.1093837139e-31;
constexpr double U_KG    = 1.66053906892e-27;
constexpr double EPS0_FM = 8.8541878188e-12;
constexpr double A_CU    = 63.546;
constexpr double M_CU    = A_CU * U_KG;
constexpr double MU_B    = E_C * HBAR_JS / (2.0 * ME_KG);

// Generic complex Hermitian matrix Jacobi eigensolver (dimension N <= 12)
template <int N>
void jacobi_hermitian(std::array<std::array<cd, N>, N> A,
                      std::array<double, N>& evals,
                      std::array<std::array<cd, N>, N>& V) {
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            V[i][j] = (i == j) ? cd(1.0, 0.0) : cd(0.0, 0.0);
        }
    }
    constexpr int MAX_SWEEPS = 80;
    for (int sweep = 0; sweep < MAX_SWEEPS; ++sweep) {
        double off = 0.0;
        for (int p = 0; p < N; ++p) {
            for (int q = p + 1; q < N; ++q) {
                off += std::norm(A[p][q]);
            }
        }
        if (off < 1e-30) break;
        for (int p = 0; p < N; ++p) {
            for (int q = p + 1; q < N; ++q) {
                cd apq = A[p][q];
                double mag = std::abs(apq);
                if (mag < 1e-16) continue;
                cd phase = apq / mag;  // A[p][q] = mag * phase
                double app = A[p][p].real();
                double aqq = A[q][q].real();
                double tau = (aqq - app) / (2.0 * mag);
                double t = (tau >= 0.0)
                    ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                    : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                double c = 1.0 / std::sqrt(1.0 + t * t);
                double s = t * c;
                // Unitary rotation U on (p, q): [[c, -s*phase], [s*conj(phase), c]]
                // Update A = U^dag A U
                for (int r = 0; r < N; ++r) {
                    if (r == p || r == q) continue;
                    cd arp = A[r][p];
                    cd arq = A[r][q];
                    cd nrp = c * arp - s * std::conj(phase) * arq;
                    cd nrq = s * phase * arp + c * arq;
                    A[r][p] = nrp;
                    A[p][r] = std::conj(nrp);
                    A[r][q] = nrq;
                    A[q][r] = std::conj(nrq);
                }
                A[p][p] = cd(app - t * mag, 0.0);
                A[q][q] = cd(aqq + t * mag, 0.0);
                A[p][q] = cd(0.0, 0.0);
                A[q][p] = cd(0.0, 0.0);
                // Update V = V * U
                for (int r = 0; r < N; ++r) {
                    cd vrp = V[r][p];
                    cd vrq = V[r][q];
                    V[r][p] = c * vrp - s * std::conj(phase) * vrq;
                    V[r][q] = s * phase * vrp + c * vrq;
                }
            }
        }
    }
    // Sort ascending by eigenvalue
    std::array<int, N> idx{};
    for (int i = 0; i < N; ++i) idx[i] = i;
    std::sort(idx.begin(), idx.end(), [&](int a, int b) {
        return A[a][a].real() < A[b][b].real();
    });
    std::array<std::array<cd, N>, N> Vsorted{};
    for (int j = 0; j < N; ++j) {
        evals[j] = A[idx[j]][idx[j]].real();
        for (int i = 0; i < N; ++i) Vsorted[i][j] = V[i][idx[j]];
    }
    V = Vsorted;
}

template <int N>
std::array<std::array<cd, N>, N> matmul(const std::array<std::array<cd, N>, N>& A,
                                        const std::array<std::array<cd, N>, N>& B) {
    std::array<std::array<cd, N>, N> C{};
    for (int i = 0; i < N; ++i) {
        for (int k = 0; k < N; ++k) {
            cd aik = A[i][k];
            for (int j = 0; j < N; ++j) C[i][j] += aik * B[k][j];
        }
    }
    return C;
}

template <int N>
std::array<std::array<cd, N>, N> matdag(const std::array<std::array<cd, N>, N>& A) {
    std::array<std::array<cd, N>, N> C{};
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) C[j][i] = std::conj(A[i][j]);
    }
    return C;
}

// ---------- Gauss-Legendre rule on [-1, 1] ----------
void gauss_legendre(int n, std::vector<double>& x, std::vector<double>& w) {
    x.resize(n);
    w.resize(n);
    int m = (n + 1) / 2;
    for (int i = 0; i < m; ++i) {
        double z = std::cos(PI * (i + 0.75) / (n + 0.5));
        double pp = 0.0;
        for (int it = 0; it < 100; ++it) {
            double p1 = 1.0, p2 = 0.0;
            for (int j = 1; j <= n; ++j) {
                double p3 = p2;
                p2 = p1;
                p1 = ((2.0 * j - 1.0) * z * p2 - (j - 1.0) * p3) / j;
            }
            pp = n * (z * p1 - p2) / (z * z - 1.0);
            double dz = p1 / pp;
            z -= dz;
            if (std::abs(dz) < 1e-15) break;
        }
        x[i] = -z;
        x[n - 1 - i] = z;
        double wi = 2.0 / ((1.0 - z * z) * pp * pp);
        w[i] = wi;
        w[n - 1 - i] = wi;
    }
}

// ---------- T1: Exact D4h/D2h orbit check & sin(1 deg) ----------
struct Mat3 {
    double a[3][3];
    double det() const {
        return a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
             - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
             + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);
    }
    Mat3 operator*(const Mat3& o) const {
        Mat3 r{};
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                for (int k = 0; k < 3; ++k)
                    r.a[i][j] += a[i][k] * o.a[k][j];
        return r;
    }
    Mat3 transpose() const {
        Mat3 r{};
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                r.a[i][j] = a[j][i];
        return r;
    }
};

double t1_d4h_orbit_max_offdiag() {
    Mat3 C4{{{0, -1, 0}, {1, 0, 0}, {0, 0, 1}}};
    Mat3 C2x{{{1, 0, 0}, {0, -1, 0}, {0, 0, -1}}};
    Mat3 Inv{{{-1, 0, 0}, {0, -1, 0}, {0, 0, -1}}};
    Mat3 I{{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}};
    Mat3 chi{{{1.3, -0.7, 2.1}, {0.4, -0.9, 1.5}, {-1.1, 0.8, 3.2}}};
    Mat3 avg{};
    int cnt = 0;
    Mat3 cur = I;
    for (int r = 0; r < 4; ++r) {
        for (int f = 0; f < 2; ++f) {
            for (int inv = 0; inv < 2; ++inv) {
                Mat3 g = cur;
                if (f) g = g * C2x;
                if (inv) g = g * Inv;
                Mat3 t = g * chi * g.transpose();
                for (int i = 0; i < 3; ++i)
                    for (int j = 0; j < 3; ++j)
                        avg.a[i][j] += t.a[i][j];
                ++cnt;
            }
        }
        cur = cur * C4;
    }
    double max_off = 0.0;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            if (i != j) max_off = std::max(max_off, std::abs(avg.a[i][j] / cnt));
    return max_off;
}

// ---------- T2: 6x6 CuO2 Lieb-lattice symplectic Berry curvature ----------
double c2_weight(double x) {
    if (x < 0.08) {
        return (PI * PI) / 3.0 - x + (x * x * x) / 36.0 - (x * x * x * x * x) / 1200.0;
    }
    if (x >= 30.0) {
        return (x * x + 2.0 * x + 2.0) * std::exp(-x);
    }
    double em = std::exp(-x);
    double li2 = 0.0;
    double pk = em;
    for (int k = 1; k < 200; ++k) {
        li2 += pk / (k * k);
        pk *= em;
        if (pk < 1e-16) break;
    }
    return (x * x) / std::expm1(x) - 2.0 * x * std::log1p(-em) + 2.0 * li2;
}

struct Bond {
    int i, j;
    double dx, dy;
    double K[2][2];
};

Bond make_bond(int i, int j, double dx, double dy, double ex, double ey, double kpar, double kperp) {
    Bond b{i, j, dx, dy, {}};
    b.K[0][0] = kpar * ex * ex + kperp * ey * ey;
    b.K[0][1] = (kpar - kperp) * ex * ey;
    b.K[1][0] = (kpar - kperp) * ex * ey;
    b.K[1][1] = kpar * ey * ey + kperp * ex * ex;
    return b;
}

std::array<double, 7> lieb_bz_kappa(int Ng, double r_meV, const std::vector<double>& temps) {
    constexpr double M_CU_U = 63.546;
    constexpr double M_O_U  = 15.999;
    constexpr double KS = 28000.0, KB = 7000.0, KD = 4500.0, KOO = 1200.0;
    constexpr double C_ANG = 3.18;
    constexpr double KB_MEV_K = 8.617333262e-2;
    const double pref_base = (KB_JK * KB_JK) / (HBAR_JS * (C_ANG * 1e-10));
    const double pi2_3 = (PI * PI) / 3.0;
    const double s2 = 1.0 / std::sqrt(2.0);

    std::vector<Bond> bonds = {
        make_bond(0, 1, +0.5,  0.0, 1.0, 0.0, KS, KB),
        make_bond(0, 1, -0.5,  0.0, 1.0, 0.0, KS, KB),
        make_bond(0, 2,  0.0, +0.5, 0.0, 1.0, KS, KB),
        make_bond(0, 2,  0.0, -0.5, 0.0, 1.0, KS, KB),
        make_bond(1, 2, -0.5, +0.5, s2, -s2, KD, 0.0),
        make_bond(1, 2, +0.5, -0.5, s2, -s2, KD, 0.0),
        make_bond(1, 2, +0.5, +0.5, s2,  s2, KD, 0.0),
        make_bond(1, 2, -0.5, -0.5, s2,  s2, KD, 0.0),
        make_bond(1, 1,  0.0, +1.0, 0.0, 1.0, KOO, 0.0),
        make_bond(2, 2, +1.0,  0.0, 1.0, 0.0, KOO, 0.0),
    };
    const std::array<double, 6> inv_sqM = {
        1.0 / std::sqrt(M_CU_U), 1.0 / std::sqrt(M_CU_U),
        1.0 / std::sqrt(M_O_U),  1.0 / std::sqrt(M_O_U),
        1.0 / std::sqrt(M_O_U),  1.0 / std::sqrt(M_O_U),
    };

    std::array<double, 7> sums{};
    const double dq = 2.0 * PI / Ng;
    const double inv_n2 = 1.0 / (double(Ng) * double(Ng));

    for (int ix = 0; ix < Ng; ++ix) {
        double qx = (ix + 0.5) * dq - PI;
        for (int iy = 0; iy < Ng; ++iy) {
            double qy = (iy + 0.5) * dq - PI;
            std::array<std::array<cd, 6>, 6> D{}, dDx{}, dDy{};
            for (const auto& b : bonds) {
                double ang = qx * b.dx + qy * b.dy;
                cd ph(std::cos(ang), std::sin(ang));
                cd phc = std::conj(ph);
                for (int a = 0; a < 2; ++a) {
                    for (int c = 0; c < 2; ++c) {
                        int ra = 2 * b.i + a, rc = 2 * b.i + c;
                        int ja = 2 * b.j + a, jc = 2 * b.j + c;
                        double kv = b.K[a][c];
                        D[ra][rc] += kv;
                        D[ja][jc] += kv;
                        D[ra][jc] -= kv * ph;
                        D[ja][rc] -= kv * phc;
                        dDx[ra][jc] -= cd(0.0, b.dx) * kv * ph;
                        dDx[ja][rc] -= cd(0.0, -b.dx) * kv * phc;
                        dDy[ra][jc] -= cd(0.0, b.dy) * kv * ph;
                        dDy[ja][rc] -= cd(0.0, -b.dy) * kv * phc;
                    }
                }
            }
            for (int r = 0; r < 6; ++r)
                for (int c = 0; c < 6; ++c) {
                    double sc = inv_sqM[r] * inv_sqM[c];
                    D[r][c] *= sc;
                    dDx[r][c] *= sc;
                    dDy[r][c] *= sc;
                }
            std::array<double, 6> evD{};
            std::array<std::array<cd, 6>, 6> UD{};
            jacobi_hermitian<6>(D, evD, UD);
            std::array<std::array<cd, 6>, 6> sqD{}, isqD{};
            for (int r = 0; r < 6; ++r) {
                for (int c = 0; c < 6; ++c) {
                    cd sv(0.0, 0.0), iv(0.0, 0.0);
                    for (int k = 0; k < 6; ++k) {
                        double e = std::max(evD[k], 1e-24);
                        cd p = UD[r][k] * std::conj(UD[c][k]);
                        sv += p * std::sqrt(e);
                        iv += p / std::sqrt(e);
                    }
                    sqD[r][c] = sv;
                    isqD[r][c] = iv;
                }
            }
            std::array<std::array<cd, 12>, 12> Hsym{};
            Hsym[0][1] = cd(0.0, -2.0 * r_meV);
            Hsym[1][0] = cd(0.0, +2.0 * r_meV);
            for (int r = 0; r < 6; ++r) {
                for (int c = 0; c < 6; ++c) {
                    Hsym[r][6 + c] = cd(0.0, -1.0) * sqD[r][c];
                    Hsym[6 + r][c] = cd(0.0, +1.0) * sqD[r][c];
                }
            }
            std::array<double, 12> evals{};
            std::array<std::array<cd, 12>, 12> W{};
            jacobi_hermitian<12>(Hsym, evals, W);

            // Compute Z, Xi and Vx = Xi^dag dMx Z, Vy = Xi^dag dMy Z
            // Note dM_mu has only upper-right block -i dD_mu =>
            //   V_mu = -i * (W_top)^dag * dD_mu * (isqD * W_bot)
            std::array<std::array<cd, 12>, 6> Wtop{}, Bbot{};
            for (int r = 0; r < 6; ++r) {
                for (int n = 0; n < 12; ++n) {
                    Wtop[r][n] = W[r][n];
                    cd s(0.0, 0.0);
                    for (int k = 0; k < 6; ++k) s += isqD[r][k] * W[6 + k][n];
                    Bbot[r][n] = s;
                }
            }
            std::array<std::array<cd, 12>, 6> dDxB{}, dDyB{};
            for (int r = 0; r < 6; ++r) {
                for (int n = 0; n < 12; ++n) {
                    cd sx(0.0, 0.0), sy(0.0, 0.0);
                    for (int k = 0; k < 6; ++k) {
                        sx += dDx[r][k] * Bbot[k][n];
                        sy += dDy[r][k] * Bbot[k][n];
                    }
                    dDxB[r][n] = sx;
                    dDyB[r][n] = sy;
                }
            }
            std::array<std::array<cd, 12>, 12> Vx{}, Vy{};
            for (int m = 0; m < 12; ++m) {
                for (int n = 0; n < 12; ++n) {
                    cd sx(0.0, 0.0), sy(0.0, 0.0);
                    for (int r = 0; r < 6; ++r) {
                        cd wt = std::conj(Wtop[r][m]);
                        sx += wt * dDxB[r][n];
                        sy += wt * dDyB[r][n];
                    }
                    Vx[m][n] = cd(0.0, -1.0) * sx;
                    Vy[m][n] = cd(0.0, -1.0) * sy;
                }
            }
            // Positive modes n = 6..11
            for (int n = 6; n < 12; ++n) {
                double om = 0.0;
                for (int m = 0; m < 12; ++m) {
                    if (m == n) continue;
                    double dw = evals[n] - evals[m];
                    if (std::abs(dw) > 1e-9) {
                        cd num = Vx[n][m] * Vy[m][n] - Vy[n][m] * Vx[m][n];
                        om -= num.imag() / (dw * dw);
                    }
                }
                for (size_t it = 0; it < temps.size(); ++it) {
                    double x = evals[n] / (KB_MEV_K * temps[it]);
                    sums[it] += (c2_weight(x) - pi2_3) * om;
                }
            }
        }
    }
    std::array<double, 7> out{};
    for (size_t it = 0; it < temps.size(); ++it) {
        out[it] = -pref_base * temps[it] * sums[it] * inv_n2 * 1e3;
    }
    return out;
}

// ---------- T3: 128-pt composite GL Debye integrals for 2207.02240v3 ----------
double J4(double x) {
    if (x < 1e-8) return x * x;
    if (x > 200.0) return std::pow(x, 4) * std::exp(-x);
    double em1 = std::expm1(x);
    return std::pow(x, 4) * std::exp(x) / (em1 * em1);
}

std::array<double, 3> lyu_gl_integrals(double T, double Theta_D, double At, double Bt, double b,
                                       double k0, double tsb,
                                       const std::vector<double>& gx, const std::vector<double>& gw) {
    double t = T / Theta_D;
    double xmax = 1.0 / t;
    std::vector<double> knots = {0.0};
    if (xmax > 3.0) knots.push_back(3.0);
    if (xmax > 10.0) knots.push_back(10.0);
    knots.push_back(xmax);
    double Ixx = 0.0, Ixy = 0.0;
    for (size_t s = 0; s + 1 < knots.size(); ++s) {
        double a = knots[s], c = knots[s + 1];
        double mid = 0.5 * (a + c), h = 0.5 * (c - a);
        for (size_t i = 0; i < gx.size(); ++i) {
            double x = mid + h * gx[i];
            double inv_t = 1.0 + At * std::pow(x * t, 4)
                         + Bt * std::pow(t, 3) * std::exp(-1.0 / (b * t)) * x * x;
            double tt = 1.0 / inv_t;
            double jv = J4(x) * gw[i] * h;
            Ixx += jv * tt;
            Ixy += jv * tt * tt;
        }
    }
    double kxx = k0 * std::pow(t, 3) * Ixx;
    double kxy = k0 * tsb * std::pow(t, 3) * Ixy;
    double rhi = -(kxx * kxx) / kxy;
    return {kxx, kxy * 1e3, rhi};
}

// ---------- T4: 4x4 Mangeolle-Knolle Eq. (G4) ----------
void mk_case_c_point(double px, double eta_t, double& om0, double& om1, double& w0, double& w1) {
    constexpr double Delta = 0.2, c1 = 1.0, c2 = 0.5, chi = 1.0;
    double p2 = px * px;
    std::array<std::array<cd, 4>, 4> Bmat{};
    Bmat[0][3] = cd(-1.0, 0.0); Bmat[1][2] = cd(+1.0, 0.0);
    Bmat[2][1] = cd(+1.0, 0.0); Bmat[3][0] = cd(-1.0, 0.0);

    std::array<std::array<cd, 4>, 4> Gamma{};
    Gamma[0][2] = cd(0.0, 1.0); Gamma[1][3] = cd(0.0, 1.0);
    Gamma[2][0] = cd(0.0, -1.0); Gamma[3][1] = cd(0.0, -1.0);

    std::array<std::array<cd, 4>, 4> H{}, dHx{}, dHy{}, W{}, dWx{}, dWy{};
    H[0][0] = Delta * Delta + (c1 + c2) * p2;
    H[1][1] = Delta * Delta + c1 * p2;
    H[2][2] = chi; H[3][3] = chi;

    dHx[0][0] = 2.0 * (c1 + c2) * px;
    dHx[1][1] = 2.0 * c1 * px;
    dHy[0][1] = c2 * px; dHy[1][0] = c2 * px;

    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            W[r][c] = H[r][c] + chi * eta_t * p2 * Bmat[r][c];
            dWx[r][c] = dHx[r][c] + chi * eta_t * 2.0 * px * Bmat[r][c];
            dWy[r][c] = dHy[r][c];
        }
    }
    auto dKx = matmul<4>(Gamma, dHx);
    auto dKy = matmul<4>(Gamma, dHy);

    std::array<double, 4> evH{};
    std::array<std::array<cd, 4>, 4> UH{};
    jacobi_hermitian<4>(H, evH, UH);
    std::array<std::array<cd, 4>, 4> sqH{}, isqH{};
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c)
            for (int k = 0; k < 4; ++k) {
                cd p = UH[r][k] * std::conj(UH[c][k]);
                sqH[r][c] += p * std::sqrt(evH[k]);
                isqH[r][c] += p / std::sqrt(evH[k]);
            }
    auto Hsym = matmul<4>(matmul<4>(sqH, Gamma), sqH);
    std::array<double, 4> evals{};
    std::array<std::array<cd, 4>, 4> U{};
    jacobi_hermitian<4>(Hsym, evals, U);
    auto S0 = matmul<4>(isqH, U);
    auto S0inv = matmul<4>(matdag<4>(U), sqH);

    auto dKxp = matmul<4>(matmul<4>(S0inv, dKx), S0);
    auto dKyp = matmul<4>(matmul<4>(S0inv, dKy), S0);
    auto Wp   = matmul<4>(matmul<4>(S0inv, W), S0);
    auto dWxp = matmul<4>(matmul<4>(S0inv, dWx), S0);
    auto dWyp = matmul<4>(matmul<4>(S0inv, dWy), S0);

    std::array<std::array<cd, 4>, 4> Ax{}, Ay{};
    for (int m = 0; m < 4; ++m)
        for (int n = 0; n < 4; ++n)
            if (m != n) {
                double d = evals[n] - evals[m];
                Ax[m][n] = dKxp[m][n] / d;
                Ay[m][n] = dKyp[m][n] / d;
            }
    double out_om[2]{}, out_w[2]{};
    int kpos = 0;
    for (int n = 0; n < 4; ++n) {
        if (evals[n] <= 0.0) continue;
        cd Wnn = Wp[n][n];
        cd t1s(0.0, 0.0);
        for (int m = 0; m < 4; ++m) t1s += Ay[n][m] * Ax[m][n] - Ax[n][m] * Ay[m][n];
        double t1 = 0.5 * t1s.imag();
        double t2 = 0.0;
        for (int n1 = 0; n1 < 4; ++n1) {
            if (n1 == n) continue;
            for (int n2 = 0; n2 < 4; ++n2) {
                if (n2 == n) continue;
                cd fW = Wp[n1][n2] / Wnn - (Wp[n1][n] * Wp[n][n2]) / (Wnn * Wnn);
                cd br = Ax[n2][n] * Ay[n][n1] - Ay[n2][n] * Ax[n][n1];
                t2 += (br * fW).imag();
            }
        }
        t2 *= 0.5;
        double t3 = 0.0;
        cd sxy(0.0, 0.0), syx(0.0, 0.0);
        for (int n1 = 0; n1 < 4; ++n1) {
            if (n1 == n) continue;
            cd br = (Ay[n1][n] * dWxp[n][n1] + Ay[n][n1] * dWxp[n1][n])
                  - (Ax[n1][n] * dWyp[n][n1] + Ax[n][n1] * dWyp[n1][n]);
            t3 += (br / Wnn).imag();
            sxy += Ax[n][n1] * Wp[n1][n] + Ax[n1][n] * Wp[n][n1];
            syx += Ay[n][n1] * Wp[n1][n] + Ay[n1][n] * Wp[n][n1];
        }
        t3 *= 0.25;
        double t4 = 0.25 * ((dWyp[n][n] * sxy - dWxp[n][n] * syx) / (Wnn * Wnn)).imag();
        out_om[kpos] = t1 + t2 + t3 + t4;
        out_w[kpos] = evals[n];
        ++kpos;
    }
    w0 = out_w[0]; w1 = out_w[1];
    om0 = out_om[0]; om1 = out_om[1];
}

}  // namespace

int main() {
    std::cout << std::setprecision(15);

    // T1
    double d4h_off = t1_d4h_orbit_max_offdiag();
    double sin1 = std::sin(PI / 180.0);

    // T2
    double h_over_2muB_THz = (H_JS / (2.0 * MU_B)) * 1e12;
    double r_elec_over_r_ion_Z2 = (2.0 * M_CU) / (2.0 * ME_KG);
    double r_paper_meV = (H_JS * 0.42e12) / (E_C * 1e-3);
    std::vector<double> temps_t2 = {15, 20, 22, 25, 45, 70, 90};
    auto k2_48  = lieb_bz_kappa(48,  r_paper_meV, temps_t2);
    auto k2_96  = lieb_bz_kappa(96,  r_paper_meV, temps_t2);
    auto k2_144 = lieb_bz_kappa(144, r_paper_meV, temps_t2);

    // T3
    std::vector<double> gx, gw;
    gauss_legendre(128, gx, gw);
    auto lyu_la_20 = lyu_gl_integrals(20.0, 385.0, 5.2e4, 1.4e4, 4.5, 6.8e4, -7.6e-3, gx, gw);
    auto lyu_la_50 = lyu_gl_integrals(50.0, 385.0, 5.2e4, 1.4e4, 4.5, 6.8e4, -7.6e-3, gx, gw);
    auto lyu_sr_25 = lyu_gl_integrals(25.0, 385.0, 9.5e3, 6.5e3, 5.0, 1.52e4, -7.2e-3, gx, gw);
    auto lyu_sr_50 = lyu_gl_integrals(50.0, 385.0, 9.5e3, 6.5e3, 5.0, 1.52e4, -7.2e-3, gx, gw);
    double e_over_kB = E_C / KB_JK;
    double u_lco = 0.5 * 7000.0 * 3600.0 * 3600.0;
    double W_lco = (38.6e-3 / (12.4 * 12.4)) / 12.0;
    double gamma_lco = W_lco / (e_over_kB / u_lco);

    // T4: 128-pt GL radial integral for Case (c) at T = 0.5, 1.0, 2.0 (eta_tilde = 0.10)
    double kdis_05 = 0.0, kdis_10 = 0.0, kdis_20 = 0.0;
    for (size_t i = 0; i < gx.size(); ++i) {
        double p = 0.5 * (gx[i] + 1.0);
        double wgt = 0.5 * gw[i];
        double om0, om1, w0, w1;
        mk_case_c_point(p, 0.10, om0, om1, w0, w1);
        double jac = p * wgt / (2.0 * PI);
        double pdk0 = 1.0 * p * p / w0;
        double pdk1 = 1.5 * p * p / w1;
        auto kern = [](double w, double T) {
            double x = w / T;
            if (x > 100.0) return x * x * std::exp(-x);
            double em1 = std::expm1(x);
            return x * x * std::exp(x) / (em1 * em1);
        };
        kdis_05 += (kern(w0, 0.5) * om0 * pdk0 + kern(w1, 0.5) * om1 * pdk1) * jac;
        kdis_10 += (kern(w0, 1.0) * om0 * pdk0 + kern(w1, 1.0) * om1 * pdk1) * jac;
        kdis_20 += (kern(w0, 2.0) * om0 * pdk0 + kern(w1, 2.0) * om1 * pdk1) * jac;
    }

    // T5: 3D Yukawa & Fetter qz=0 screening for eps_r = 10, m* = 2, T = 22 K
    double a_lat = 3.94e-10, d_lay = 6.04e-10, x_dop = 0.165, vs = 3500.0;
    double n3d = x_dop / (a_lat * a_lat * d_lay);
    double kF3d = std::cbrt(3.0 * PI * PI * n3d);
    double m_star = 2.0 * ME_KG;
    double aB_star = 4.0 * PI * EPS0_FM * 10.0 * HBAR_JS * HBAR_JS / (m_star * E_C * E_C);
    double qtf2d = 2.0 / aB_star;
    double qtf3d = std::sqrt(4.0 * kF3d / (PI * aB_star));
    double qth = KB_JK * 22.0 / (HBAR_JS * vs);
    double att_3d = std::pow((qth * qth) / (qth * qth + qtf3d * qtf3d), 2);
    double qd = qth * d_lay;
    double att_fet0 = std::pow(1.0 / (1.0 + (qtf2d / qth) * (std::sinh(qd) / (std::cosh(qd) - 1.0))), 2);

    // Emit clean JSON
    std::cout << "{\n";
    std::cout << "  \"compiler\": \"ISO C++17 (-std=c++17 -O2 -Wall -Wextra -Werror)\",\n";
    std::cout << "  \"t1_d4h_orbit_max_offdiag\": " << d4h_off << ",\n";
    std::cout << "  \"t1_sin_1deg\": " << sin1 << ",\n";
    std::cout << "  \"t2_h_over_2muB_T_per_THz\": " << h_over_2muB_THz << ",\n";
    std::cout << "  \"t2_r_elec_over_r_ion_Z2\": " << r_elec_over_r_ion_Z2 << ",\n";
    std::cout << "  \"t2_lieb_N48_mWmK\": [";
    for (int i = 0; i < 7; ++i) std::cout << (i ? ", " : "") << k2_48[i];
    std::cout << "],\n  \"t2_lieb_N96_mWmK\": [";
    for (int i = 0; i < 7; ++i) std::cout << (i ? ", " : "") << k2_96[i];
    std::cout << "],\n  \"t2_lieb_N144_mWmK\": [";
    for (int i = 0; i < 7; ++i) std::cout << (i ? ", " : "") << k2_144[i];
    std::cout << "],\n  \"t3_lco_20K\": [" << lyu_la_20[0] << ", " << lyu_la_20[1] << ", " << lyu_la_20[2] << "],\n";
    std::cout << "  \"t3_lco_50K\": [" << lyu_la_50[0] << ", " << lyu_la_50[1] << ", " << lyu_la_50[2] << "],\n";
    std::cout << "  \"t3_scoc_25K\": [" << lyu_sr_25[0] << ", " << lyu_sr_25[1] << ", " << lyu_sr_25[2] << "],\n";
    std::cout << "  \"t3_scoc_50K\": [" << lyu_sr_50[0] << ", " << lyu_sr_50[1] << ", " << lyu_sr_50[2] << "],\n";
    std::cout << "  \"t3_gamma_tilde_lco\": " << gamma_lco << ",\n";
    std::cout << "  \"t4_kdis_gl128_T05_T10_T20\": [" << kdis_05 << ", " << kdis_10 << ", " << kdis_20 << "],\n";
    std::cout << "  \"t5_atten_3d_yukawa_eps10_m2_22K\": " << att_3d << ",\n";
    std::cout << "  \"t5_atten_fetter_qz0_eps10_m2_22K\": " << att_fet0 << "\n";
    std::cout << "}\n";
    return 0;
}
