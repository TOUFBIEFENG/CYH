/* Demo QC-LDPC, HARQ-IR and SI-NOMP. See scripts/build_ldpc.ps1. */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef _WIN32
#define API_EXPORT __declspec(dllexport)
#else
#define API_EXPORT
#endif

/* =========================================================================
 * 一、标准 CRC-16-CCITT + 系统准循环 QC-LDPC (Z=32, K_info=880, K_tot=896, N_mother=2688)
 * ========================================================================= */
#define LDPC_Z      32
#define LDPC_KB     28
#define LDPC_MB     56
#define LDPC_NB     84
#define LDPC_KINFO  880
#define LDPC_KTOT   896     /* 28 * 32 = 880 info + 16 CRC */
#define LDPC_MCHK   1792    /* 56 * 32 parity checks */
#define LDPC_NMOTH  2688    /* 84 * 32 mother code (R=1/3, RV0 前1792bit为R=1/2核码) */
#define MAX_ROW_DEG 6
#define LDPC_LLR_MAX  60.0f
#define LDPC_C2V_MAX  30.0f
#define LDPC_HARQ_MAX (4.0f * LDPC_LLR_MAX)

typedef struct {
    int deg;
    int col[MAX_ROW_DEG];
    int sh[MAX_ROW_DEG];
} QCBaseRow;

static QCBaseRow g_bg[LDPC_MB];
static int g_ldpc_inited = 0;

/* 确定性构造无 4-cycle 准循环基矩阵（双对角核码 r=0..27 + Raptor-like 增量冗余扩展 r=28..55） */
static void init_qc_ldpc_bg(void) {
    if (g_ldpc_inited) return;
    uint32_t st = 20261101u;
    #define NEXT_R() (st = st * 1664525u + 1013904223u)

    /* 核心校验行 r = 0..27：每行连接 3 个不同信息块 + 下三角双对角核校验 (p_r 与 p_{r-1}) */
    for (int r = 0; r < LDPC_KB; ++r) {
        int c0 = (r * 3 + 0) % LDPC_KB;
        int c1 = (r * 5 + 7) % LDPC_KB;
        if (c1 == c0) c1 = (c1 + 1) % LDPC_KB;
        int c2 = (r * 11 + 13) % LDPC_KB;
        while (c2 == c0 || c2 == c1) c2 = (c2 + 1) % LDPC_KB;

        int d = 0;
        g_bg[r].col[d] = c0; g_bg[r].sh[d] = (int)((NEXT_R() >> 16) % LDPC_Z); d++;
        g_bg[r].col[d] = c1; g_bg[r].sh[d] = (int)((NEXT_R() >> 16) % LDPC_Z); d++;
        g_bg[r].col[d] = c2; g_bg[r].sh[d] = (int)((NEXT_R() >> 16) % LDPC_Z); d++;
        if (r > 0) {
            g_bg[r].col[d] = LDPC_KB + (r - 1);
            g_bg[r].sh[d]  = (r % 5 == 0) ? 1 : 0;
            d++;
        }
        g_bg[r].col[d] = LDPC_KB + r;
        g_bg[r].sh[d]  = 0; /* 对角线零移位，O(K) 精确递推编码！ */
        d++;
        g_bg[r].deg = d;
    }

    /* 扩展增量冗余行 r = 28..55：每行连接 3 个信息块 + 2 个核校验块 + 1 个扩展校验块 p_r (零移位) */
    for (int r = LDPC_KB; r < LDPC_MB; ++r) {
        int rr = r - LDPC_KB;
        int c0 = (rr * 7 + 2) % LDPC_KB;
        int c1 = (rr * 13 + 9) % LDPC_KB;
        if (c1 == c0) c1 = (c1 + 1) % LDPC_KB;
        int c2 = (rr * 17 + 19) % LDPC_KB;
        while (c2 == c0 || c2 == c1) c2 = (c2 + 1) % LDPC_KB;
        int p0 = LDPC_KB + ((rr * 5 + 3) % LDPC_KB);
        int p1 = LDPC_KB + ((rr * 9 + 11) % LDPC_KB);
        if (p1 == p0) p1 = LDPC_KB + ((p1 - LDPC_KB + 1) % LDPC_KB);

        int d = 0;
        g_bg[r].col[d] = c0; g_bg[r].sh[d] = (int)((NEXT_R() >> 16) % LDPC_Z); d++;
        g_bg[r].col[d] = c1; g_bg[r].sh[d] = (int)((NEXT_R() >> 16) % LDPC_Z); d++;
        g_bg[r].col[d] = c2; g_bg[r].sh[d] = (int)((NEXT_R() >> 16) % LDPC_Z); d++;
        g_bg[r].col[d] = p0; g_bg[r].sh[d] = (int)((NEXT_R() >> 16) % LDPC_Z); d++;
        g_bg[r].col[d] = p1; g_bg[r].sh[d] = (int)((NEXT_R() >> 16) % LDPC_Z); d++;
        g_bg[r].col[d] = LDPC_KB + r; g_bg[r].sh[d] = 0; d++;
        g_bg[r].deg = d;
    }
    #undef NEXT_R
    g_ldpc_inited = 1;
}

static uint16_t crc16_ccitt_bits(const uint8_t* bits, int n_bits) {
    uint16_t crc = 0xFFFFu;
    for (int i = 0; i < n_bits; ++i) {
        uint16_t fb = ((crc >> 15) & 1u) ^ (bits[i] & 1u);
        crc = (uint16_t)((crc << 1) & 0xFFFFu);
        if (fb) crc ^= 0x1021u;
    }
    return crc;
}

/* 编码单个 880 bit 块为 2688 bit 系统母码，并校验 H*c=0 */
static void ldpc_encode_one(const uint8_t* info880, uint8_t* mother2688) {
    memcpy(mother2688, info880, LDPC_KINFO);
    uint16_t crc = crc16_ccitt_bits(info880, LDPC_KINFO);
    for (int b = 0; b < 16; ++b) {
        mother2688[LDPC_KINFO + b] = (uint8_t)((crc >> (15 - b)) & 1u);
    }
    memset(mother2688 + LDPC_KTOT, 0, LDPC_MCHK);

    for (int r = 0; r < LDPC_MB; ++r) {
        const QCBaseRow* br = &g_bg[r];
        int p_col = LDPC_KB + r;
        for (int z = 0; z < LDPC_Z; ++z) {
            uint8_t acc = 0;
            for (int j = 0; j < br->deg - 1; ++j) {
                int idx = br->col[j] * LDPC_Z + ((z + br->sh[j]) & (LDPC_Z - 1));
                acc ^= mother2688[idx];
            }
            mother2688[p_col * LDPC_Z + z] = acc;
        }
    }
}

/* Only extension parity bits are degree-one leaves. An unobserved (or
 * exactly erased) leaf can satisfy its own check for either data decision.
 * Apply this rule per lifted row, including partially transmitted groups. */
static inline int ldpc_row_active(int r, int z, const float* soft_buf) {
    return r < LDPC_KB || !soft_buf || soft_buf[(LDPC_KB + r) * LDPC_Z + z] != 0.0f;
}

static int ldpc_syndrome_errors(const uint8_t* mother2688, const float* soft_buf) {
    int err = 0;
    for (int r = 0; r < LDPC_MB; ++r) {
        const QCBaseRow* br = &g_bg[r];
        for (int z = 0; z < LDPC_Z; ++z) {
            if (!ldpc_row_active(r, z, soft_buf)) continue;
            uint8_t acc = 0;
            for (int j = 0; j < br->deg; ++j) {
                int idx = br->col[j] * LDPC_Z + ((z + br->sh[j]) & (LDPC_Z - 1));
                acc ^= mother2688[idx];
            }
            if (acc) err++;
        }
    }
    return err;
}

API_EXPORT int ldpc_verify_parity(const uint8_t* mother2688) {
    init_qc_ldpc_bg();
    return ldpc_syndrome_errors(mother2688, NULL); /* Fully encoded word. */
}

/* 3GPP 风格 RV 起始偏移（RV0=0 覆盖系统+核校验；RV2=896 覆盖核+扩展增量冗余；RV3=1792 覆盖扩展+系统；RV1=448） */
static inline int rv_start_offset(int rv) {
    if (rv == 0) return 0;
    if (rv == 2) return 896;
    if (rv == 3) return 1792;
    return 448;
}

API_EXPORT void ldpc_encode_ratematch_batch(
    const uint8_t* info_batch,   /* [n_cb, 880] */
    uint8_t*       mother_batch, /* [n_cb, 2688] */
    uint8_t*       cw_batch,     /* [n_cb, E_cb] */
    int n_cb, int E_cb, int rv)
{
    init_qc_ldpc_bg();
    int off = rv_start_offset(rv);
    #pragma omp parallel for schedule(static)
    for (int c = 0; c < n_cb; ++c) {
        uint8_t* m = mother_batch + c * LDPC_NMOTH;
        ldpc_encode_one(info_batch + c * LDPC_KINFO, m);
        uint8_t* cw = cw_batch + c * E_cb;
        for (int i = 0; i < E_cb; ++i) {
            cw[i] = m[(off + i) % LDPC_NMOTH];
        }
    }
}

API_EXPORT void ldpc_ratematch_from_mother_batch(
    const uint8_t* mother_batch,
    uint8_t*       cw_batch,
    int n_cb, int E_cb, int rv)
{
    int off = rv_start_offset(rv);
    #pragma omp parallel for schedule(static)
    for (int c = 0; c < n_cb; ++c) {
        const uint8_t* m = mother_batch + c * LDPC_NMOTH;
        uint8_t* cw = cw_batch + c * E_cb;
        for (int i = 0; i < E_cb; ++i) {
            cw[i] = m[(off + i) % LDPC_NMOTH];
        }
    }
}

/* 25 迭代 Layered Normalized Min-Sum 译码器（支持 HARQ-IR 软缓冲累加与 CRC-16 校验！） */
static int ldpc_decode_one_nms(const float* soft_buf, uint8_t* out_info880, int max_iter) {
    /* 最多 56*32 = 1792 行，每行最多 6 个非零元 */
    float msg_c2v[LDPC_MCHK * MAX_ROW_DEG];
    float post[LDPC_NMOTH];
    uint8_t hd[LDPC_NMOTH];
    const float alpha = 0.75f;

    memset(msg_c2v, 0, sizeof(msg_c2v));
    /* Scale the decoder copy as a whole. Two saturated check messages
     * must be able to overturn one wrong strong prior on a degree-2 bit.
     * The HARQ accumulator stays in the original channel LLR units. */
    float peak = LDPC_C2V_MAX;
    for (int i = 0; i < LDPC_NMOTH; ++i) {
        float mag = fabsf(soft_buf[i]);
        if (mag > peak) peak = mag;
    }
    const float scale = LDPC_C2V_MAX / peak;
    for (int i = 0; i < LDPC_NMOTH; ++i) post[i] = soft_buf[i] * scale;

    for (int it = 0; it < max_iter; ++it) {
        for (int r = 0; r < LDPC_MB; ++r) {
            const QCBaseRow* br = &g_bg[r];
            int deg = br->deg;
            for (int z = 0; z < LDPC_Z; ++z) {
                int row_id = r * LDPC_Z + z;
                float* c2v = msg_c2v + row_id * MAX_ROW_DEG;

                if (!ldpc_row_active(r, z, soft_buf)) continue;

                float v2c[MAX_ROW_DEG];
                int v_idx[MAX_ROW_DEG];
                int sgn_prod = 1;
                float min1 = 1e9f, min2 = 1e9f;
                int min_pos = 0;

                for (int j = 0; j < deg; ++j) {
                    int idx = br->col[j] * LDPC_Z + ((z + br->sh[j]) & (LDPC_Z - 1));
                    v_idx[j] = idx;
                    float q = post[idx] - c2v[j];
                    v2c[j] = q;
                    if (q < 0.0f) sgn_prod = -sgn_prod;
                    float aq = fabsf(q);
                    if (aq < min1) {
                        min2 = min1; min1 = aq; min_pos = j;
                    } else if (aq < min2) {
                        min2 = aq;
                    }
                }

                float a_min1 = alpha * min1;
                float a_min2 = alpha * min2;
                for (int j = 0; j < deg; ++j) {
                    int s = (v2c[j] < 0.0f) ? -sgn_prod : sgn_prod;
                    float mag = (j == min_pos) ? a_min2 : a_min1;
                    float new_c = (float)s * mag;
                    if (new_c > LDPC_C2V_MAX) new_c = LDPC_C2V_MAX;
                    if (new_c < -LDPC_C2V_MAX) new_c = -LDPC_C2V_MAX;
                    post[v_idx[j]] = v2c[j] + new_c;
                    c2v[j] = new_c;
                }
            }
        }

        /* All checks must see the same end-of-sweep posterior. Early
         * termination needs both parity and CRC. At the iteration limit
         * the API still reports the CRC of the final payload decision. */
        for (int i = 0; i < LDPC_NMOTH; ++i) hd[i] = (post[i] < 0.0f) ? 1u : 0u;
        if (ldpc_syndrome_errors(hd, soft_buf) == 0 || it == max_iter - 1) {
            uint16_t crc_calc = crc16_ccitt_bits(hd, LDPC_KINFO);
            uint16_t crc_rx = 0;
            for (int b = 0; b < 16; ++b) crc_rx = (uint16_t)((crc_rx << 1) | hd[LDPC_KINFO + b]);
            if (crc_calc == crc_rx) {
                memcpy(out_info880, hd, LDPC_KINFO);
                return 0; /* CRC PASS! */
            }
        }
    }
    for (int i = 0; i < LDPC_KINFO; ++i) out_info880[i] = (post[i] < 0.0f) ? 1u : 0u;
    return 1; /* CRC FAIL */
}

API_EXPORT void ldpc_harq_decode_batch(
    const float* llr_batch,      /* [n_cb, E_cb] 本轮信道 LLR */
    float*       soft_buf_batch, /* [n_cb, 2688] HARQ 软缓冲（就地累加） */
    uint8_t*     out_info_batch, /* [n_cb, 880] */
    int*         crc_err_batch,  /* [n_cb] (0=通过, 1=失败) */
    int n_cb, int E_cb, int rv, int max_iter)
{
    init_qc_ldpc_bg();
    int off = rv_start_offset(rv);
    #pragma omp parallel for schedule(dynamic, 4)
    for (int c = 0; c < n_cb; ++c) {
        const float* llr = llr_batch + c * E_cb;
        float* sbuf = soft_buf_batch + c * LDPC_NMOTH;
        for (int i = 0; i < E_cb; ++i) {
            /* A valid four-round transmission never exceeds this cap.
             * Treat a missing (NaN) observation as an erasure. */
            const int k = (off + i) % LDPC_NMOTH;
            float obs = isnan(llr[i]) ? 0.0f : llr[i];
            if (obs > LDPC_LLR_MAX) obs = LDPC_LLR_MAX;
            if (obs < -LDPC_LLR_MAX) obs = -LDPC_LLR_MAX;
            float sum = sbuf[k] + obs;
            if (sum > LDPC_HARQ_MAX) sum = LDPC_HARQ_MAX;
            if (sum < -LDPC_HARQ_MAX) sum = -LDPC_HARQ_MAX;
            sbuf[k] = sum;
        }
        crc_err_batch[c] = ldpc_decode_one_nms(sbuf, out_info_batch + c * LDPC_KINFO, max_iter);
    }
}

/* =========================================================================
 * 二、高速 C + OpenMP 无网格连续多普勒 SI-NOMP 稀疏抽头批量提取器
 *     输入：U_batch [n_frames, 4, 16]（已解旋慢时间观测，实虚分开），输出每帧最多 10 径 (l, k, h_r, h_i)
 * ========================================================================= */
#define N_DOPP   16
#define N_ROWS   4
#define MAX_TAPS 10

static void dft16_norm(const double* ur, const double* ui, double* vr, double* vi) {
    const double inv4 = 0.25;
    for (int m = 0; m < N_DOPP; ++m) {
        double sr = 0.0, si = 0.0;
        for (int n = 0; n < N_DOPP; ++n) {
            double ang = -6.2831853071795864769 * (double)(m * n) / 16.0;
            double c = cos(ang), s = sin(ang);
            sr += ur[n] * c - ui[n] * s;
            si += ur[n] * s + ui[n] * c;
        }
        vr[m] = sr * inv4;
        vi[m] = si * inv4;
    }
}

static double candan_offset_c(double vm1r, double vm1i, double v0r, double v0i, double vp1r, double vp1i) {
    /* Candan (2011) 闭式旁瓣相位比反演 */
    double nr = vm1r - vp1r, ni = vm1i - vp1i;
    double dr = 2.0 * v0r - vm1r - vp1r, di = 2.0 * v0i - vm1i - vp1i;
    double den = dr * dr + di * di;
    if (den < 1e-24) return 0.0;
    double re_q = (nr * dr + ni * di) / den;
    double c = 0.196349540849362077; /* pi / 16 */
    double val = atan(tan(c) * re_q) / c;
    if (val > 0.5) val = 0.5;
    if (val < -0.5) val = -0.5;
    return val;
}

static double newton_1d_c(const double* rr, const double* ri, double k0, double kmax) {
    const double inv4 = 0.25;
    const double two_pi_N = 6.2831853071795864769 / 16.0;
    double k = k0;
    for (int st = 0; st < 2; ++st) {
        double gr = 0.0, gi = 0.0, g1r = 0.0, g1i = 0.0, g2r = 0.0, g2i = 0.0;
        for (int n = 0; n < N_DOPP; ++n) {
            double ang = -two_pi_N * k * (double)n;
            double c = cos(ang) * inv4, s = sin(ang) * inv4;
            double tr = c * rr[n] - s * ri[n];
            double ti = c * ri[n] + s * rr[n];
            gr += tr; gi += ti;
            double wn = -two_pi_N * (double)n;
            /* d/dk of e^{-j*2pi*k*n/N} = j * wn * e^{...} -> (-wn*ti, +wn*tr) */
            g1r += -wn * ti; g1i += wn * tr;
            double wn2 = wn * wn;
            g2r += -wn2 * tr; g2i += -wn2 * ti;
        }
        double f0 = gr * gr + gi * gi;
        double fp = 2.0 * (gr * g1r + gi * g1i);
        double fpp = 2.0 * (g1r * g1r + g1i * g1i + gr * g2r + gi * g2i);
        if (fpp >= -1e-12) break;
        double dk = -fp / fpp;
        if (dk > 0.25) dk = 0.25;
        if (dk < -0.25) dk = -0.25;
        double kt = k + dk;
        if (kt > kmax) kt = kmax;
        if (kt < -kmax) kt = -kmax;
        double tr0 = 0.0, ti0 = 0.0;
        for (int n = 0; n < N_DOPP; ++n) {
            double ang = -two_pi_N * kt * (double)n;
            double c = cos(ang) * inv4, s = sin(ang) * inv4;
            tr0 += c * rr[n] - s * ri[n];
            ti0 += c * ri[n] + s * rr[n];
        }
        if (tr0 * tr0 + ti0 * ti0 > f0) k = kt;
        else break;
    }
    return k;
}

/* 微型复数厄米正定 Cholesky/高斯消元求行内 LS 权重 h_hat = (A^H A + 1e-10 I)^{-1} A^H u */
static void solve_row_ls(const double* ur, const double* ui, const double* ks, int P, double* hr, double* hi, double* res_r, double* res_i) {
    const double inv4 = 0.25;
    const double two_pi_N = 6.2831853071795864769 / 16.0;
    double Ar[N_DOPP][MAX_TAPS], Ai[N_DOPP][MAX_TAPS];
    for (int p = 0; p < P; ++p) {
        for (int n = 0; n < N_DOPP; ++n) {
            double ang = two_pi_N * ks[p] * (double)n;
            Ar[n][p] = cos(ang) * inv4;
            Ai[n][p] = sin(ang) * inv4;
        }
    }
    double Gr[MAX_TAPS][MAX_TAPS], Gi[MAX_TAPS][MAX_TAPS], br[MAX_TAPS], bi[MAX_TAPS];
    for (int i = 0; i < P; ++i) {
        double sr = 0.0, si = 0.0;
        for (int n = 0; n < N_DOPP; ++n) {
            sr += Ar[n][i] * ur[n] + Ai[n][i] * ui[n];
            si += Ar[n][i] * ui[n] - Ai[n][i] * ur[n];
        }
        br[i] = sr; bi[i] = si;
        for (int j = 0; j < P; ++j) {
            double gr = 0.0, gi = 0.0;
            for (int n = 0; n < N_DOPP; ++n) {
                gr += Ar[n][i] * Ar[n][j] + Ai[n][i] * Ai[n][j];
                gi += Ar[n][i] * Ai[n][j] - Ai[n][i] * Ar[n][j];
            }
            if (i == j) gr += 1e-10;
            Gr[i][j] = gr; Gi[i][j] = gi;
        }
    }
    /* 高斯-约旦复数求解（P <= 10，微秒级） */
    for (int i = 0; i < P; ++i) {
        double pr = Gr[i][i], pi = Gi[i][i];
        double d2 = pr * pr + pi * pi + 1e-24;
        for (int j = i; j < P; ++j) {
            double nr = (Gr[i][j] * pr + Gi[i][j] * pi) / d2;
            double ni = (Gi[i][j] * pr - Gr[i][j] * pi) / d2;
            Gr[i][j] = nr; Gi[i][j] = ni;
        }
        double nbr = (br[i] * pr + bi[i] * pi) / d2;
        double nbi = (bi[i] * pr - br[i] * pi) / d2;
        br[i] = nbr; bi[i] = nbi;
        for (int k = 0; k < P; ++k) {
            if (k == i) continue;
            double fr = Gr[k][i], fi = Gi[k][i];
            for (int j = i; j < P; ++j) {
                Gr[k][j] -= fr * Gr[i][j] - fi * Gi[i][j];
                Gi[k][j] -= fr * Gi[i][j] + fi * Gr[i][j];
            }
            br[k] -= fr * br[i] - fi * bi[i];
            bi[k] -= fr * bi[i] + fi * br[i];
        }
    }
    for (int p = 0; p < P; ++p) { hr[p] = br[p]; hi[p] = bi[p]; }
    for (int n = 0; n < N_DOPP; ++n) {
        double yr = 0.0, yi = 0.0;
        for (int p = 0; p < P; ++p) {
            yr += Ar[n][p] * hr[p] - Ai[n][p] * hi[p];
            yi += Ar[n][p] * hi[p] + Ai[n][p] * hr[p];
        }
        res_r[n] = ur[n] - yr;
        res_i[n] = ui[n] - yi;
    }
}

API_EXPORT void si_nomp_batch_c(
    const float* U_r_in,      /* [n_frames, 4, 16] */
    const float* U_i_in,      /* [n_frames, 4, 16] */
    const float* sig2_thr_in, /* [n_frames] */
    const int*   kmax_in,     /* [n_frames] */
    int*         P_out,       /* [n_frames] */
    int*         l_out,       /* [n_frames, 10] */
    float*       k_out,       /* [n_frames, 10] */
    float*       hr_out,      /* [n_frames, 10] */
    float*       hi_out,      /* [n_frames, 10] */
    int n_frames, int lp_idx, float pilot_amp, int max_iter)
{
    const double two_pi_MN = 6.2831853071795864769 / 1024.0;
    #pragma omp parallel for schedule(dynamic, 4)
    for (int f = 0; f < n_frames; ++f) {
        double Ur[N_ROWS][N_DOPP], Ui[N_ROWS][N_DOPP];
        double Rr[N_ROWS][N_DOPP], Ri[N_ROWS][N_DOPP];
        double Vr[N_ROWS][N_DOPP], Vi[N_ROWS][N_DOPP];
        double y_en = 0.0;
        for (int l = 0; l < N_ROWS; ++l) {
            for (int n = 0; n < N_DOPP; ++n) {
                int idx = (f * N_ROWS + l) * N_DOPP + n;
                Ur[l][n] = (double)U_r_in[idx] * (double)pilot_amp;
                Ui[l][n] = (double)U_i_in[idx] * (double)pilot_amp;
                Rr[l][n] = Ur[l][n]; Ri[l][n] = Ui[l][n];
                y_en += Ur[l][n] * Ur[l][n] + Ui[l][n] * Ui[l][n];
            }
            dft16_norm(Rr[l], Ri[l], Vr[l], Vi[l]);
        }

        double thr = 64.0 * (double)sig2_thr_in[f];
        if (thr < 1e-24 * y_en) thr = 1e-24 * y_en;
        int kmax = kmax_in[f];
        int n_cand = 2 * kmax + 1;
        int blocked[N_ROWS][17];
        memset(blocked, 0, sizeof(blocked));

        double row_k[N_ROWS][MAX_TAPS], row_hr[N_ROWS][MAX_TAPS], row_hi[N_ROWS][MAX_TAPS];
        int row_P[N_ROWS] = {0, 0, 0, 0};
        int n_acc = 0;
        int max_trials = max_iter + (N_ROWS + max_iter) * n_cand;

        for (int tr = 0; tr < max_trials && n_acc < max_iter; ++tr) {
            double res_en = 0.0;
            for (int l = 0; l < N_ROWS; ++l)
                for (int n = 0; n < N_DOPP; ++n)
                    res_en += Rr[l][n] * Rr[l][n] + Ri[l][n] * Ri[l][n];
            if (res_en <= thr) break;

            double best_m = -1.0;
            int best_l = -1, best_im = -1, best_m0 = 0;
            for (int l = 0; l < N_ROWS; ++l) {
                for (int im = 0; im < n_cand; ++im) {
                    if (blocked[l][im]) continue;
                    int m0 = im - kmax;
                    int col = (m0 + 16) & 15;
                    double mag2 = Vr[l][col] * Vr[l][col] + Vi[l][col] * Vi[l][col];
                    if (mag2 > best_m) { best_m = mag2; best_l = l; best_im = im; best_m0 = m0; }
                }
            }
            if (best_l < 0 || best_m <= 0.0) break;

            int c0 = (best_m0 + 16) & 15, cm1 = (best_m0 - 1 + 16) & 15, cp1 = (best_m0 + 1 + 16) & 15;
            double d0 = candan_offset_c(Vr[best_l][cm1], Vi[best_l][cm1], Vr[best_l][c0], Vi[best_l][c0], Vr[best_l][cp1], Vi[best_l][cp1]);
            double k_init = (double)best_m0 + d0;
            if (k_init > (double)kmax) k_init = (double)kmax;
            if (k_init < -(double)kmax) k_init = -(double)kmax;
            double k_hat = newton_1d_c(Rr[best_l], Ri[best_l], k_init, (double)kmax);

            int dup = 0;
            for (int p = 0; p < row_P[best_l]; ++p) {
                if (fabs(row_k[best_l][p] - k_hat) < 1e-3) { dup = 1; break; }
            }
            if (dup) { blocked[best_l][best_im] = 1; continue; }

            row_k[best_l][row_P[best_l]++] = k_hat;
            solve_row_ls(Ur[best_l], Ui[best_l], row_k[best_l], row_P[best_l], row_hr[best_l], row_hi[best_l], Rr[best_l], Ri[best_l]);

            /* 同延多径 (P_l >= 2) 做 2 轮循环精修，抑制双径相干泄露 */
            if (row_P[best_l] >= 2) {
                for (int cyc = 0; cyc < 2; ++cyc) {
                    for (int q = 0; q < row_P[best_l]; ++q) {
                        double pr_r[N_DOPP], pr_i[N_DOPP];
                        for (int n = 0; n < N_DOPP; ++n) {
                            double ang = 6.2831853071795864769 * row_k[best_l][q] * (double)n / 16.0;
                            double ar = cos(ang) * 0.25, ai = sin(ang) * 0.25;
                            pr_r[n] = Rr[best_l][n] + (ar * row_hr[best_l][q] - ai * row_hi[best_l][q]);
                            pr_i[n] = Ri[best_l][n] + (ar * row_hi[best_l][q] + ai * row_hr[best_l][q]);
                        }
                        row_k[best_l][q] = newton_1d_c(pr_r, pr_i, row_k[best_l][q], (double)kmax);
                        solve_row_ls(Ur[best_l], Ui[best_l], row_k[best_l], row_P[best_l], row_hr[best_l], row_hi[best_l], Rr[best_l], Ri[best_l]);
                    }
                }
            }
            dft16_norm(Rr[best_l], Ri[best_l], Vr[best_l], Vi[best_l]);
            memset(blocked[best_l], 0, sizeof(blocked[best_l]));
            n_acc++;
        }

        /* 换算物理信道复增益 h_i = (ht_i / pilot_amp) * exp(-j*2*pi*k_i*lp/(MN))（严格对齐 est_gridless.m L279！） */
        int tot = 0;
        for (int l = 0; l < N_ROWS; ++l) {
            for (int p = 0; p < row_P[l] && tot < MAX_TAPS; ++p) {
                double ki = row_k[l][p];
                double scale = 1.0 / (double)pilot_amp;
                double ang = -two_pi_MN * ki * (double)lp_idx;
                double cr = cos(ang) * scale, ci = sin(ang) * scale;
                double hr = row_hr[l][p] * cr - row_hi[l][p] * ci;
                double hi = row_hr[l][p] * ci + row_hi[l][p] * cr;
                int oi = f * MAX_TAPS + tot;
                l_out[oi]  = l;
                k_out[oi]  = (float)ki;
                hr_out[oi] = (float)hr;
                hi_out[oi] = (float)hi;
                tot++;
            }
        }
        if (tot == 0) {
            int oi = f * MAX_TAPS;
            l_out[oi] = 0; k_out[oi] = 0.0f; hr_out[oi] = 1e-3f; hi_out[oi] = 0.0f;
            tot = 1;
        }
        P_out[f] = tot;
    }
}
