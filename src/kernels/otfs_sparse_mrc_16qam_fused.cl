// otfs_sparse_mrc_16qam_fused.cl —— Stage 10: 16QAM 高阶调制片上持久化稀疏 OTFS-MRC + 精确 3GPP 软 LLR 算子
//   沿用 256 线程协同 Radix-4 FFT + 32 KB 片上 SRAM 持久化架构，零矩阵构造 O(P*MN)：
//     1) 精确贝叶斯 PAM-4 MMSE 软符号反馈（对 3GPP TS 38.211 单位功率 16QAM 星座 {±1, ±3}/sqrt(10) 无偏期望）
//     2) 无下溢 log-sum-exp (lse2) 直接在片上输出 4 bit/符号 精确 3GPP Gray 映射软 LLR [b0, b1, b2, b3]！

#define M_DIM   64
#define N_DIM   16
#define MN_DIM  1024
#define MN_MASK 1023
#define MAX_P   12

inline float2 cmul(float2 a, float2 b) {
    return (float2)(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

inline float lse2(float a, float b) {
    float hi = fmax(a, b);
    return hi + log(1.0f + exp(-fabs(a - b)));
}

// 1D PAM-4 精确贝叶斯后验均值 E[x | z, v_eff]（x ∈ {-3,-1,+1,+3}/sqrt(10)，实部/虚部方差 = v_eff/2）
inline float pam4_mmse(float z, float inv_v) {
    const float a0 = -0.94868330f;  // -3/sqrt(10)
    const float a1 = -0.31622777f;  // -1/sqrt(10)
    const float a2 =  0.31622777f;  // +1/sqrt(10)
    const float a3 =  0.94868330f;  // +3/sqrt(10)
    float d0 = z - a0, d1 = z - a1, d2 = z - a2, d3 = z - a3;
    float e0 = -(d0 * d0) * inv_v;
    float e1 = -(d1 * d1) * inv_v;
    float e2 = -(d2 * d2) * inv_v;
    float e3 = -(d3 * d3) * inv_v;
    float em = fmax(fmax(e0, e1), fmax(e2, e3));
    float w0 = exp(e0 - em);
    float w1 = exp(e1 - em);
    float w2 = exp(e2 - em);
    float w3 = exp(e3 - em);
    return (a0 * w0 + a1 * w1 + a2 * w2 + a3 * w3) / (w0 + w1 + w2 + w3);
}

inline void fft16_coop_256(
    __local float2* src_dst,
    __local float2* scratch,
    const int m,
    const int k,
    const int inv)
{
    const float sgn = inv ? 1.0f : -1.0f;
    float2 x0 = src_dst[(k + 0)  * M_DIM + m];
    float2 x1 = src_dst[(k + 4)  * M_DIM + m];
    float2 x2 = src_dst[(k + 8)  * M_DIM + m];
    float2 x3 = src_dst[(k + 12) * M_DIM + m];

    float2 a0  = x0 + x2;
    float2 a1  = x0 - x2;
    float2 a2  = x1 + x3;
    float2 d13 = x1 - x3;
    float2 a3  = (float2)(-sgn * d13.y, sgn * d13.x);

    float2 r0 = a0 + a2;
    float2 r1 = a1 + a3;
    float2 r2 = a0 - a2;
    float2 r3 = a1 - a3;

    const float c1 = 0.9238795325f;
    const float s1 = 0.3826834324f;
    const float c2 = 0.7071067812f;
    if (k == 1) {
        r1 = cmul(r1, (float2)( c1, sgn * s1));
        r2 = cmul(r2, (float2)( c2, sgn * c2));
        r3 = cmul(r3, (float2)( s1, sgn * c1));
    } else if (k == 2) {
        r1 = cmul(r1, (float2)( c2, sgn * c2));
        r2 = (float2)(-sgn * r2.y, sgn * r2.x);
        r3 = cmul(r3, (float2)(-c2, sgn * c2));
    } else if (k == 3) {
        r1 = cmul(r1, (float2)( s1, sgn * c1));
        r2 = cmul(r2, (float2)(-c2, sgn * c2));
        r3 = cmul(r3, (float2)(-c1, -sgn * s1));
    }

    scratch[(4 * k + 0) * M_DIM + m] = r0;
    scratch[(4 * k + 1) * M_DIM + m] = r1;
    scratch[(4 * k + 2) * M_DIM + m] = r2;
    scratch[(4 * k + 3) * M_DIM + m] = r3;
    barrier(CLK_LOCAL_MEM_FENCE);

    float2 y0 = scratch[(0  + k) * M_DIM + m];
    float2 y1 = scratch[(4  + k) * M_DIM + m];
    float2 y2 = scratch[(8  + k) * M_DIM + m];
    float2 y3 = scratch[(12 + k) * M_DIM + m];

    float2 b0   = y0 + y2;
    float2 b1   = y0 - y2;
    float2 b2   = y1 + y3;
    float2 bd13 = y1 - y3;
    float2 b3   = (float2)(-sgn * bd13.y, sgn * bd13.x);

    src_dst[(k + 0)  * M_DIM + m] = 0.25f * (b0 + b2);
    src_dst[(k + 4)  * M_DIM + m] = 0.25f * (b1 + b3);
    src_dst[(k + 8)  * M_DIM + m] = 0.25f * (b0 - b2);
    src_dst[(k + 12) * M_DIM + m] = 0.25f * (b1 - b3);
    barrier(CLK_LOCAL_MEM_FENCE);
}

__kernel void otfs_sparse_mrc_16qam_fused(
    __global const float2* restrict Y_in,
    __global const float*  restrict data_mask,
    __global const float*  restrict inv_denom,
    __global const float*  restrict inv_dpow,
    __global const int*    restrict l_taps_g,
    __global const float2* restrict ph_mat,
    __global const float2* restrict ph_adj,
    __global float2*       restrict D_out,
    __global float*        restrict LLR_out,
    const int   P_paths,
    const int   n_iter,
    const float sig2,
    const float omega)
{
    const int tid = get_local_id(0);
    const int m   = tid & 63;
    const int k   = tid >> 6;

    __local float2 D_loc[MN_DIM];
    __local float2 R_loc[MN_DIM];
    __local float2 T_loc[MN_DIM];
    __local float2 S_loc[MN_DIM];
    __local float  red_loc[256];

    int lt[MAX_P];
    for (int p = 0; p < P_paths; ++p) lt[p] = l_taps_g[p];

    float dm_r[4], idn_r[4], idp_r[4];
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        int idx = u * 256 + tid;
        D_loc[idx] = (float2)(0.0f, 0.0f);
        R_loc[idx] = Y_in[idx];
        dm_r[u]    = data_mask[idx];
        idn_r[u]   = inv_denom[idx];
        idp_r[u]   = inv_dpow[idx];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float damp_pow = 1.0f;
    for (int it = 0; it < n_iter; ++it) {
        // 16QAM 更平滑的退火方差，避免高阶星座早期错判锁定
        const float v_scale = sig2 + 0.50f * damp_pow;
        damp_pow *= 0.65f;

        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            int idx = u * 256 + tid;
            T_loc[idx] = R_loc[idx];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        fft16_coop_256(T_loc, S_loc, m, k, 1);

        float2 acc_v[4];
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            int n = u * 256 + tid;
            float2 acc = (float2)(0.0f, 0.0f);
            for (int p = 0; p < P_paths; ++p) {
                int src = (n + lt[p]) & MN_MASK;
                acc += cmul(ph_adj[p * MN_DIM + n], T_loc[src]);
            }
            acc_v[u] = acc;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        #pragma unroll
        for (int u = 0; u < 4; ++u) T_loc[u * 256 + tid] = acc_v[u];
        barrier(CLK_LOCAL_MEM_FENCE);
        fft16_coop_256(T_loc, S_loc, m, k, 0);

        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            int idx   = u * 256 + tid;
            float2 dc = D_loc[idx];
            float2 z  = dc + T_loc[idx] * idn_r[u];
            float inv_v = 1.0f / fmax(v_scale * idp_r[u], 1e-4f);
            float2 d_soft = (float2)(pam4_mmse(z.x, inv_v), pam4_mmse(z.y, inv_v)) * dm_r[u];
            float2 d_next = omega * d_soft + (1.0f - omega) * dc;
            D_loc[idx]    = d_next;
            T_loc[idx]    = d_next - dc;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        fft16_coop_256(T_loc, S_loc, m, k, 1);

        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            int n = u * 256 + tid;
            float2 acc = (float2)(0.0f, 0.0f);
            for (int p = 0; p < P_paths; ++p) {
                int src = (n - lt[p]) & MN_MASK;
                acc += cmul(ph_mat[p * MN_DIM + n], T_loc[src]);
            }
            acc_v[u] = acc;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        #pragma unroll
        for (int u = 0; u < 4; ++u) T_loc[u * 256 + tid] = acc_v[u];
        barrier(CLK_LOCAL_MEM_FENCE);
        fft16_coop_256(T_loc, S_loc, m, k, 0);

        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            int idx = u * 256 + tid;
            R_loc[idx] -= T_loc[idx];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    // 末尾：规约经验残差方差并计算无偏后验 3GPP TS 38.211 16QAM 4-bit 精确软 LLR
    float e_part = 0.0f;
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        int idx   = u * 256 + tid;
        float2 rv = R_loc[idx];
        T_loc[idx] = rv;
        e_part += rv.x * rv.x + rv.y * rv.y;
    }
    red_loc[tid] = e_part;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) red_loc[tid] += red_loc[tid + stride];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float r_emp = fmax(sig2, red_loc[0] * (1.0f / 1024.0f));

    fft16_coop_256(T_loc, S_loc, m, k, 1);
    float2 mf_v[4];
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        int n = u * 256 + tid;
        float2 acc = (float2)(0.0f, 0.0f);
        for (int p = 0; p < P_paths; ++p) {
            int src = (n + lt[p]) & MN_MASK;
            acc += cmul(ph_adj[p * MN_DIM + n], T_loc[src]);
        }
        mf_v[u] = acc;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    #pragma unroll
    for (int u = 0; u < 4; ++u) T_loc[u * 256 + tid] = mf_v[u];
    barrier(CLK_LOCAL_MEM_FENCE);
    fft16_coop_256(T_loc, S_loc, m, k, 0);

    const float a0 = -0.94868330f, a1 = -0.31622777f, a2 = 0.31622777f, a3 = 0.94868330f;
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        int idx      = u * 256 + tid;
        float2 dc    = D_loc[idx];
        float2 z_unb = dc + T_loc[idx] * idp_r[u];
        D_out[idx] = z_unb;
        float inv_v  = 1.0f / fmax(r_emp * idp_r[u], 1e-4f);

        // 3GPP TS 38.211 16QAM: b0(I-sign), b1(Q-sign), b2(I-mag: 0=inner ±1, 1=outer ±3), b3(Q-mag)
        float er0 = -((z_unb.x - a0) * (z_unb.x - a0)) * inv_v;
        float er1 = -((z_unb.x - a1) * (z_unb.x - a1)) * inv_v;
        float er2 = -((z_unb.x - a2) * (z_unb.x - a2)) * inv_v;
        float er3 = -((z_unb.x - a3) * (z_unb.x - a3)) * inv_v;

        float ei0 = -((z_unb.y - a0) * (z_unb.y - a0)) * inv_v;
        float ei1 = -((z_unb.y - a1) * (z_unb.y - a1)) * inv_v;
        float ei2 = -((z_unb.y - a2) * (z_unb.y - a2)) * inv_v;
        float ei3 = -((z_unb.y - a3) * (z_unb.y - a3)) * inv_v;

        LLR_out[4 * idx + 0] = clamp(lse2(er2, er3) - lse2(er0, er1), -60.0f, 60.0f);
        LLR_out[4 * idx + 1] = clamp(lse2(ei2, ei3) - lse2(ei0, ei1), -60.0f, 60.0f);
        LLR_out[4 * idx + 2] = clamp(lse2(er1, er2) - lse2(er0, er3), -60.0f, 60.0f);
        LLR_out[4 * idx + 3] = clamp(lse2(ei1, ei2) - lse2(ei0, ei3), -60.0f, 60.0f);
    }
}
