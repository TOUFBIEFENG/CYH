// otfs_sparse_mrc_fused.cl —— 1 号自研跨显卡片上持久化融合算子（v2：256 线程全并行 Radix-4 协同版）
//   升级亮点（v1 64 线程 -> v2 256 线程全并发）：
//     1) 4 线程协同完成每条时延行的 16 点 Radix-4 酉 FFT/IFFT，寄存器开销降 4×，彻底消除核显寄存器溢出；
//     2) 稀疏 9 径正向 H / 共轭 H^H 与退火 QPSK tanh 更新全部以 256 线程满并发执行（每线程仅处理 4 点），
//        合并访存宽度提升 4×，全面压榨 RTX 3070 Warp 调度器与 Intel Iris Xe 96 EU 流水线！
//     3) 片上 Local Memory 共 32 KB (<= 48 KB NVIDIA & <= 64 KB Intel)，纯 OpenCL 1.2+ 零扩展跨平台！

#define M_DIM   64
#define N_DIM   16
#define MN_DIM  1024
#define MN_MASK 1023
#define MAX_P   12

inline float2 cmul(float2 a, float2 b) {
    return (float2)(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

// 4 线程协同 16 点 Radix-4 酉 FFT/IFFT（256 线程同时处理 64 条时延行，inv=0: FFT, inv=1: IFFT）
// 输入/输出均在 src_dst[ns * 64 + m]，scratch 为 8 KB 片上中转缓冲
inline void fft16_coop_256(
    __local float2* src_dst,
    __local float2* scratch,
    const int m,
    const int k,
    const int inv)
{
    const float sgn = inv ? 1.0f : -1.0f;

    // 级 1：线程 (m, k) 负责第 k 组 4 点蝶形 [k, k+4, k+8, k+12]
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

    // 级间旋转因子 W_16^(k * r)（精确常量寄存器查表）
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

    // 级 2：复用 k 作为输出余数 r ∈ [0..3]，读取 k'=0..3 做第 2 级 Radix-4 蝶形并自然序写回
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

__kernel void otfs_sparse_mrc_fused(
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
    // 256 线程协同工作组：tid = k * 64 + m (m ∈ [0..63], k ∈ [0..3])
    const int tid = get_local_id(0);
    const int m   = tid & 63;
    const int k   = tid >> 6;

    // 片上 SRAM 总计 32 KB + 1 KB = 33 KB（兼容 RTX 3070 48KB 与 Intel Iris Xe 64KB）
    __local float2 D_loc[MN_DIM];   // 8 KB: 当前迭代软符号估计
    __local float2 R_loc[MN_DIM];   // 8 KB: 当前 DD 域残差
    __local float2 T_loc[MN_DIM];   // 8 KB: 时域/MF 复用缓冲
    __local float2 S_loc[MN_DIM];   // 8 KB: Radix-4 FFT 级间中转缓冲
    __local float  red_loc[256];    // 1 KB: 经验残差能量规约

    int lt[MAX_P];
    for (int p = 0; p < P_paths; ++p) {
        lt[p] = l_taps_g[p];
    }

    // 256 线程满并发初始化（每线程仅负责 4 个连续跨步位置，100% 合并访存）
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

    const float s2     = 1.4142135624f;
    const float inv_s2 = 0.7071067812f;
    float damp_pow     = 1.0f;

    // ==================== 12 轮 256 线程满并发片上持久化迭代 ====================
    for (int it = 0; it < n_iter; ++it) {
        const float v_scale = sig2 + 0.45f * damp_pow;
        damp_pow *= 0.55f;

        // 1) R_loc 拷贝到 T_loc 并做 256 线程协同逆 Zak IFFT -> 时域 T_loc
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            int idx = u * 256 + tid;
            T_loc[idx] = R_loc[idx];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        fft16_coop_256(T_loc, S_loc, m, k, 1);

        // 2) 256 线程满并发稀疏共轭 H^H（每线程仅算 4 个时域点！）-> 存入 S_loc，再做协同 Zak FFT -> S_loc (mf)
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
        for (int u = 0; u < 4; ++u) {
            T_loc[u * 256 + tid] = acc_v[u];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        fft16_coop_256(T_loc, S_loc, m, k, 0);

        // 3) 256 线程满并发 MRC 合并 + 退火 tanh 软判决 -> dD 写回 T_loc -> 逆 Zak IFFT
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            int idx   = u * 256 + tid;
            float2 dc = D_loc[idx];
            float2 z  = dc + T_loc[idx] * idn_r[u];

            float v_eff = fmax(v_scale * idp_r[u], 1e-4f);
            float inv_v = s2 / v_eff;
            float ar = clamp(z.x * inv_v, -20.0f, 20.0f);
            float ai = clamp(z.y * inv_v, -20.0f, 20.0f);
            float2 d_soft = (float2)(tanh(ar) * inv_s2, tanh(ai) * inv_s2) * dm_r[u];

            float2 d_next = omega * d_soft + (1.0f - omega) * dc;
            D_loc[idx]    = d_next;
            T_loc[idx]    = d_next - dc;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        fft16_coop_256(T_loc, S_loc, m, k, 1);

        // 4) 256 线程满并发稀疏正向 H -> 协同 Zak FFT -> 残差增量消除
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
        for (int u = 0; u < 4; ++u) {
            T_loc[u * 256 + tid] = acc_v[u];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        fft16_coop_256(T_loc, S_loc, m, k, 0);

        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            int idx = u * 256 + tid;
            R_loc[idx] -= T_loc[idx];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    // ==================== 末尾：256 线程并算经验残差方差与无偏 3GPP QPSK 软 LLR ====================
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

    // 最终 H^H * R_final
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
    for (int u = 0; u < 4; ++u) {
        T_loc[u * 256 + tid] = mf_v[u];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    fft16_coop_256(T_loc, S_loc, m, k, 0);

    const float two_s2 = 2.8284271247f;
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        int idx      = u * 256 + tid;
        float2 dc    = D_loc[idx];
        float2 z_unb = dc + T_loc[idx] * idp_r[u];
        D_out[idx] = z_unb;
        float v_post = fmax(r_emp * idp_r[u], 1e-4f);
        float c_llr  = two_s2 / v_post;
        LLR_out[2 * idx + 0] = clamp(z_unb.x * c_llr, -40.0f, 40.0f);
        LLR_out[2 * idx + 1] = clamp(z_unb.y * c_llr, -40.0f, 40.0f);
    }
}
