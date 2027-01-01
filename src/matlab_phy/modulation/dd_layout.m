function info = dd_layout(p)
%DD_LAYOUT 生成 DD 网格资源分配：嵌入式导频 + 保护带 + 数据
%   info = dd_layout(p)        p 来自 sys_params()
%
%   方案：Raviteja, Phan, Hong, Viterbo, IEEE TVT 2019
%   导频位于 (lp, kp)。信道时延 l_i ∈ [0, l_max]，多普勒 k_i ∈ [-k_max, k_max]，
%   导频经信道后落在  l ∈ [lp, lp+l_max]，k ∈ [kp-k_max, kp+k_max]（估计区域）。
%   为保证估计区域不受数据干扰，保护带（不放数据）取：
%     整数多普勒：l ∈ [lp-l_max, lp+l_max]，k ∈ [kp-2k_max, kp+2k_max]
%     分数多普勒：l ∈ [lp-l_max, lp+l_max]，k 取整个多普勒轴（多普勒泄露会扩散到所有 k）
%
%   输出 info 字段（下标均为 MATLAB 的 1 起算，lp/kp 另给 0 起算值）：
%     .M .N            网格尺寸
%     .lp .kp          导频位置（0 起算，对应论文公式）
%     .pilot_amp       导频幅度
%     .pilot_mask      M×N 逻辑矩阵，导频位置
%     .guard_mask      M×N 逻辑矩阵，保护带（含导频）
%     .data_mask       M×N 逻辑矩阵，数据位置
%     .est_mask        M×N 逻辑矩阵，接收端信道估计区域
%     .n_data          数据符号个数

M = p.M;  N = p.N;
lp = p.lp;  kp = p.kp;
lmax = p.l_max;  kmax = p.k_max;

% 检查导频与保护带是否放得下
assert(lp - lmax >= 0 && lp + lmax <= M-1, 'dd_layout: 时延维保护带超出网格');
if ~p.frac_doppler
    assert(4*kmax + 1 <= N, 'dd_layout: 多普勒维保护带超出网格，请增大 N 或降低速度');
end

% 保护带（时延方向不循环，多普勒方向循环）
l_idx = (lp - lmax) : (lp + lmax);
if p.frac_doppler
    k_idx = 0 : N-1;
else
    k_idx = mod((kp - 2*kmax) : (kp + 2*kmax), N);
end
guard = false(M, N);
guard(l_idx + 1, k_idx + 1) = true;

% 导频
pilot = false(M, N);
pilot(lp + 1, kp + 1) = true;

% 估计区域（分数多普勒时泄露遍布整个多普勒轴，估计区域也取整个多普勒轴）
est = false(M, N);
if p.frac_doppler
    est((lp : lp + lmax) + 1, :) = true;
else
    est((lp : lp + lmax) + 1, mod((kp - kmax) : (kp + kmax), N) + 1) = true;
end

info.M = M;  info.N = N;
info.lp = lp;  info.kp = kp;
info.pilot_amp  = sqrt(10^(p.pilot_dB / 10));
info.pilot_mask = pilot;
info.guard_mask = guard;
info.data_mask  = ~guard;
info.est_mask   = est;
info.n_data     = nnz(~guard);
end
