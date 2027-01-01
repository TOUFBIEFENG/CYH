function [d_hat, z_unb, v_post, stats] = det_mrc_sic_llr(Y, H, info, sigma2, n_iter, omega)
%DET_MRC_SIC_LLR 零求逆 DD 域分块软反馈 MRC-SIC 检测器（输出精确后验无偏统计量与有效方差，供 5G NR LDPC 软 LLR 译码）
%   [d_hat, z_unb, v_post, stats] = det_mrc_sic_llr(Y, H, info, sigma2, n_iter, omega)
%
%   输出：
%     d_hat  : K×1 软判决符号估计（与 det_mrc_sic 严格逐比特等价）
%     z_unb  : K×1 收敛后无偏匹配滤波充分统计量 z_k = d_k + (h_k^H r) / ||h_k||^2（无 tanh 饱和截断）
%     v_post : K×1 对应每个符号的后验有效噪声+残余干扰方差（自动计入信道估计失配残差能量）
%     stats  : 耗时与残差统计

if nargin < 5 || isempty(n_iter), n_iter = 12;  end
if nargin < 6 || isempty(omega),  omega  = 0.65; end

t0   = tic;
sig2 = max(sigma2, 1e-12);
y    = Y(:);
pidx = find(info.pilot_mask(:));
didx = find(info.data_mask(:));
K    = numel(didx);
M    = info.M;
N    = info.N;

if ~isempty(pidx)
    y = y - H(:, pidx) * info.pilot_amp;
end
Hd = H(:, didx);

d_pow     = sum(real(Hd).^2 + imag(Hd).^2, 1).';
col_id    = floor((didx - 1) / M) + 1;
blk_cells = cell(N, 1);
Hb_cells  = cell(N, 1);
inv_denom = cell(N, 1);
inv_dpow  = cell(N, 1);
for c = 1:N
    idx = find(col_id == c);
    blk_cells{c} = idx;
    if ~isempty(idx)
        Hb_cells{c}  = Hd(:, idx);
        inv_denom{c} = 1 ./ (d_pow(idx) + sig2);
        inv_dpow{c}  = 1 ./ max(d_pow(idx), 1e-6);
    end
end

d_cur = zeros(K, 1);
r     = y;
s2    = sqrt(2);

for it = 1:n_iter
    v_scale = sig2 + 0.45 * (0.55^(it - 1));
    for c = 1:N
        idx = blk_cells{c};
        if isempty(idx), continue; end
        Hb = Hb_cells{c};
        z  = d_cur(idx) + (Hb' * r) .* inv_denom{c};
        v_eff = max(v_scale .* inv_dpow{c}, 1e-4);
        arg_r = max(min(s2 * real(z) ./ v_eff, 20), -20);
        arg_i = max(min(s2 * imag(z) ./ v_eff, 20), -20);
        d_soft = (tanh(arg_r) + 1j * tanh(arg_i)) / s2;

        d_next = omega * d_soft + (1 - omega) * d_cur(idx);
        dd     = d_next - d_cur(idx);
        d_cur(idx) = d_next;
        r = r - Hb * dd;
    end
end

d_hat = d_cur;

% 收敛后无偏后验充分统计量与经验残差自适应方差（防 CSI 估计失配引起 LDPC 软 LLR 过度自信）
r_emp  = max(sig2, real(r' * r) / numel(r));
z_unb  = zeros(K, 1);
v_post = zeros(K, 1);
for c = 1:N
    idx = blk_cells{c};
    if isempty(idx), continue; end
    Hb = Hb_cells{c};
    z_unb(idx)  = d_cur(idx) + (Hb' * r) .* inv_dpow{c};
    v_post(idx) = max(r_emp .* inv_dpow{c}, 1e-4);
end

if nargout > 3
    stats.n_iter    = n_iter;
    stats.elapsed_s = toc(t0);
    stats.res_norm  = norm(r);
    stats.r_emp     = r_emp;
end
end
