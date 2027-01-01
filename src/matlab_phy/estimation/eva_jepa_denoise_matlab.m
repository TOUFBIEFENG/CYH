function u_hat = eva_jepa_denoise_matlab(x_in, W)
%EVA_JEPA_DENOISE_MATLAB 纯原生 MATLAB 2D 时空慢时间抗噪前向推理器（零工具箱依赖，parfor 安全）
%   u_hat = eva_jepa_denoise_matlab(x_in, W)
%   输入：
%     x_in : 4×5×16 实数张量 [Re(U), Im(U), log_sig_norm, valid_mask]
%     W    : models.py 无损导出的权重结构体
%   输出：
%     u_hat: 2×16 实数去噪慢时间向量 [Re(u_hat); Im(u_hat)]

x = double(x_in);   % 4×5×16
f = gelu_ex(conv2d_same(x, double(W.stem_w), double(W.stem_b)));

f = res2d_blk(f, double(W.b0_c1_w), double(W.b0_c1_b), double(W.b0_g1_w), double(W.b0_g1_b), ...
                 double(W.b0_c2_w), double(W.b0_c2_b), double(W.b0_g2_w), double(W.b0_g2_b));
f = res2d_blk(f, double(W.b1_c1_w), double(W.b1_c1_b), double(W.b1_g1_w), double(W.b1_g1_b), ...
                 double(W.b1_c2_w), double(W.b1_c2_b), double(W.b1_g2_w), double(W.b1_g2_b));
f = res2d_blk(f, double(W.b2_c1_w), double(W.b2_c1_b), double(W.b2_g1_w), double(W.b2_g1_b), ...
                 double(W.b2_c2_w), double(W.b2_c2_b), double(W.b2_g2_w), double(W.b2_g2_b));

% 全局动力学表征 H (128×1)
c = gelu_ex(conv2d_1x1(f, double(W.comp_w), double(W.comp_b)));  % 16×5×16
% PyTorch flatten(1) 按 (c, w, n) 行优先（n 最快，w 次之，c 最慢）-> permute([3 2 1]) 展平！
c_flat = reshape(permute(c, [3 2 1]), [], 1);
h = double(W.fch_w) * c_flat + double(W.fch_b(:));

% 物理门控残差解码头
f_cur = squeeze(f(:, 5, :));                 % 64×16（当前第 5 帧）
h_loc = gelu_ex(double(W.hloc_w) * h + double(W.hloc_b(:)));  % 32×1
cat_f = [f_cur; repmat(h_loc, 1, size(f_cur, 2))];            % 96×16

d1    = gelu_ex(double(W.dec1_w) * cat_f + double(W.dec1_b(:)));
delta = double(W.dec2_w) * d1 + double(W.dec2_b(:));          % 2×16

lsig  = x(3, 5, 1);
gate  = 1 / (1 + exp(-(double(W.gate_w) * lsig + double(W.gate_b))));
u_cur = squeeze(x(1:2, 5, :));                                % 2×16
u_hat = u_cur + gate * delta;
end

%% ---------- 局部精确 2D 算子（与 PyTorch 一致 <1e-5） ----------
function y = gelu_ex(x)
y = 0.5 * x .* (1 + erf(x / sqrt(2)));
end

function y = groupnorm_2d(x, gamma, beta, ng)
% x: C×H×W
[C, H, W] = size(x);
cg = C / ng;
xr = reshape(x, cg, ng, H, W);
mu = mean(xr, [1 3 4]);
v  = mean((xr - mu).^2, [1 3 4]);
yn = (xr - mu) ./ sqrt(v + 1e-5);
y  = reshape(yn, C, H, W) .* reshape(gamma, C, 1, 1) + reshape(beta, C, 1, 1);
end

function y = conv2d_same(x, W_mat, b)
% x: C_in×H×W, W_mat: C_out × (C_in*3*3) 按 PyTorch (c, kh, kw) 行优先展平
[C_in, H, W] = size(x);
C_out = size(W_mat, 1);
xp = zeros(C_in, H + 2, W + 2);
xp(:, 2:H+1, 2:W+1) = x;

cols = zeros(C_in * 9, H * W);
row  = 0;
for c = 1:C_in
    for kh = 1:3
        for kw = 1:3
            row = row + 1;
            patch = squeeze(xp(c, kh : kh + H - 1, kw : kw + W - 1));
            % 注意 H×W 展平顺序与后面 reshape 一致即可（按列优先无须转置）
            cols(row, :) = patch(:).';
        end
    end
end
Y2 = W_mat * cols + b(:);
y  = reshape(Y2, C_out, H, W);
end

function y = conv2d_1x1(x, W_mat, b)
[C_in, H, W] = size(x);
C_out = size(W_mat, 1);
X2 = reshape(x, C_in, H * W);
Y2 = W_mat * X2 + b(:);
y  = reshape(Y2, C_out, H, W);
end

function out = res2d_blk(x, c1w, c1b, g1w, g1b, c2w, c2b, g2w, g2b)
h = conv2d_same(x, c1w, c1b);
h = groupnorm_2d(h, g1w, g1b, 8);
h = gelu_ex(h);
h = conv2d_same(h, c2w, c2b);
h = groupnorm_2d(h, g2w, g2b, 8);
out = gelu_ex(x + h);
end
