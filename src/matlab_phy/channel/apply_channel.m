function r = apply_channel(s_cp, ch, M, N, Ncp)
%APPLY_CHANNEL 让时域信号通过多径时变信道（不含噪声）
%   r = apply_channel(s_cp, ch, M, N, Ncp)
%   s_cp : 带整帧 CP 的发送信号，长度 M*N+Ncp
%   ch   : gen_dd_channel 的输出
%
%   离散时间输入输出关系（n 为去 CP 后的时间索引）：
%       r[n] = Σ_i h_i · exp(j2π k_i (n - l_i) / (MN)) · s[n - l_i]
%   时延用线性移位实现（真实传播过程），由 CP 吸收；k_i 可以是分数。

assert(max(ch.l) <= Ncp, 'apply_channel: 最大时延抽头 %d 超过 CP 长度 %d', max(ch.l), Ncp);

s_cp = s_cp(:);
L = numel(s_cp);
n = (0:L-1).' - Ncp;
r = zeros(L, 1);
for i = 1:ch.P
    li = ch.l(i);
    s_del = [zeros(li, 1); s_cp(1:L-li)];
    r = r + ch.h(i) * exp(1j*2*pi*ch.k(i)*(n - li)/(M*N)) .* s_del;
end
end
