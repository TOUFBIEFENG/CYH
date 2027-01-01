function Y = otfs_demod(r, M, N, Ncp)
%OTFS_DEMOD OTFS 解调（otfs_mod 的逆过程）
%   Y = otfs_demod(r, M, N, Ncp)
%   输入  r   : (M*N+Ncp)×1 接收时域信号
%         M,N : 时延维 / 多普勒维格点数
%         Ncp : 整帧循环前缀长度，默认 0
%   输出  Y   : M×N 时延-多普勒域接收符号
%
%   原理：Wigner 变换 + SFFT（矩形脉冲）可化简为
%         去 CP 后按列重排，再沿多普勒维做 N 点 FFT（Zak 变换）：
%             Y = R * F_N

if nargin < 4, Ncp = 0; end

r = r(:);
r = r(Ncp+1 : Ncp+M*N);         % 去循环前缀
R = reshape(r, M, N);           % 还原成 M×N 时域块
Y = fft(R, [], 2) / sqrt(N);    % 沿多普勒维 FFT（酉归一化）
end
