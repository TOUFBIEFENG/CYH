function Y_tf = ofdm_demod(r, M, N, Ncp)
%OFDM_DEMOD OFDM 解调（ofdm_mod 的逆过程，逐符号去 CP + 酉 FFT）
%   Y_tf = ofdm_demod(r, M, N, Ncp)
%   输入  r    : N*(M+Ncp)×1 接收时域信号
%         M, N : 子载波数 / 每帧 OFDM 符号数
%         Ncp  : 每个 OFDM 符号的循环前缀长度，默认 0
%   输出  Y_tf : M×N 时频(TF)域接收符号
%
%   原理：将整帧信号按 (M+Ncp)×N 分块，逐符号去除前 Ncp 个样点后，
%         沿子载波维做 M 点酉 FFT：Y_tf = F_M * R 。

if nargin < 4, Ncp = 0; end

r = r(:);
L = N * (M + Ncp);
assert(numel(r) >= L, 'ofdm_demod: 输入信号长度 %d 小于 N*(M+Ncp)=%d', numel(r), L);

R_cp = reshape(r(1:L), M + Ncp, N);
R    = R_cp(Ncp+1 : Ncp+M, :);          % 逐符号去循环前缀
Y_tf = fft(R, [], 1) / sqrt(M);         % 沿子载波维酉 FFT
end
