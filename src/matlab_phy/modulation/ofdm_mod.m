function s = ofdm_mod(X_tf, Ncp)
%OFDM_MOD OFDM 调制（逐符号循环前缀，酉归一化）
%   s = ofdm_mod(X_tf, Ncp)
%   输入  X_tf : M×N 时频(TF)域符号，行 = 子载波 m，列 = OFDM 符号 ns
%         Ncp  : 每个 OFDM 符号的循环前缀长度（≥ 信道最大时延抽头 l_max），默认 0
%   输出  s    : N*(M+Ncp)×1 时域发送信号
%
%   原理：对每个 OFDM 符号沿子载波维做 M 点酉 IFFT：
%             S = F_M^H * X_tf
%         去 CP 部分满足能量守恒 ||S||_F = ||X_tf||_F（单位功率符号对应单位采样功率）；
%         随后为每一列（每个 OFDM 符号）前置长度 Ncp 的循环前缀并按列展开成整帧信号。

if nargin < 2, Ncp = 0; end
M = size(X_tf, 1);

S = ifft(X_tf, [], 1) * sqrt(M);        % 沿子载波维酉 IFFT
if Ncp > 0
    S_cp = [S(end-Ncp+1:end, :); S];    % 逐符号添加循环前缀：(M+Ncp)×N
else
    S_cp = S;
end
s = S_cp(:);                            % 按列拼接为整帧时域向量
end
