function s = otfs_mod(X, Ncp)
%OTFS_MOD OTFS 调制（矩形脉冲，整帧循环前缀）
%   s = otfs_mod(X, Ncp)
%   输入  X   : M×N 时延-多普勒(DD)域符号，行 = 时延 l，列 = 多普勒 k
%         Ncp : 整帧循环前缀长度（≥ 信道最大时延抽头 l_max），默认 0
%   输出  s   : (M*N+Ncp)×1 时域发送信号
%
%   原理：ISFFT + Heisenberg 变换（矩形脉冲）可化简为
%         沿多普勒维做 N 点 IFFT（逆 Zak 变换）：
%             S = X * F_N^H ，  s = vec(S)
%         使用归一化（酉）变换，保证 ||s|| = ||X||_F 。

if nargin < 2, Ncp = 0; end
N = size(X, 2);

S = ifft(X, [], 2) * sqrt(N);   % 沿多普勒维 IFFT（酉归一化）
s = S(:);                       % 按列展开：每列是一个长度为 M 的时域块
s = [s(end-Ncp+1:end); s];      % 加整帧循环前缀
end
