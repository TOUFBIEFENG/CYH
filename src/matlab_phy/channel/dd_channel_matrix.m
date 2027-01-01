function H = dd_channel_matrix(ch, M, N)
%DD_CHANNEL_MATRIX 构造 DD 域等效信道矩阵：vec(Y) = H · vec(X)
%   H = dd_channel_matrix(ch, M, N)      返回 MN×MN 复矩阵
%
%   时域（整帧 CP，CP 去除后等效为循环）：
%       H_t = Σ_i h_i · e^{-j2π k_i l_i/(MN)} · Δ^{k_i} · Π^{l_i}
%       Π   : MN×MN 循环移位（置换）矩阵
%       Δ   : diag(e^{j2π n/(MN)}), n = 0..MN-1
%   DD 域（矩形脉冲 OTFS）：
%       H = (F_N ⊗ I_M) · H_t · (F_N^H ⊗ I_M)
%   vec 按列优先，第 (l,k) 个元素下标为 l + M·k（0 起算）
%
%   该矩阵用于：MMSE 检测、OMP 字典构造、以及验证 apply_channel 的正确性。

MN = M * N;
n  = (0:MN-1).';
Ht = sparse(MN, MN);
for i = 1:ch.P
    Pi_l  = sparse(mod(n + ch.l(i), MN) + 1, n + 1, 1, MN, MN);   % Π^l：s[n-l]
    Delta = spdiags(exp(1j*2*pi*ch.k(i)*n/MN), 0, MN, MN);
    Ht = Ht + ch.h(i) * exp(-1j*2*pi*ch.k(i)*ch.l(i)/MN) * Delta * Pi_l;
end

FN = exp(-1j*2*pi*(0:N-1).'*(0:N-1)/N) / sqrt(N);   % 酉 DFT 矩阵
A  = kron(FN, speye(M));
H  = full(A * Ht * A');
end
