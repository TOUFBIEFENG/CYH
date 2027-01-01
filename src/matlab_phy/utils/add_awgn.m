function r = add_awgn(r, sigma2)
%ADD_AWGN 加复高斯白噪声  w ~ CN(0, sigma2)
%   r = add_awgn(r, sigma2)
%   说明：数据符号平均功率归一化为 1，且 OTFS 变换是酉的，
%         因此时域噪声方差 = DD 域噪声方差 = sigma2，SNR = 1 / sigma2。

r = r + sqrt(sigma2 / 2) * (randn(size(r)) + 1j*randn(size(r)));
end
