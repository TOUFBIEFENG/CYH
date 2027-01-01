function ch = gen_dd_channel(p)
%GEN_DD_CHANNEL 生成一次多径时延-多普勒信道实现
%   ch = gen_dd_channel(p)        p 来自 sys_params()
%
%   信道模型（时延-多普勒扩展函数）：
%       h(τ, ν) = Σ_i h_i δ(τ - τ_i) δ(ν - ν_i)
%   离散化：τ_i = l_i / (MΔf)，ν_i = k_i / (NT)
%       l_i 取整数（时延分辨率 1/(MΔf) 足够细，通常忽略分数时延）
%       k_i 整数多普勒（p.frac_doppler=false）或分数多普勒（true）
%
%   时延与功率：
%     'simple' : 从 0..l_max 中不重复地取 P 个时延抽头，功率按指数衰减
%     'eva'    : 3GPP EVA（TS 36.104 附录 B），9 径，时延量化到最近的抽头
%   多普勒：Jakes 模型  ν_i = ν_max cos(θ_i)，θ_i ~ U[-π, π]
%   增益：  h_i ~ CN(0, σ_i^2)，Σ σ_i^2 = 1
%
%   输出 ch 字段：
%     .P     路径数
%     .l     P×1 时延抽头（整数）
%     .k     P×1 多普勒抽头（整数或实数）
%     .h     P×1 复增益
%     .tau   P×1 物理时延 (s)
%     .nu    P×1 物理多普勒 (Hz)
%     .pow   P×1 平均功率（归一化后）

switch lower(p.channel_model)
    case 'simple'
        P = p.P;
        assert(P <= p.l_max + 1, 'gen_dd_channel: simple 模型要求 P <= l_max+1');
        l = sort(randperm(p.l_max + 1, P) - 1).';
        pow = exp(-0.5 * l);                      % 指数衰减时延功率谱
    case 'eva'
        tau_ns = [0 30 150 310 370 710 1090 1730 2510].';
        pdB    = [0 -1.5 -1.4 -3.6 -0.6 -9.1 -7.0 -12.0 -16.9].';
        P   = numel(tau_ns);
        l   = round(tau_ns * 1e-9 / p.delay_res);
        pow = 10.^(pdB / 10);
        assert(max(l) <= p.l_max, 'gen_dd_channel: EVA 最大时延抽头超过 l_max');
    otherwise
        error('gen_dd_channel: 未知信道模型 %s', p.channel_model);
end
pow = pow / sum(pow);

theta = 2*pi*rand(P, 1) - pi;
nu    = p.nu_max * cos(theta);                    % Jakes 多普勒 (Hz)
k     = nu / p.dopp_res;                          % 以多普勒分辨率为单位
if ~p.frac_doppler
    k  = round(k);
    nu = k * p.dopp_res;
end

ch.P   = P;
ch.l   = l;
ch.k   = k;
ch.h   = sqrt(pow / 2) .* (randn(P, 1) + 1j*randn(P, 1));
ch.tau = l * p.delay_res;
ch.nu  = nu;
ch.pow = pow;
end
