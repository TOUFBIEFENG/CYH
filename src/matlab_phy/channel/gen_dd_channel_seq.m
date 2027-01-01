function [ch_seq, meta] = gen_dd_channel_seq(p, n_frames, mode, opts)
%GEN_DD_CHANNEL_SEQ 多帧高速铁路离散时变 DD 信道生成器（含三阶运动学）
%   [ch_seq, meta] = gen_dd_channel_seq(p, n_frames, mode, opts)
%
%   支持 6 种合成场景，所有时延均量化到整数采样点：
%     1) 'hsr_los'         : 高铁强视距 LOS 掠站 S 型非平稳多普勒 + 多径散射（支持三阶变加速）
%     2) 'eva_seq'         : 采用 EVA 功率时延谱的离散九径 NLOS 模型（支持三阶变加速）
%     3) 'winner_d2a'      : 参考 WINNER II D2a 的离散场景 (K=7 dB, 4簇8抽头)
%     4) 'zhengxi_viaduct' : 受郑西高铁高架桥实测文献启发的离散多径 Rician 模型 (K=4.16 dB, D_min=50 m)
%     5) 'zhengxi_cutting' : 受郑西高铁 U 型路堑实测文献启发的离散多径 Rician 模型 (K=1.5 dB)
%     6) 'hst_sfn'         : 受 3GPP TS 38.104 HST-SFN 启发的合成双站相反多普勒离散模型 (D_s=700 m, D_min=50 m)
%
%   三阶机械运动学公式（支持牵引加速、CR450/磁浮紧急制动与冲击度 Jerk 变加速度）：
%     v(t) = v0 + a0 * t + 0.5 * jerk * t^2
%     x(t) = x0 - (v0 * t + 0.5 * a0 * t^2 + (1/6) * jerk * t^3)
%     ν_LOS(t) = (fc / c) * v(t) * x(t) / sqrt(x(t)^2 + d0^2)
%
%   可选 opts 字段：
%     .dt_samples: 跨帧物理时间步长（单位：采样点，默认 MN+Ncp=1027；CP-OFDM 原生时钟可传 N*(M+Ncp)=1072）
%     .sample_times: 可改传从零开始、严格递增的整数样点时间戳，长度等于 n_frames。
%       此时 meta.L_sym、dt_frame 和 rho_nlos 均按相邻间隔返回 n_frames-1 个值。
%     .a0_ms2    : 初始机械加速度 (m/s^2)，默认 0
%     .jerk_ms3  : 机械变加速度/冲击度 Jerk (m/s^3)，默认 0
%     .K_dB, .d0_m, .x0_m, .Ds_m, .rho_nlos, .dk_rw_std, .scatter_spread

if nargin < 2 || isempty(n_frames), n_frames = 12; end
if nargin < 3 || isempty(mode),     mode = 'hsr_los'; end
if nargin < 4 || isempty(opts),     opts = struct(); end

a0_ms2         = get_opt(opts, 'a0_ms2',         0.0);
jerk_ms3       = get_opt(opts, 'jerk_ms3',       0.0);
rho_nlos       = get_opt(opts, 'rho_nlos',       0.992);
dk_rw_std      = get_opt(opts, 'dk_rw_std',      0.015);
scatter_spread = get_opt(opts, 'scatter_spread', 0.35);

M   = p.M;
N   = p.N;
Ncp = p.Ncp;
MN  = M * N;
L_ref    = MN + Ncp;                             % 参考帧样点数 (OTFS: 1027)
Ts = p.delay_res;
validateattributes(n_frames, {'numeric'}, {'scalar','real','finite','positive','integer'});
validateattributes(rho_nlos, {'numeric'}, {'scalar','real','finite','>=',0,'<=',1});
stamps = get_opt(opts, 'sample_times', []);
if isempty(stamps)
    L_sym = double(get_opt(opts, 'dt_samples', L_ref));
    validateattributes(L_sym, {'double'}, {'scalar','real','finite','positive','integer'});
    dt_frame = L_sym * Ts;
    t_frames = (0:n_frames-1).' * dt_frame;
    step = repmat(L_sym, n_frames-1, 1);
else
    assert(isempty(get_opt(opts, 'dt_samples', [])), 'Specify either sample_times or dt_samples.');
    validateattributes(stamps, {'numeric'}, {'vector','real','finite','integer','numel',n_frames});
    stamps = double(stamps(:));
    L_sym = diff(stamps);
    assert(stamps(1) == 0 && all(L_sym > 0), 'Sample times must start at zero and increase strictly.');
    dt_frame = L_sym * Ts;
    t_frames = stamps * Ts;
    step = L_sym;
end
% 第 m 个时刻从 m-1 传播。首点仅作初始化。相位用梯形积分，复增益采用
% rho(dt) = rho_ref^(dt/dt_ref)，角度漂移与扩散标准差分别按 dt 和 sqrt(dt) 缩放。
ds = [0; step];
scale = ds / L_ref;
rho = rho_nlos .^ scale;
v0_ms = p.v_kmh / 3.6;

% 三阶机械运动学瞬时速度与位移（非负速度保护）
v_vec     = max(v0_ms + a0_ms2 * t_frames + 0.5 * jerk_ms3 * (t_frames.^2), 0);
disp_vec  = v0_ms * t_frames + 0.5 * a0_ms2 * (t_frames.^2) + (1/6) * jerk_ms3 * (t_frames.^3);
k_max_t   = (v_vec * p.fc / p.c) / p.dopp_res;   % 随时间演化的瞬时最大归一化多普勒

ch_seq    = cell(n_frames, 1);
k_los_vec = zeros(n_frames, 1);
x_vec     = zeros(n_frames, 1);

d0_m = get_opt(opts, 'd0_m', []);
x0_m = get_opt(opts, 'x0_m', []);
K_dB = get_opt(opts, 'K_dB', []);
Ds_m = get_opt(opts, 'Ds_m', 700);

switch lower(mode)
    case 'hsr_los'
        if isempty(K_dB), K_dB = 10; end
        if isempty(d0_m), d0_m = 25; end
        P = 4;
        l_taps = (0 : P - 1).';
        K_lin  = 10^(K_dB / 10);
        pow_nlos = exp(-0.5 * (1 : P - 1).');
        pow_nlos = pow_nlos / sum(pow_nlos) * (1 / (K_lin + 1));
        pow      = [K_lin / (K_lin + 1); pow_nlos];

        if isempty(x0_m)
            half_span = 0.5 * disp_vec(end);
            x0_m = half_span + (2 * rand() - 1) * 18;
        end
        theta_sc = 2 * pi * rand(P - 1, 1) - pi;
        dk_rel0  = scatter_spread * min(max(k_max_t(1), 0.1), max(p.k_max, 0.5)) * cos(theta_sc);
        [ch_seq, k_los_vec, x_vec] = build_rician_los_seq( ...
            n_frames, t_frames, disp_vec, k_max_t, x0_m, d0_m, l_taps, pow, dk_rel0, ...
            rho, dk_rw_std, ds, scale, MN, p);

    case 'winner_d2a'
        % WINNER II Deliverable D1.1.2 Scenario D2a LOS (Rural Moving Networks / High-Speed Train)
        % 参考 4 簇 8 抽头：K = 7 dB，离散前延迟 (ns)、功率 (dB) 与到达角 AoA (deg)
        if isempty(K_dB), K_dB = 7.0; end
        if isempty(d0_m), d0_m = 50.0; end
        if isempty(x0_m), x0_m = (2 * rand() - 1) * 120; end

        tau_ns  = [0; 5; 10; 70; 75; 80; 465; 510];
        p_dB    = [0.0; -14.1; -15.8; -13.1; -15.3; -17.1; -23.8; -26.6];
        aoa_deg = [0; 0; 0; -171; -171; -171; 162; -171];
        l_taps  = min(round(tau_ns * 1e-9 / p.delay_res), p.l_max);
        P       = numel(tau_ns);

        K_lin = 10^(K_dB / 10);
        p_sc  = 10.^(p_dB(2:end) / 10);
        p_sc  = p_sc / sum(p_sc) * (1 / (K_lin + 1));
        pow   = [K_lin / (K_lin + 1); p_sc];

        phi0 = 2 * pi * rand();
        h_cur = zeros(P, 1);
        h_cur(1)     = sqrt(pow(1)) * exp(1j * phi0);
        h_cur(2:end) = sqrt(pow(2:end) / 2) .* (randn(P - 1, 1) + 1j * randn(P - 1, 1));
        aoa_rad      = deg2rad(aoa_deg + 3.0 * randn(P, 1));

        k_prev = zeros(P, 1);
        for m = 1:n_frames
            xm = x0_m - disp_vec(m);
            x_vec(m) = xm;
            cos_psi = xm / sqrt(xm^2 + d0_m^2);
            k_los_m = k_max_t(m) * cos_psi;
            k_los_vec(m) = k_los_m;

            k_sc = k_max_t(m) * cos(aoa_rad(2:end));
            k_m  = [k_los_m; k_sc];
            if m > 1
                dphi = 2 * pi * 0.5 * (k_prev + k_m) * (ds(m) / MN);
                h_cur(1) = h_cur(1) * exp(1j * dphi(1));
                innov = sqrt(max(1 - rho(m)^2, 0)) * sqrt(pow(2:end) / 2) .* ...
                        (randn(P - 1, 1) + 1j * randn(P - 1, 1));
                h_cur(2:end) = rho(m) * (h_cur(2:end) .* exp(1j * dphi(2:end))) + innov;
            end
            k_prev = k_m;
            ch_seq{m} = make_ch_struct(P, l_taps, k_m, h_cur, pow, k_los_m, t_frames(m), p);
        end

    case 'zhengxi_viaduct'
        % 受郑西高铁高架桥实测文献启发的离散多径 Rician 模型 (K = 4.16 dB，散射径严格满足 |k_sc| <= k_max(t))
        if isempty(K_dB), K_dB = 4.16; end
        if isempty(d0_m), d0_m = 50.0; end
        if isempty(x0_m), x0_m = (2 * rand() - 1) * 100; end

        tau_ns  = [0; 65; 180; 420; 890];
        p_sc_dB = [-5.0; -8.5; -13.0; -17.5];
        l_taps  = min(round(tau_ns * 1e-9 / p.delay_res), p.l_max);
        P       = numel(tau_ns);

        K_lin = 10^(K_dB / 10);
        p_sc  = 10.^(p_sc_dB / 10);
        p_sc  = p_sc / sum(p_sc) * (1 / (K_lin + 1));
        pow   = [K_lin / (K_lin + 1); p_sc];

        phi0 = 2 * pi * rand();
        h_cur = zeros(P, 1);
        h_cur(1)     = sqrt(pow(1)) * exp(1j * phi0);
        h_cur(2:end) = sqrt(pow(2:end) / 2) .* (randn(P - 1, 1) + 1j * randn(P - 1, 1));
        theta_sc     = 2 * pi * rand(P - 1, 1) - pi;
        theta_drift  = (2 * rand(P - 1, 1) - 1) * 0.008;

        k_prev = zeros(P, 1);
        for m = 1:n_frames
            xm = x0_m - disp_vec(m);
            x_vec(m) = xm;
            cos_psi = xm / sqrt(xm^2 + d0_m^2);
            k_los_m = k_max_t(m) * cos_psi;
            k_los_vec(m) = k_los_m;
            if m > 1, theta_sc = theta_sc + theta_drift * scale(m) + 0.006 * sqrt(scale(m)) * randn(P - 1, 1); end
            k_m = [k_los_m; k_max_t(m) * cos(theta_sc)];
            if m > 1
                dphi = 2 * pi * 0.5 * (k_prev + k_m) * (ds(m) / MN);
                h_cur(1) = h_cur(1) * exp(1j * dphi(1));
                innov = sqrt(max(1 - rho(m)^2, 0)) * sqrt(pow(2:end) / 2) .* ...
                        (randn(P - 1, 1) + 1j * randn(P - 1, 1));
                h_cur(2:end) = rho(m) * (h_cur(2:end) .* exp(1j * dphi(2:end))) + innov;
            end
            k_prev = k_m;
            ch_seq{m} = make_ch_struct(P, l_taps, k_m, h_cur, pow, k_los_m, t_frames(m), p);
        end

    case 'zhengxi_cutting'
        % 受郑西高铁 U 型路堑场景启发的离散模型
        %   假设 K = 1.5 dB，离散前最大时延 1620 ns
        if isempty(K_dB), K_dB = 1.5; end
        if isempty(d0_m), d0_m = 25.0; end
        if isempty(x0_m), x0_m = (2 * rand() - 1) * 60; end

        tau_ns  = [0; 80; 210; 450; 780; 1180; 1620];
        p_sc_dB = [-1.8; -3.2; -5.5; -8.0; -11.2; -14.8];
        l_taps  = min(round(tau_ns * 1e-9 / p.delay_res), p.l_max);
        P       = numel(tau_ns);

        K_lin = 10^(K_dB / 10);
        p_sc  = 10.^(p_sc_dB / 10);
        p_sc  = p_sc / sum(p_sc) * (1 / (K_lin + 1));
        pow   = [K_lin / (K_lin + 1); p_sc];

        phi0 = 2 * pi * rand();
        h_cur = zeros(P, 1);
        h_cur(1)     = sqrt(pow(1)) * exp(1j * phi0);
        h_cur(2:end) = sqrt(pow(2:end) / 2) .* (randn(P - 1, 1) + 1j * randn(P - 1, 1));
        theta_sc     = 2 * pi * rand(P - 1, 1) - pi;
        theta_drift  = (2 * rand(P - 1, 1) - 1) * 0.01;

        k_prev = zeros(P, 1);
        for m = 1:n_frames
            xm = x0_m - disp_vec(m);
            x_vec(m) = xm;
            cos_psi = xm / sqrt(xm^2 + d0_m^2);
            k_los_m = k_max_t(m) * cos_psi;
            k_los_vec(m) = k_los_m;
            if m > 1, theta_sc = theta_sc + theta_drift * scale(m) + 0.008 * sqrt(scale(m)) * randn(P - 1, 1); end
            k_m = [k_los_m; k_max_t(m) * cos(theta_sc)];
            if m > 1
                dphi = 2 * pi * 0.5 * (k_prev + k_m) * (ds(m) / MN);
                h_cur(1) = h_cur(1) * exp(1j * dphi(1));
                innov = sqrt(max(1 - rho(m)^2, 0)) * sqrt(pow(2:end) / 2) .* ...
                        (randn(P - 1, 1) + 1j * randn(P - 1, 1));
                h_cur(2:end) = rho(m) * (h_cur(2:end) .* exp(1j * dphi(2:end))) + innov;
            end
            k_prev = k_m;
            ch_seq{m} = make_ch_struct(P, l_taps, k_m, h_cur, pow, k_los_m, t_frames(m), p);
        end

    case 'hst_sfn'
        % 受 3GPP TS 38.104 / TS 36.104 HST-SFN 启发的合成双站相反多普勒离散模型
        if isempty(d0_m), d0_m = 50.0; end
        if isempty(x0_m), x0_m = (0.15 + 0.70 * rand()) * Ds_m; end

        l_taps = [0; 1; 0; 1; 2; 2];
        P      = numel(l_taps);
        r1_0 = sqrt(x0_m^2 + d0_m^2);
        r2_0 = sqrt((Ds_m - x0_m)^2 + d0_m^2);
        w1 = 1 / (r1_0^2);  w2 = 1 / (r2_0^2);
        p_los_pair = 0.80 * [w1; w2] / (w1 + w2);
        p_sc = 0.20 * [0.45; 0.30; 0.15; 0.10];
        pow  = [p_los_pair; p_sc];

        h_cur = zeros(P, 1);
        h_cur(1:2)   = sqrt(pow(1:2)) .* exp(1j * 2 * pi * rand(2, 1));
        h_cur(3:end) = sqrt(pow(3:end) / 2) .* (randn(P - 2, 1) + 1j * randn(P - 2, 1));
        theta_sc     = 2 * pi * rand(P - 2, 1) - pi;

        k_prev = zeros(P, 1);
        for m = 1:n_frames
            x1 = x0_m - disp_vec(m);
            x2 = x1 - Ds_m;
            x_vec(m) = x1;
            k1 = k_max_t(m) * (x1 / sqrt(x1^2 + d0_m^2));
            k2 = k_max_t(m) * (x2 / sqrt(x2^2 + d0_m^2));
            k_los_vec(m) = k1;
            k_m = [k1; k2; k_max_t(m) * cos(theta_sc)];
            if m > 1
                dphi = 2 * pi * 0.5 * (k_prev + k_m) * (ds(m) / MN);
                h_cur(1:2) = h_cur(1:2) .* exp(1j * dphi(1:2));
                innov = sqrt(max(1 - rho(m)^2, 0)) * sqrt(pow(3:end) / 2) .* ...
                        (randn(P - 2, 1) + 1j * randn(P - 2, 1));
                h_cur(3:end) = rho(m) * (h_cur(3:end) .* exp(1j * dphi(3:end))) + innov;
            end
            k_prev = k_m;
            ch_seq{m} = make_ch_struct(P, l_taps, k_m, h_cur, pow, k1, t_frames(m), p);
        end

    case 'eva_seq'
        % 采用 EVA 功率时延谱的离散九径 NLOS 模型（升级支持三阶机械变加速 v(t)）
        tau_ns = [0 30 150 310 370 710 1090 1730 2510].';
        pdB    = [0 -1.5 -1.4 -3.6 -0.6 -9.1 -7.0 -12.0 -16.9].';
        P      = numel(tau_ns);
        l_taps = round(tau_ns * 1e-9 / p.delay_res);
        assert(max(l_taps) <= p.l_max, 'gen_dd_channel_seq: EVA 最大时延超过 l_max');
        pow = 10.^(pdB / 10);
        pow = pow / sum(pow);

        theta   = 2 * pi * rand(P, 1) - pi;
        th_vel  = (2 * rand(P, 1) - 1) * 0.008;
        h_cur   = sqrt(pow / 2) .* (randn(P, 1) + 1j * randn(P, 1));
        k_prev  = k_max_t(1) * cos(theta);

        for m = 1:n_frames
            if m > 1
                theta = theta + th_vel * scale(m) + 0.006 * sqrt(scale(m)) * randn(P, 1);
            end
            k_cur = k_max_t(m) * cos(theta);
            if m > 1
                dphi  = 2 * pi * 0.5 * (k_prev + k_cur) * (ds(m) / MN);
                innov = sqrt(max(1 - rho(m)^2, 0)) * sqrt(pow / 2) .* ...
                        (randn(P, 1) + 1j * randn(P, 1));
                h_cur = rho(m) * (h_cur .* exp(1j * dphi)) + innov;
            end
            k_prev = k_cur;
            k_los_vec(m) = 0;
            ch_seq{m} = make_ch_struct(P, l_taps, k_cur, h_cur, pow, 0, t_frames(m), p);
        end

    otherwise
        error('gen_dd_channel_seq: 未知模式 %s', mode);
end

meta.mode       = mode;
meta.n_frames   = n_frames;
meta.dt_frame   = dt_frame;
meta.t_frames   = t_frames;
meta.L_sym      = L_sym;
meta.v_kmh      = p.v_kmh;
meta.v_vec_ms   = v_vec;
meta.a0_ms2     = a0_ms2;
meta.jerk_ms3   = jerk_ms3;
meta.k_phys_max = k_max_t(1);
meta.k_los_vec  = k_los_vec;
meta.x_vec      = x_vec;
meta.d0_m       = d0_m;
meta.K_dB       = K_dB;
meta.rho_nlos   = rho_nlos .^ (L_sym / L_ref);
end

%% ==================== 局部辅助函数 ====================
function [ch_seq, k_los_vec, x_vec] = build_rician_los_seq( ...
    n_frames, t_frames, disp_vec, k_max_t, x0_m, d0_m, l_taps, pow, dk_rel, ...
    rho, dk_rw_std, ds, scale, MN, p)

P = numel(l_taps);
ch_seq    = cell(n_frames, 1);
k_los_vec = zeros(n_frames, 1);
x_vec     = zeros(n_frames, 1);

phi_los      = 2 * pi * rand();
h_cur        = zeros(P, 1);
h_cur(1)     = sqrt(pow(1)) * exp(1j * phi_los);
h_cur(2:end) = sqrt(pow(2:end) / 2) .* (randn(P - 1, 1) + 1j * randn(P - 1, 1));
dk_vel       = (2 * rand(P - 1, 1) - 1) * (0.5 * dk_rw_std);
k_prev       = zeros(P, 1);

for m = 1:n_frames
    xm = x0_m - disp_vec(m);
    x_vec(m) = xm;
    cos_psi  = xm / sqrt(xm^2 + d0_m^2);
    k_los_m  = k_max_t(m) * cos_psi;
    k_los_vec(m) = k_los_m;

    if m == 1
        k_m = [k_los_m; k_los_m + dk_rel];
    else
        dk_rel = dk_rel + dk_vel * scale(m) + dk_rw_std * sqrt(scale(m)) * randn(P - 1, 1);
        lim_r  = max(0.85 * p.k_max, 0.5);
        dk_rel = max(min(dk_rel, lim_r), -lim_r);
        k_m    = [k_los_m; k_los_m + dk_rel];
        dphi   = 2 * pi * 0.5 * (k_prev + k_m) * (ds(m) / MN);
        h_cur(1) = h_cur(1) * exp(1j * dphi(1));
        innov = sqrt(max(1 - rho(m)^2, 0)) * sqrt(pow(2:end) / 2) .* ...
                (randn(P - 1, 1) + 1j * randn(P - 1, 1));
        h_cur(2:end) = rho(m) * (h_cur(2:end) .* exp(1j * dphi(2:end))) + innov;
    end
    k_prev = k_m;
    ch_seq{m} = make_ch_struct(P, l_taps, k_m, h_cur, pow, k_los_m, t_frames(m), p);
end
end

function ch = make_ch_struct(P, l_taps, k_m, h_cur, pow, k_los_m, tm, p)
ch = struct();
ch.P       = P;
ch.l       = l_taps;
ch.k       = k_m;
ch.h       = h_cur;
ch.tau     = l_taps * p.delay_res;
ch.nu      = k_m * p.dopp_res;
ch.pow     = pow;
ch.k_los   = k_los_m;
ch.t_frame = tm;
end

function val = get_opt(opts, field, default_val)
if isfield(opts, field) && ~isempty(opts.(field))
    val = opts.(field);
else
    val = default_val;
end
end
