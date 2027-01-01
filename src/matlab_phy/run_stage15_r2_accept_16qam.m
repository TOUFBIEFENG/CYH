function run_stage15_r2_accept_16qam()
% Stage 15. Eight fixed arms on paired trajectories. Diagnostics are reported separately.
% CRC controls early stopping. Delivered additionally requires exact payload equality.
% Only the preflight uses a dense OTFS reference. Training uses FP32 tensors,
% neural deployment uses FP16 CUDA Graphs, MRC uses FP32 OpenCL.

t_all0 = tic;
root   = fileparts(fileparts(fileparts(mfilename('fullpath'))));
addpath(fullfile(root, 'src', 'matlab_phy', 'utils'), fullfile(root, 'src', 'matlab_phy', 'modulation'), ...
        fullfile(root, 'src', 'matlab_phy', 'channel'), fullfile(root, 'src', 'matlab_phy', 'estimation'), ...
        fullfile(root, 'src', 'matlab_phy', 'detection'));
outDir = fullfile(root, 'work', 'matlab_validation');
if ~exist(outDir, 'dir'), mkdir(outDir); end
pyExe  = fullfile(root, '.venv', 'Scripts', 'python.exe');
if ~isempty(getenv('STAGE15_PYTHON')), pyExe = getenv('STAGE15_PYTHON'); end
assert(isfile(pyExe) && exist('nrLDPCDecode','file') ~= 0, 'Check Python and 5G Toolbox');
gpuPy = start_worker_loc(pyExe, fullfile(root,'src','kernels','stage15_gpu_worker.py'), outDir);
cleanWorker = onCleanup(@() stop_worker_loc(gpuPy)); %#ok<NASGU>

%% =========================================================================
%  0. 固定系统参数与 S15-1 严格前置自检（连续时钟、无冲突调度、无矩阵恒等式）
%% =========================================================================
K_info   = 1760;
crc_poly = '16';
bgn      = 2;
ldpc_it  = 25;
rv_seq   = [0, 2, 3, 1];
max_tx   = numel(rv_seq);

p_ref     = sys_params('frac_doppler', true, 'pilot_dB', 10);
M = p_ref.M;  N = p_ref.N;  Ncp = p_ref.Ncp;  MN = M * N;
Fs_Hz     = M * 15e3;                                  % 960 kHz
L_otfs_s  = MN + Ncp;                                  % 1027 samples
L_ofdm_s  = N * (M + Ncp);                             % 1072 samples
T_otfs_ms = L_otfs_s / Fs_Hz * 1e3;                    % 1.0697917 ms
T_ofdm_ms = L_ofdm_s / Fs_Hz * 1e3;                    % 1.1166667 ms
Tsym_ofdm = (M + Ncp) / Fs_Hz;                         % 67 / 960000 s
D_otfs_ms = 4.0 * T_otfs_ms;                           % 4.2791667 ms
D_ofdm_ms = 4.0 * T_ofdm_ms;                           % 4.4666667 ms

info_ref = dd_layout(p_ref);
didx     = find(info_ref.data_mask(:));
pidx     = find(info_ref.pilot_mask(:));
E_otfs   = info_ref.n_data * 4;                        % 3648
R_otfs   = K_info / E_otfs;
n_l      = p_ref.l_max + 1;
rows     = (info_ref.lp : info_ref.lp + p_ref.l_max) + 1;
derot    = exp(-1j * 2 * pi * info_ref.kp * (0:N-1) / N);
xp       = info_ref.pilot_amp;
kmax_fix = 2;                                          % 全 6 场景统一固定多普勒搜索窗 |k|<=2（无逐帧车速输入！）

dmrs_rows   = 1:2:M;
cols_pub2   = [3, 12];
cols_4uni   = [2, 6, 10, 14];
cols_4nonu  = [2, 5, 11, 14];                          % 二审同开销 12.5% 非均匀 4 列反例布局

mask_pub2  = false(M, N); mask_pub2(dmrs_rows, cols_pub2)  = true; data_pub2  = ~mask_pub2;  E_pub2  = nnz(data_pub2)  * 4; R_pub2  = K_info / E_pub2;
mask_4uni  = false(M, N); mask_4uni(dmrs_rows, cols_4uni)  = true; data_4uni  = ~mask_4uni;  E_4uni  = nnz(data_4uni)  * 4; R_4uni  = K_info / E_4uni;
mask_4nonu = false(M, N); mask_4nonu(dmrs_rows, cols_4nonu) = true; data_4nonu = ~mask_4nonu; E_4nonu = nnz(data_4nonu) * 4; R_4nonu = K_info / E_4nonu;

% S15-1a: 无冲突 4 进程双射调度表（16 TB × 4 轮精确占用 64 个互异物理帧 5..68）
W_win = 5; n_pre = W_win - 1;
N_FPT = 16;
L_traj_tot = n_pre + N_FPT * max_tx;                   % 68
slot_mat = zeros(N_FPT, max_tx);
for k = 1:N_FPT
    bat  = floor((k - 1) / 4);
    proc = mod(k - 1, 4);
    t0   = n_pre + bat * 16 + proc + 1;
    for r = 1:max_tx
        slot_mat(k, r) = t0 + 4 * (r - 1);
    end
end
assert(numel(unique(slot_mat(:))) == N_FPT * max_tx && min(slot_mat(:)) == 5 && max(slot_mat(:)) == L_traj_tot);

% Native clock metadata and constant Doppler single-path continuity.
p_chk = sys_params('frac_doppler', true, 'v_kmh', 500);
rng(20261501, 'twister');
[~, meta_ot] = gen_dd_channel_seq(p_chk, 10, 'hst_sfn', struct('dt_samples', L_otfs_s));
rng(20261501, 'twister');
[~, meta_of] = gen_dd_channel_seq(p_chk, 10, 'hst_sfn', struct('dt_samples', L_ofdm_s));
assert(abs(meta_ot.dt_frame * Fs_Hz - L_otfs_s) < 1e-12 && abs(meta_of.dt_frame * Fs_Hz - L_ofdm_s) < 1e-12);
for stride = [L_otfs_s, L_ofdm_s]
    k0 = 1.971; h0 = exp(1j*0.25);
    y = apply_channel(ones(stride,1),struct('P',1,'h',h0,'k',k0,'l',0),M,N,Ncp);
    h1 = h0 * exp(2j*pi*k0*stride/MN);
    assert(abs(y(end)*exp(2j*pi*k0*(Ncp+1)/MN)-h1) < 1e-13);
end
fprintf('[PASS] S15-1a native clocks %d/%d and 64 unique slots\n', L_otfs_s, L_ofdm_s);

% S15-1b: 无矩阵导频抵消、列能量与星座均衡一致性校验 (< 1e-12 vs 稠密参考)
rng(20261502, 'twister');
ch_chk = gen_dd_channel(p_ref);
ch_chk.l(2) = ch_chk.l(1); % coherent same-delay sum gives nonconstant column energies
Y_chk  = randn(M, N) + 1j * randn(M, N);
H_chk  = dd_channel_matrix(ch_chk, M, N);
y_ref  = Y_chk(:) - H_chk(:, pidx) * xp;
dp_ref = ones(MN, 1); dp_ref(didx) = sum(abs(H_chk(:, didx)).^2, 1).';
[y_mf, dp_mf, Pf_c, lt_c, ph_c, pha_c] = matrix_free_otfs_prep_loc(Y_chk, ch_chk, info_ref, M, N, 12);
err_y  = norm(y_mf - y_ref) / max(norm(y_ref), 1e-12);
err_dp = max(abs(dp_mf(didx) - dp_ref(didx)));
z_ref_eq = mrc_sic_dense_ref_loc(Y_chk, H_chk, info_ref, 0.05, 8, 0.55);
z_mf_eq  = mrc_sic_matrix_free_eq_loc(y_mf, dp_mf, Pf_c, lt_c, ph_c, pha_c, info_ref, 0.05, 8, 0.55);
err_eq   = max(abs(z_mf_eq - z_ref_eq));
assert(err_y < 1e-13 && err_dp < 1e-13 && err_eq < 1e-12, sprintf('无矩阵误差超限: eq=%.2e', err_eq));
fprintf('[PASS] S15-1b 无矩阵预处理与星座均衡校验: err_y=%.2e, err_dp=%.2e, err_eq=%.2e (<1e-12)!\n', err_y, err_dp, err_eq);

rng(20261503, 'twister');
seq_pub2  = nrSymbolModulate(randi([0 1], nnz(mask_pub2)  * 2, 1), 'QPSK');
seq_4uni  = nrSymbolModulate(randi([0 1], nnz(mask_4uni)  * 2, 1), 'QPSK');
seq_4nonu = seq_4uni;
% Expected average power per sample including CP, conditional on fixed pilots.
% Data REs are independent, zero-mean, unit-power for this sensitivity study.
Xp4 = zeros(M,N); Xp4(mask_4uni) = seq_4uni;
p_of4 = sum(abs(ofdm_mod(Xp4,Ncp)).^2)/L_ofdm_s + nnz(data_4uni)/MN;
p_ot = (info_ref.n_data + xp^2 + Ncp)/L_otfs_s; % last three delay rows are data
assert(all(info_ref.data_mask(end-Ncp+1:end,:), 'all'));
boost_cp_dB = 10*log10(p_of4/p_ot);
b_test = reshape(dec2bin(0:15,4).'-'0',[],1);
assert(isequal(qam16_3gpp_llr_loc(nrSymbolModulate(b_test,'16QAM'),0.01*ones(16,1))<0,logical(b_test)));

% 加载 Stage 15 统一 FP32 同随机流三联模型标定方差
W_1f  = load(fullfile(root, 'weights', 'stage15_1f_sup_weights.mat'));
W_5f  = load(fullfile(root, 'weights', 'stage15_5f_sup_weights.mat'));
W_reg = load(fullfile(root, 'weights', 'stage15_5f_reg_weights.mat'));
sigma2_1f  = double(W_1f.m_1f_sup.sigma2_model);
sigma2_5f  = double(W_5f.m_5f_sup.sigma2_model);
sigma2_reg = double(W_reg.m_5f_reg.sigma2_model);
fprintf('  Stage 15 统一 FP32 标定方差: 1F-Sup=%.6f | 5F-Sup=%.6f | 5F-Reg=%.6f\n', sigma2_1f, sigma2_5f, sigma2_reg);

kappa_base  = 4.0;
alpha_bp_in = 0.06;
max_iter    = 10;
P_max       = 12;
didx_0based = int32(didx - 1);

%% =========================================================================
%  Part A: 6 场景 × 8 路主对照（双站 350 扩充至 40 轨 = 640 TB，其余 20 轨 = 320 TB）
%% =========================================================================
sc_cfg = { ...
    struct('id', 1, 'key', 'static_0',    'name', '静止参考 (0 km/h @ 14 dB)',         'v', 0,   'mode', 'static',          'snr', 14.0, 'drop', false, 'dop_mode', 'dc',    'n_traj', 20, 'opts', struct()), ...
    struct('id', 2, 'key', 'viaduct_350', 'name', '高架离散模型 (350 km/h @ 13 dB)',   'v', 350, 'mode', 'zhengxi_viaduct', 'snr', 13.0, 'drop', false, 'dop_mode', '3tone', 'n_traj', 20, 'opts', struct('a0_ms2',  0.25, 'jerk_ms3',  0.30, 'd0_m', 50, 'K_dB', 4.16, 'rho_nlos', 0.992)), ...
    struct('id', 3, 'key', 'hst_sfn_350', 'name', '合成双站 (350 km/h @ 13 dB)',       'v', 350, 'mode', 'hst_sfn',         'snr', 13.0, 'drop', false, 'dop_mode', '2tone', 'n_traj', 40, 'opts', struct('a0_ms2',  0.40, 'jerk_ms3',  0.50, 'd0_m', 50, 'K_dB', [],   'rho_nlos', 0.992)), ...
    struct('id', 4, 'key', 'cutting_350', 'name', '路堑离散模型 (350 km/h @ 11.5-13)', 'v', 350, 'mode', 'zhengxi_cutting', 'snr', 13.0, 'drop', true,  'dop_mode', '3tone', 'n_traj', 20, 'opts', struct('a0_ms2', -0.75, 'jerk_ms3', -0.60, 'd0_m', 25, 'K_dB', 1.50, 'rho_nlos', 0.992)), ...
    struct('id', 5, 'key', 'eva_400',     'name', 'EVA 离散9径 (400 km/h @ 14 dB)',    'v', 400, 'mode', 'eva_seq',         'snr', 14.0, 'drop', false, 'dop_mode', '3tone', 'n_traj', 20, 'opts', struct('a0_ms2', -1.10, 'jerk_ms3',  0.85, 'd0_m', [], 'K_dB', [],   'rho_nlos', 0.992)), ...
    struct('id', 6, 'key', 'hst_sfn_500', 'name', '超高速合成双站 (500 km/h @ 13 dB)', 'v', 500, 'mode', 'hst_sfn',         'snr', 13.0, 'drop', false, 'dop_mode', '2tone', 'n_traj', 20, 'opts', struct('a0_ms2',  0.40, 'jerk_ms3',  0.50, 'd0_m', 50, 'K_dB', [],   'rho_nlos', 0.992))  ...
};
N_SC = numel(sc_cfg);

arm_keys = {'ofdm_2col_lin', 'ofdm_4col_lin', 'ofdm_4col_dop', 'ofdm_4col_nonuni', ...
            'otfs_v2_single', 'otfs_1f_sup', 'otfs_5f_sup', 'otfs_5f_reg'};
arm_lbls = {'CP-OFDM (2列线性)', 'CP-OFDM (4列等间隔线性)', 'CP-OFDM (4列等间隔速度基)', 'CP-OFDM (4列非均匀速度基)', ...
            'OTFS 单帧 SI-NOMP v2', 'OTFS + 等容量1帧纯监督 2D', 'OTFS + 5帧纯监督 2D', 'OTFS + 5帧联合正则 2D'};
N_ARM = numel(arm_keys);

csv_blk = fullfile(outDir, 'stage15_blocks_final.csv');
csv_rnd = fullfile(outDir, 'stage15_blocks_rounds.csv');
fid_b = fopen(csv_blk, 'w', 'n', 'UTF-8');
fprintf(fid_b, 'scene,trajectory,tb_id,arm,start_frame,end_frame,snr_dB_r1,pilot_dB,valid_history,nn_ran_r1,used_nn_r1,alpha_r1,bypass_r1,crc_ok,delivered,init_ok,n_tx,used_samples,lat_norm_ms,lat_native_ms\n');
fid_r = fopen(csv_rnd, 'w', 'n', 'UTF-8');
fprintf(fid_r, 'scene,trajectory,seed,tb_id,arm,frame_idx,rv,snr_dB,pilot_dB,valid_history,nn_ran,used_nn,alpha,bypass,crc_ok,bits_equal,delivered,ldpc_iterations,parity_ok,history_tx_mask,history_snr_mask,input_crc32\n');
fid_d = fopen(fullfile(outDir,'stage15_diagnostics_blocks.csv'),'w','n','UTF-8');
fprintf(fid_d, 'scene,arm,trajectory,tb_id,init_ok,crc_ok,delivered,n_tx\n');
config = struct('K_info',K_info,'M',M,'N',N,'Ncp',Ncp,'Fs_Hz',Fs_Hz,'pilot_dB',p_ref.pilot_dB,...
    'rv_seq',rv_seq,'deadline_ms',5.6,'cols_pub2',cols_pub2,'cols_4uni',cols_4uni,'cols_4nonu',cols_4nonu,...
    'power_ofdm4_cp',p_of4,'power_otfs_cp',p_ot,'boost_cp_dB',boost_cp_dB,'shared_sigma2',sigma2_5f);
% Both layouts fixed before simulation. No throughput-based tuning on test trajectories.
layout_check = validate_layout_loc(p_ref,Tsym_ofdm,cols_4uni,cols_4nonu);

sc_summary = cell(N_SC, 1);
sfn_diag   = struct();
cst_350    = struct();
cst_500    = struct();
max_ring_consistency_err = 0.0;
llr_audit = struct();

fprintf('\n===== Stage 15: 6 scenarios, 8 fixed arms =====\n');
for isc = 1:N_SC
    sc = sc_cfg{isc};
    fprintf('Starting scene %d: %s\n',isc,sc.key);
    t_sc = tic;
    N_TRAJ = sc.n_traj;
    N_MC   = N_TRAJ * N_FPT;
    p_sc   = sys_params('frac_doppler', true, 'v_kmh', sc.v, 'pilot_dB', 10);

    % 1) 按独立流生成：同源连续双时钟信道序列 (OTFS 1027 vs OFDM 1072)、物理秒级 SNR 时间表、唯一 OTFS 物理帧噪声与背景观测、净荷码块
    ch_otfs_trajs = cell(N_TRAJ, 1);
    ch_ofdm_trajs = cell(N_TRAJ, 1);
    snr_otfs_mat  = zeros(N_TRAJ, L_traj_tot);
    snr_ofdm_mat  = zeros(N_TRAJ, L_traj_tot);
    W_phys_otfs   = cell(N_TRAJ, L_traj_tot);   % 唯一物理帧噪声向量 [1027×1]！
    U_bg_trajs    = cell(N_TRAJ, 1);            % 唯一物理帧背景接收导频观测！
    enc_mc        = cell(N_MC, 1);
    bits_mc       = zeros(N_MC, K_info, 'uint8');
    tr_id_mc      = zeros(N_MC, 1);
    tb_loc_mc     = zeros(N_MC, 1);

    % 路堑遮挡物理时间窗口（以物理秒定义，对应 OTFS 帧 25..44，OFDM 按自身真实 t_frame 落入同一物理秒区间！）
    t_drop_lo = 24 * T_otfs_ms * 1e-3;
    t_drop_hi = 43 * T_otfs_ms * 1e-3;

    for itj = 1:N_TRAJ
        sd_ch = 31000000 + isc * 1000 + itj;
        if strcmp(sc.mode, 'static')
            rng(sd_ch, 'twister');
            ch0 = gen_dd_channel(p_ref);
            ch0.k(:) = 0; ch0.nu(:) = 0;
            ch_otfs_trajs{itj} = repmat({ch0}, L_traj_tot, 1);
            ch_ofdm_trajs{itj} = repmat({ch0}, L_traj_tot, 1);
            t_ot = (0:L_traj_tot-1) * T_otfs_ms * 1e-3;
            t_of = (0:L_traj_tot-1) * T_ofdm_ms * 1e-3;
        else
            rng(sd_ch, 'twister');
            [ch_otfs_trajs{itj},ch_ofdm_trajs{itj}] = gen_shared_clock_pair(p_sc,L_traj_tot,sc.mode,sc.opts,L_otfs_s,L_ofdm_s);
            t_ot = (0:L_traj_tot-1)*L_otfs_s/Fs_Hz;
            t_of = (0:L_traj_tot-1)*L_ofdm_s/Fs_Hz;
        end

        snr_ot = repmat(sc.snr, 1, L_traj_tot);
        snr_of = repmat(sc.snr, 1, L_traj_tot);
        if sc.drop
            snr_ot(t_ot >= t_drop_lo - 1e-12 & t_ot <= t_drop_hi + 1e-12) = 11.5;
            snr_of(t_of >= t_drop_lo - 1e-12 & t_of <= t_drop_hi + 1e-12) = 11.5;
        end
        snr_otfs_mat(itj, :) = snr_ot;
        snr_ofdm_mat(itj, :) = snr_of;

        % Each slot has one noise realization. Protected rows are invariant to background payload.
        U_s = zeros(L_traj_tot, n_l, N);
        for tt = 1:L_traj_tot
            s2_tt = 10^(-snr_ot(tt) / 10);
            rng(202615500 + isc*100000 + itj*100 + tt, 'twister');
            w_tt = sqrt(s2_tt / 2) * (randn(L_otfs_s, 1) + 1j * randn(L_otfs_s, 1));
            W_phys_otfs{itj, tt} = w_tt;
            % Only the pilot component reaches protected rows. Other payload is immaterial.
            d_bg = zeros(info_ref.n_data,1);
            r_bg = apply_channel(otfs_mod(dd_assemble(d_bg, info_ref), Ncp), ch_otfs_trajs{itj}{tt}, M, N, Ncp) + w_tt;
            Y_bg = otfs_demod(r_bg, M, N, Ncp);
            U_s(tt, :, :) = ((ifft(Y_bg(rows, :), [], 2) * sqrt(N)) .* derot) / xp;
        end
        U_bg_trajs{itj} = U_s;

        % 净荷使用独立随机流，绝不与背景帧耦合
        rng(32000000 + isc * 1000 + itj,'twister');
        for jf = 1:N_FPT
            k = (itj - 1) * N_FPT + jf;
            tr_id_mc(k)  = itj;
            tb_loc_mc(k) = jf;
            b_k = randi([0 1], K_info, 1);
            bits_mc(k, :) = uint8(b_k.');
            enc_mc{k} = nrLDPCEncode(nrCodeBlockSegmentLDPC(nrCRCEncode(b_k, crc_poly), bgn), bgn);
        end
    end

    % 2) 运行全部 8 路主方案（统一可逆码位加扰/解扰 + OFDM 1072 步长 / OTFS 1027 步长）
    arm_out = cell(N_ARM, 1);
    % A1: CP-OFDM 2列等间隔线性
    arm_out{1} = run_ofdm16_arm_s15(enc_mc, bits_mc, ch_ofdm_trajs, snr_ofdm_mat, tr_id_mc, tb_loc_mc, slot_mat, ...
        mask_pub2, data_pub2, seq_pub2, dmrs_rows, cols_pub2, M, N, Ncp, p_ref.l_max, ...
        E_pub2, K_info, R_pub2, bgn, crc_poly, ldpc_it, rv_seq, 'linear', sc.v, p_ref.fc, Tsym_ofdm, 0.0, false, isc);
    % A2: CP-OFDM 4列等间隔线性
    arm_out{2} = run_ofdm16_arm_s15(enc_mc, bits_mc, ch_ofdm_trajs, snr_ofdm_mat, tr_id_mc, tb_loc_mc, slot_mat, ...
        mask_4uni, data_4uni, seq_4uni, dmrs_rows, cols_4uni, M, N, Ncp, p_ref.l_max, ...
        E_4uni, K_info, R_4uni, bgn, crc_poly, ldpc_it, rv_seq, 'linear', sc.v, p_ref.fc, Tsym_ofdm, 0.0, false, isc);
    % A3: CP-OFDM 4列等间隔速度基
    arm_out{3} = run_ofdm16_arm_s15(enc_mc, bits_mc, ch_ofdm_trajs, snr_ofdm_mat, tr_id_mc, tb_loc_mc, slot_mat, ...
        mask_4uni, data_4uni, seq_4uni, dmrs_rows, cols_4uni, M, N, Ncp, p_ref.l_max, ...
        E_4uni, K_info, R_4uni, bgn, crc_poly, ldpc_it, rv_seq, sc.dop_mode, sc.v, p_ref.fc, Tsym_ofdm, 0.0, false, isc);
    % A3b: CP-OFDM 4列非均匀 [2,5,11,14] 速度基（同 12.5% 开销，二审 500 对照布局）
    arm_out{4} = run_ofdm16_arm_s15(enc_mc, bits_mc, ch_ofdm_trajs, snr_ofdm_mat, tr_id_mc, tb_loc_mc, slot_mat, ...
        mask_4nonu, data_4nonu, seq_4nonu, dmrs_rows, cols_4nonu, M, N, Ncp, p_ref.l_max, ...
        E_4nonu, K_info, R_4nonu, bgn, crc_poly, ldpc_it, rv_seq, sc.dop_mode, sc.v, p_ref.fc, Tsym_ofdm, 0.0, false, isc);

    % A4: OTFS 单帧 SI-NOMP v2 (无 AI)
    arm_out{5} = run_otfs16_arm_s15(enc_mc, bits_mc, ch_otfs_trajs, snr_otfs_mat, W_phys_otfs, U_bg_trajs, ...
        tr_id_mc, tb_loc_mc, slot_mat, kmax_fix, p_ref, info_ref, didx_0based, rows, derot, xp, n_l, W_win, ...
        E_otfs, K_info, R_otfs, bgn, crc_poly, ldpc_it, rv_seq, ...
        'single_v2', '', 0, kappa_base, alpha_bp_in, max_iter, P_max, pyExe, gpuPy, outDir, isc, 5, 0.0);
    % A4b: OTFS + 等容量 1 帧纯监督 2D（前 4 帧置零，剥离单帧神经网络去噪增益！）
    arm_out{6} = run_otfs16_arm_s15(enc_mc, bits_mc, ch_otfs_trajs, snr_otfs_mat, W_phys_otfs, U_bg_trajs, ...
        tr_id_mc, tb_loc_mc, slot_mat, kmax_fix, p_ref, info_ref, didx_0based, rows, derot, xp, n_l, W_win, ...
        E_otfs, K_info, R_otfs, bgn, crc_poly, ldpc_it, rv_seq, ...
        'neural_1f', 'stage15_1f_sup_best.pt', sigma2_5f, kappa_base, alpha_bp_in, max_iter, P_max, pyExe, gpuPy, outDir, isc, 6, 0.0);
    % A5: OTFS + 5 帧纯监督 2D (FP32 同流)
    arm_out{7} = run_otfs16_arm_s15(enc_mc, bits_mc, ch_otfs_trajs, snr_otfs_mat, W_phys_otfs, U_bg_trajs, ...
        tr_id_mc, tb_loc_mc, slot_mat, kmax_fix, p_ref, info_ref, didx_0based, rows, derot, xp, n_l, W_win, ...
        E_otfs, K_info, R_otfs, bgn, crc_poly, ldpc_it, rv_seq, ...
        'neural_5f', 'stage15_5f_sup_best.pt', sigma2_5f, kappa_base, alpha_bp_in, max_iter, P_max, pyExe, gpuPy, outDir, isc, 7, 0.0);
    % A6: OTFS + 5 帧联合正则 2D (FP32 同流)
    arm_out{8} = run_otfs16_arm_s15(enc_mc, bits_mc, ch_otfs_trajs, snr_otfs_mat, W_phys_otfs, U_bg_trajs, ...
        tr_id_mc, tb_loc_mc, slot_mat, kmax_fix, p_ref, info_ref, didx_0based, rows, derot, xp, n_l, W_win, ...
        E_otfs, K_info, R_otfs, bgn, crc_poly, ldpc_it, rv_seq, ...
        'neural_5f', 'stage15_5f_reg_best.pt', sigma2_5f, kappa_base, alpha_bp_in, max_iter, P_max, pyExe, gpuPy, outDir, isc, 8, 0.0);

    for ia = 5:8
        max_ring_consistency_err = max(max_ring_consistency_err, arm_out{ia}.max_ring_err);
    end

    % Double-station diagnostics. Only the true-diagonal reference sees oracle CSI.
    if strcmp(sc.mode, 'hst_sfn')
        sd_st = struct();
        o_m5 = run_ofdm16_arm_s15(enc_mc, bits_mc, ch_ofdm_trajs, snr_ofdm_mat, tr_id_mc, tb_loc_mc, slot_mat, ...
            mask_4uni, data_4uni, seq_4uni, dmrs_rows, cols_4uni, M, N, Ncp, p_ref.l_max, ...
            E_4uni, K_info, R_4uni, bgn, crc_poly, ldpc_it, rv_seq, '2tone', sc.v * 0.95, p_ref.fc, Tsym_ofdm, 0.0, false, isc);
        o_p5 = run_ofdm16_arm_s15(enc_mc, bits_mc, ch_ofdm_trajs, snr_ofdm_mat, tr_id_mc, tb_loc_mc, slot_mat, ...
            mask_4uni, data_4uni, seq_4uni, dmrs_rows, cols_4uni, M, N, Ncp, p_ref.l_max, ...
            E_4uni, K_info, R_4uni, bgn, crc_poly, ldpc_it, rv_seq, '2tone', sc.v * 1.05, p_ref.fc, Tsym_ofdm, 0.0, false, isc);
        o_reg = run_ofdm16_arm_s15(enc_mc, bits_mc, ch_ofdm_trajs, snr_ofdm_mat, tr_id_mc, tb_loc_mc, slot_mat, ...
            mask_4uni, data_4uni, seq_4uni, dmrs_rows, cols_4uni, M, N, Ncp, p_ref.l_max, ...
            E_4uni, K_info, R_4uni, bgn, crc_poly, ldpc_it, rv_seq, '2tone', sc.v, p_ref.fc, Tsym_ofdm, 0.05, false, isc);
        o_nm5 = run_ofdm16_arm_s15(enc_mc, bits_mc, ch_ofdm_trajs, snr_ofdm_mat, tr_id_mc, tb_loc_mc, slot_mat, ...
            mask_4nonu, data_4nonu, seq_4nonu, dmrs_rows, cols_4nonu, M, N, Ncp, p_ref.l_max, ...
            E_4nonu, K_info, R_4nonu, bgn, crc_poly, ldpc_it, rv_seq, '2tone', sc.v * 0.95, p_ref.fc, Tsym_ofdm, 0.0, false, isc);
        o_np5 = run_ofdm16_arm_s15(enc_mc, bits_mc, ch_ofdm_trajs, snr_ofdm_mat, tr_id_mc, tb_loc_mc, slot_mat, ...
            mask_4nonu, data_4nonu, seq_4nonu, dmrs_rows, cols_4nonu, M, N, Ncp, p_ref.l_max, ...
            E_4nonu, K_info, R_4nonu, bgn, crc_poly, ldpc_it, rv_seq, '2tone', sc.v * 1.05, p_ref.fc, Tsym_ofdm, 0.0, false, isc);
        o_diag = run_ofdm16_arm_s15(enc_mc, bits_mc, ch_ofdm_trajs, snr_ofdm_mat, tr_id_mc, tb_loc_mc, slot_mat, ...
            mask_4uni, data_4uni, seq_4uni, dmrs_rows, cols_4uni, M, N, Ncp, p_ref.l_max, ...
            E_4uni, K_info, R_4uni, bgn, crc_poly, ldpc_it, rv_seq, '2tone', sc.v, p_ref.fc, Tsym_ofdm, 0.0, true, isc);
        o_ici = run_ofdm16_arm_s15(enc_mc, bits_mc, ch_ofdm_trajs, snr_ofdm_mat, tr_id_mc, tb_loc_mc, slot_mat, ...
            mask_4nonu, data_4nonu, seq_4nonu, dmrs_rows, cols_4nonu, M, N, Ncp, p_ref.l_max, ...
            E_4nonu, K_info, R_4nonu, bgn, crc_poly, ldpc_it, rv_seq, '2tone_ici', sc.v, p_ref.fc, Tsym_ofdm, 0.0, false, isc);
        % Matched expected CP-inclusive sample power, fixed noise realization.
        o_eqp = run_otfs16_arm_s15(enc_mc, bits_mc, ch_otfs_trajs, snr_otfs_mat, W_phys_otfs, U_bg_trajs, ...
            tr_id_mc, tb_loc_mc, slot_mat, kmax_fix, p_ref, info_ref, didx_0based, rows, derot, xp, n_l, W_win, ...
            E_otfs, K_info, R_otfs, bgn, crc_poly, ldpc_it, rv_seq, ...
            'neural_5f', 'stage15_5f_sup_best.pt', sigma2_5f, kappa_base, alpha_bp_in, max_iter, P_max, pyExe, gpuPy, outDir, isc, 7, boost_cp_dB);
        o_1cal = run_otfs16_arm_s15(enc_mc, bits_mc, ch_otfs_trajs, snr_otfs_mat, W_phys_otfs, U_bg_trajs, ...
            tr_id_mc, tb_loc_mc, slot_mat, kmax_fix, p_ref, info_ref, didx_0based, rows, derot, xp, n_l, W_win, ...
            E_otfs,K_info,R_otfs,bgn,crc_poly,ldpc_it,rv_seq,'neural_1f','stage15_1f_sup_best.pt', ...
            sigma2_1f,kappa_base,alpha_bp_in,max_iter,P_max,pyExe,gpuPy,outDir,isc,6,0);
        o_rcal = run_otfs16_arm_s15(enc_mc, bits_mc, ch_otfs_trajs, snr_otfs_mat, W_phys_otfs, U_bg_trajs, ...
            tr_id_mc, tb_loc_mc, slot_mat, kmax_fix, p_ref, info_ref, didx_0based, rows, derot, xp, n_l, W_win, ...
            E_otfs,K_info,R_otfs,bgn,crc_poly,ldpc_it,rv_seq,'neural_5f','stage15_5f_reg_best.pt', ...
            sigma2_reg,kappa_base,alpha_bp_in,max_iter,P_max,pyExe,gpuPy,outDir,isc,8,0);
        names = {'uni_v_minus5pct','uni_v_plus5pct','uni_reg_ls_0p05','nonu_v_minus5pct','nonu_v_plus5pct',...
                 'true_diag_csi_ici_kept','nonu_ici_pic','otfs_5f_sup_eq_total_tx_power','otfs_1f_own_cal','otfs_reg_own_cal'};
        variants = {o_m5,o_p5,o_reg,o_nm5,o_np5,o_diag,o_ici,o_eqp,o_1cal,o_rcal};
        for iv = 1:numel(names)
            ov = variants{iv};
            if startsWith(names{iv},'otfs')
                sd_st.(names{iv}) = pack_diag_loc(ov,K_info,L_otfs_s,T_otfs_ms,D_otfs_ms);
            else
                sd_st.(names{iv}) = pack_diag_loc(ov,K_info,L_ofdm_s,T_ofdm_ms,D_ofdm_ms);
            end
            for k = 1:N_MC
                fprintf(fid_d,'%s,%s,%d,%d,%d,%d,%d,%d\n',sc.key,names{iv},tr_id_mc(k),k,ov.init_ok(k),ov.crc_ok(k),ov.delivered(k),ov.ntx(k));
            end
        end
        sfn_diag.(sc.key) = sd_st;
    end

    if strcmp(sc.key, 'hst_sfn_350')
        cst_350 = struct('pub2', arm_out{1}.cst_rv0, 'fgr4_lin', arm_out{2}.cst_rv0, ...
                         'fgr4_dop', arm_out{3}.cst_rv0, 'fgr4_nonu', arm_out{4}.cst_rv0, ...
                         'otfs_5f_sup', arm_out{7}.cst_rv0, 'otfs_5f_reg', arm_out{8}.cst_rv0);
    elseif strcmp(sc.key, 'hst_sfn_500')
        cst_500 = struct('pub2', arm_out{1}.cst_rv0, 'fgr4_lin', arm_out{2}.cst_rv0, ...
                         'fgr4_dop', arm_out{3}.cst_rv0, 'fgr4_nonu', arm_out{4}.cst_rv0, ...
                         'otfs_5f_sup', arm_out{7}.cst_rv0, 'otfs_5f_reg', arm_out{8}.cst_rv0);
    end

    % 3) 写入逐块/逐轮 CSV，计算统计汇总 + 20,000 次分层整轨迹 Bootstrap 区间 + 配对差
    sc_st = struct('key', sc.key, 'name', sc.name, 'v_kmh', sc.v, 'n_traj', N_TRAJ, 'n_blocks', N_MC, 'arms', struct());
    S_traj = zeros(N_TRAJ, N_ARM);
    Q_traj = zeros(N_TRAJ, N_ARM);
    traj_lat_nat  = zeros(N_TRAJ, N_ARM);
    traj_lat_norm = zeros(N_TRAJ, N_ARM);
    traj_se_cp    = zeros(N_TRAJ, N_ARM);
    traj_init     = zeros(N_TRAJ, N_ARM);

    fprintf('  [%s | %d轨=%d块] (%.1fs)\n', sc.name, N_TRAJ, N_MC, toc(t_sc));
    for ia = 1:N_ARM
        o = arm_out{ia};
        llr_audit.(sc.key).(arm_keys{ia}) = o.llr_r1;
        is_ofdm = (ia <= 4);
        L_samp  = is_ofdm * L_ofdm_s + (~is_ofdm) * L_otfs_s;
        T_nat   = is_ofdm * T_ofdm_ms + (~is_ofdm) * T_otfs_ms;
        D_nat   = is_ofdm * D_ofdm_ms + (~is_ofdm) * D_otfs_ms;

        L_norm_v = T_otfs_ms + (o.ntx - 1) * D_otfs_ms;
        L_nat_v  = T_nat     + (o.ntx - 1) * D_nat;
        n_false_ack = sum(o.crc_ok & ~o.delivered);
        snr_use = snr_ofdm_mat; if ~is_ofdm, snr_use = snr_otfs_mat; end
        vh_str  = 'NA';
        if ia == 6, vh_str = '1'; elseif ia >= 7, vh_str = '5'; end

        for k = 1:N_MC
            tr  = tr_id_mc(k); jf = tb_loc_mc(k);
            t_s = slot_mat(jf, 1);
            t_e = slot_mat(jf, o.ntx(k));
            fprintf(fid_b, '%s,%d,%d,%s,%d,%d,%.2f,%.1f,%s,%d,%d,%.4f,%d,%d,%d,%d,%d,%d,%.4f,%.4f\n', ...
                sc.key, tr, k, arm_keys{ia}, t_s, t_e, snr_use(tr, t_s), (~is_ofdm)*10.0, ...
                vh_str, o.nn_ran_r1(k), o.used_nn_r1(k), o.alpha_r1(k), o.bypass_r1(k), ...
                o.crc_ok(k), o.delivered(k), o.init_ok(k), o.ntx(k), o.ntx(k)*L_samp, L_norm_v(k), L_nat_v(k));
            for r = 1:o.ntx(k)
                t_fr = slot_mat(jf, r);
                sd_r = 202615500 + isc*100000 + tr*100 + t_fr;
                fprintf(fid_r, '%s,%d,%d,%d,%s,%d,%d,%.2f,%.1f,%s,%d,%d,%.4f,%d,%d,%d,%d,%d,%d,%d,%d,%.0f\n', ...
                    sc.key, tr, sd_r, k, arm_keys{ia}, t_fr, rv_seq(r), snr_use(tr, t_fr), (~is_ofdm)*10.0, ...
                    vh_str, o.nn_ran_mat(k, r), o.used_nn_mat(k, r), o.alpha_mat(k, r), o.bypass_mat(k, r), ...
                    o.crc_mat(k,r),o.bits_eq_mat(k,r),o.deliv_mat(k,r),o.iter(k,r),o.parity(k,r),...
                    o.tx_mask(k,r),o.snr_mask(k,r),o.input_crc(k,r));
            end
        end

        for itj = 1:N_TRAJ
            sel = (tr_id_mc == itj);
            S_traj(itj, ia) = sum(o.delivered(sel));
            Q_traj(itj, ia) = sum(o.ntx(sel));
            traj_lat_norm(itj, ia) = mean(L_norm_v(sel));
            traj_lat_nat(itj, ia)  = mean(L_nat_v(sel));
            traj_se_cp(itj, ia)    = (K_info * S_traj(itj, ia)) / (L_samp * Q_traj(itj, ia));
            traj_init(itj, ia)     = 100 * mean(o.init_ok(sel));
        end

        S_cnt = sum(o.delivered);
        Q_cnt = sum(o.ntx);
        if S_cnt > 0
            ls_norm = mean(L_norm_v(o.delivered));
            ls_nat  = mean(L_nat_v(o.delivered));
        else
            ls_norm = NaN; ls_nat = NaN;
        end
        p_dead_56 = 100 * mean(o.delivered & (L_nat_v <= 5.6));

        % 20,000 次整轨迹 Bootstrap：与柱高 SE_cp = K*sum(S)/(L*sum(Q)) 严格同一统计对象！
        se_pool = (K_info * S_cnt) / (L_samp * Q_cnt);
        [b_lo, b_hi] = bootstrap_pooled_se_loc(S_traj(:, ia), Q_traj(:, ia), K_info, L_samp, 20000, 20261580 + isc*10 + ia);

        tcrit = tinv_975_loc(N_TRAJ - 1) / sqrt(N_TRAJ);
        as = struct( ...
            'label', arm_lbls{ia}, 'succ_cnt', S_cnt, 'tot_tx', Q_cnt, 'false_ack_cnt', n_false_ack, ...
            'init_pct', 100*mean(o.init_ok), 'fin_pct', 100*mean(o.delivered), ...
            'ntx_mean', mean(o.ntx), 'retx_mean', mean(o.ntx) - 1.0, ...
            'lat_succ_norm_ms', ls_norm, 'lat_cap_norm_ms', mean(L_norm_v), ...
            'lat_succ_nat_ms',  ls_nat,  'lat_cap_nat_ms',  mean(L_nat_v), ...
            'se_grid', (K_info * S_cnt) / (MN * Q_cnt), ...
            'se_cp',   se_pool, ...
            'se_cp_boot_lo', b_lo, 'se_cp_boot_hi', b_hi, ...
            'se_cp_traj_mean', mean(traj_se_cp(:, ia)), 'se_cp_traj_ci95', tcrit * std(traj_se_cp(:, ia)), ...
            'p_deliv_le_5p6ms', p_dead_56, ...
            'nn_ran_tot', sum(o.nn_ran_mat(:)), 'used_nn_tot', sum(o.used_nn_mat(:)));
        sc_st.arms.(arm_keys{ia}) = as;

        fprintf('    %-26s: 首=%5.1f%% 终=%3d/%d (假ACK=%d) | SE=%.3f [%.3f,%.3f] | 原延=%.2f ms\n', ...
            arm_lbls{ia}, as.init_pct, S_cnt, N_MC, n_false_ack, as.se_cp, b_lo, b_hi, as.lat_cap_nat_ms);
    end

    % 成对轨迹检验（同时给合并资源 SE 的配对 Bootstrap 95% CI 与轨迹均值配对 t 区间！）
    tcrit = tinv_975_loc(N_TRAJ - 1) / sqrt(N_TRAJ);
    pairs = struct();
    cmp_pairs = [7,2; 7,3; 7,4; 7,5; 7,6; 6,5; 8,5; 8,7];  % 5F-Sup vs A2/A3/A3b/A4/1F-Sup; 1F-Sup vs A4; 5F-Reg vs A4/5F-Sup
    for ip = 1:size(cmp_pairs, 1)
        a_hi = cmp_pairs(ip, 1); a_lo = cmp_pairs(ip, 2);
        La = (a_hi <= 4)*L_ofdm_s + (a_hi > 4)*L_otfs_s;
        Lb = (a_lo <= 4)*L_ofdm_s + (a_lo > 4)*L_otfs_s;
        [dp, dp_lo, dp_hi] = bootstrap_paired_se_diff_loc(S_traj(:, a_hi), Q_traj(:, a_hi), La, S_traj(:, a_lo), Q_traj(:, a_lo), Lb, K_info, 20000, 20261590 + isc*10 + ip);
        d_se_tr  = traj_se_cp(:, a_hi) - traj_se_cp(:, a_lo);
        d_lat_tr = traj_lat_nat(:, a_lo) - traj_lat_nat(:, a_hi);
        pk = [arm_keys{a_hi} '_vs_' arm_keys{a_lo}];
        pairs.(pk) = struct( ...
            'delta_se_pooled', dp, 'boot95_lo', dp_lo, 'boot95_hi', dp_hi, ...
            'delta_se_traj', mean(d_se_tr), 'ci95_se_traj', tcrit * std(d_se_tr), ...
            'delta_lat_nat_ms', mean(d_lat_tr), 'ci95_lat_nat_ms', tcrit * std(d_lat_tr));
    end
    sc_st.paired_stats = pairs;
    sc_st.S_traj = S_traj;
    sc_st.Q_traj = Q_traj;
    sc_summary{isc} = sc_st;
    fprintf('Completed %s in %.1fs\n',sc.key,toc(t_sc));
end
fclose(fid_b);
fclose(fid_r); fclose(fid_d);
% Recovery point before auxiliary experiments, excluded from releases.
save(fullfile(outDir,'stage15_core_temp.mat'),'sc_summary','sfn_diag','cst_350','cst_500','max_ring_consistency_err');
config.raw_sha256 = struct('rounds',text_sha_loc(csv_rnd),'final',text_sha_loc(csv_blk),...
    'diagnostics',text_sha_loc(fullfile(outDir,'stage15_diagnostics_blocks.csv')));
assert(max_ring_consistency_err < 1e-12, sprintf('环形缓冲历史一致性校验失败: %.2e', max_ring_consistency_err));
fprintf('\n[PASS] S15-2 全程唯一物理帧环形缓冲逐元素一致性校验: max_err = %.2e (< 1e-12)!\n', max_ring_consistency_err);

%% =========================================================================
%  Part B: 汇总统计（4 高速合成场景 & 5 含 500km/h 场景 + 分层配对 Bootstrap）
%% =========================================================================
agg4 = compute_pooled_s15_loc(sc_summary(2:5), arm_keys, K_info, MN, L_ofdm_s, L_otfs_s, T_otfs_ms, T_ofdm_ms, D_otfs_ms, D_ofdm_ms);
agg5 = compute_pooled_s15_loc(sc_summary(2:6), arm_keys, K_info, MN, L_ofdm_s, L_otfs_s, T_otfs_ms, T_ofdm_ms, D_otfs_ms, D_ofdm_ms);

% 独立分层配对 Bootstrap（50,000 次）验证核心主对比：5F-Sup vs Single-v2 / 1F-Sup / 4col-lin / 5F-Reg
strat_boot4 = struct();
for pr = [7,5; 7,6; 6,5; 7,2; 7,8].'
    a1 = pr(1); a2 = pr(2);
    L1 = (a1 <= 4)*L_ofdm_s + (a1 > 4)*L_otfs_s;
    L2 = (a2 <= 4)*L_ofdm_s + (a2 > 4)*L_otfs_s;
    pk = [arm_keys{a1} '_vs_' arm_keys{a2}];
    strat_boot4.(pk) = stratified_bootstrap_rel_loc(sc_summary(2:5), a1, L1, a2, L2, K_info, 50000, 20261570 + a1*10 + a2);
end

%% =========================================================================
%  Part C: 独立验证（高 SNR 预推理旁路升降扫描 + 同延双径 SI-NOMP 分辨率 + Stage 15 新 JPEG 四路演示）
%% =========================================================================
bypass_sweep = run_bypass_sweep_verify_loc(sigma2_5f, sigma2_reg, kappa_base, alpha_bp_in, W_5f.x_chk, gpuPy, outDir);
twopath_res  = run_twopath_resolution_diag_loc(p_ref, info_ref, max_iter);
jpeg_s15    = run_jpeg_s15_4arm_loc(root, outDir, p_ref, info_ref, didx_0based, rows, derot, xp, n_l, W_win, ...
    mask_pub2, data_pub2, seq_pub2, mask_4uni, data_4uni, seq_4uni, dmrs_rows, cols_pub2, cols_4uni, ...
    E_pub2, E_4uni, E_otfs, K_info, R_pub2, R_4uni, R_otfs, bgn, crc_poly, ldpc_it, rv_seq, ...
    Tsym_ofdm, T_otfs_ms, T_ofdm_ms, D_otfs_ms, D_ofdm_ms, L_otfs_s, L_ofdm_s, ...
    kmax_fix, sigma2_5f, kappa_base, alpha_bp_in, max_iter, P_max, pyExe, gpuPy);

cst_stats_350 = struct( ...
    'pub2', calc_evm_stats(cst_350.pub2), 'fgr4_lin', calc_evm_stats(cst_350.fgr4_lin), ...
    'fgr4_dop', calc_evm_stats(cst_350.fgr4_dop), 'fgr4_nonu', calc_evm_stats(cst_350.fgr4_nonu), ...
    'otfs_5f_sup', calc_evm_stats(cst_350.otfs_5f_sup), 'otfs_5f_reg', calc_evm_stats(cst_350.otfs_5f_reg));
cst_stats_500 = struct( ...
    'pub2', calc_evm_stats(cst_500.pub2), 'fgr4_lin', calc_evm_stats(cst_500.fgr4_lin), ...
    'fgr4_dop', calc_evm_stats(cst_500.fgr4_dop), 'fgr4_nonu', calc_evm_stats(cst_500.fgr4_nonu), ...
    'otfs_5f_sup', calc_evm_stats(cst_500.otfs_5f_sup), 'otfs_5f_reg', calc_evm_stats(cst_500.otfs_5f_reg));

% 从 summary 移除重型轨迹矩阵，独立保存在 .mat 中
sc_json = sc_summary;
for i = 1:N_SC
    sc_json{i} = rmfield(sc_json{i}, {'S_traj', 'Q_traj'});
end

save(fullfile(outDir, 'stage15_r2_accept_16qam.mat'), 'llr_audit', ...
    'config','layout_check','sc_summary', 'agg4', 'agg5', 'strat_boot4', 'sfn_diag', 'arm_keys', 'arm_lbls', ...
    'cst_350', 'cst_500', 'cst_stats_350', 'cst_stats_500', ...
    'bypass_sweep', 'twopath_res', 'jpeg_s15', 'max_ring_consistency_err', ...
    'T_otfs_ms', 'T_ofdm_ms', 'D_otfs_ms', 'D_ofdm_ms', 'K_info', 'MN', 'L_otfs_s', 'L_ofdm_s');

summary = struct( ...
    'version','Stage 15 (R2 revision)','config',config,'layout_check',layout_check, ...
    'conditions', '自定义 64×16 网格、固定 16QAM (关 AMC)、5G NR QC-LDPC BG2 (K=1760+16 CRC) + 统一可逆码位加扰/解扰、最多 4 次发送 (至多 3 次重传)、连续双时钟 (OFDM 1072 / OTFS 1027)、唯一物理帧环形缓冲、固定多普勒搜索窗 |k|<=2', ...
    'max_ring_consistency_err', max_ring_consistency_err, ...
    'T_otfs_ms', T_otfs_ms, 'T_ofdm_ms', T_ofdm_ms, 'D_otfs_ms', D_otfs_ms, 'D_ofdm_ms', D_ofdm_ms, ...
    'scenarios', {sc_json}, 'agg_4hsr_350_400', agg4, 'agg_5hsr_incl_500', agg5, ...
    'stratified_boot_4hsr_50k', strat_boot4, 'sfn_diagnostics', sfn_diag, ...
    'constellation_rv0_350', cst_stats_350, 'constellation_rv0_500', cst_stats_500, ...
    'high_snr_bypass_sweep', bypass_sweep, 'twopath_resolution_diag', twopath_res, ...
    'jpeg_stage15_demo', rmfield(jpeg_s15, {'rx_bytes_map'}), ...
    'elapsed_sec', toc(t_all0));
fidJ = fopen(fullfile(outDir, 'stage15_r2_accept_summary.json'), 'w', 'n', 'UTF-8');
fprintf(fidJ,'%s',jsonencode(summary,'PrettyPrint',true));
fclose(fidJ);

fprintf('350 EVM RMS: OTFS-5F-Sup %.3f%% | OTFS-5F-Reg %.3f%%\n',cst_stats_350.otfs_5f_sup.rms_pct,cst_stats_350.otfs_5f_reg.rms_pct);
fprintf('500 EVM RMS: OTFS-5F-Sup %.3f%% | OTFS-5F-Reg %.3f%%\n',cst_stats_500.otfs_5f_sup.rms_pct,cst_stats_500.otfs_5f_reg.rms_pct);
fprintf('\n===== Stage 15 stratified bootstrap =====\n');
fprintf('  5F-Sup vs Single-v2 : +%0.2f%% [%0.2f%%, %0.2f%%]\n', ...
    strat_boot4.otfs_5f_sup_vs_otfs_v2_single.rel_pct, strat_boot4.otfs_5f_sup_vs_otfs_v2_single.rel_lo, strat_boot4.otfs_5f_sup_vs_otfs_v2_single.rel_hi);
fprintf('  5F-Sup vs 1F-Sup    : +%0.2f%% [%0.2f%%, %0.2f%%] (共用标定，模型对照)\n', ...
    strat_boot4.otfs_5f_sup_vs_otfs_1f_sup.rel_pct, strat_boot4.otfs_5f_sup_vs_otfs_1f_sup.rel_lo, strat_boot4.otfs_5f_sup_vs_otfs_1f_sup.rel_hi);
fprintf('  1F-Sup vs Single-v2 : +%0.2f%% [%0.2f%%, %0.2f%%] (单帧配置对照)\n', ...
    strat_boot4.otfs_1f_sup_vs_otfs_v2_single.rel_pct, strat_boot4.otfs_1f_sup_vs_otfs_v2_single.rel_lo, strat_boot4.otfs_1f_sup_vs_otfs_v2_single.rel_hi);
fprintf('\nSTAGE15_R2_ACCEPT_16QAM_OK | Total=%.1f s\n', toc(t_all0));
end

%% ==================== 核心仿真辅助函数 ====================
function out = run_ofdm16_arm_s15(enc_cell, bits_mc, ch_trajs, snr_trajs, tr_id_blk, tb_loc_blk, slot_mat, ...
    dmrs_mask, data_mask, dmrs_seq, dmrs_rows, dmrs_cols, M, N, Ncp, l_max, ...
    E_ofdm, K_info, R_ofdm, bgn, crc_poly, ldpc_it, rv_seq, interp_mode, v_kmh, fc_Hz, Tsym_ofdm, reg_lam, use_true_diag, isc)
n_b = numel(enc_cell);
max_tx = numel(rv_seq);
crc_ok = false(n_b, 1); delivered = false(n_b, 1); init_ok = false(n_b, 1); ntx = zeros(n_b, 1);
crc_mat = false(n_b,max_tx); bits_eq_mat = crc_mat; deliv_mat = crc_mat;
llr_r1 = zeros(n_b,4); % bits, hard errors, logistic loss in bits, predicted wrong-count
z_cst = []; tx_cst = [];
decoded = zeros(size(bits_mc),'uint8');
iters = zeros(n_b,max_tx); parity = false(n_b,max_tx);
tx_mask = zeros(n_b,max_tx); snr_mask = zeros(n_b,max_tx); input_crc = zeros(n_b,max_tx);

nu0 = (v_kmh / 3.6) * fc_Hz / 3e8;
is_pic = strcmp(interp_mode,'2tone_ici');
if (strcmp(interp_mode,'2tone') || is_pic) && v_kmh > 0
    A_dop = exp(1j * 2 * pi * (0:N-1).' * Tsym_ofdm * nu0 * [1, -1]);
    Ap = A_dop(dmrs_cols, :);
    if reg_lam > 0, W_dop = A_dop * ((Ap' * Ap + reg_lam * eye(2)) \ Ap'); else, W_dop = A_dop * pinv(Ap); end
elseif strcmp(interp_mode, '3tone') && v_kmh > 0
    A_dop = exp(1j * 2 * pi * (0:N-1).' * Tsym_ofdm * nu0 * [1, 0, -1]);
    Ap = A_dop(dmrs_cols, :);
    if reg_lam > 0, W_dop = A_dop * ((Ap' * Ap + reg_lam * eye(3)) \ Ap'); else, W_dop = A_dop * pinv(Ap); end
elseif strcmp(interp_mode, 'dc')
    W_dop = ones(N, numel(dmrs_cols)) / numel(dmrs_cols);
else
    W_dop = [];
end

for k = 1:n_b
    tr = tr_id_blk(k); jf = tb_loc_blk(k); sbuf = [];
    for r = 1:max_tx
        rv = rv_seq(r); ntx(k) = r;
        t_fr = slot_mat(jf, r);
        ch_m = ch_trajs{tr}{t_fr};
        s2   = 10^(-snr_trajs(tr, t_fr) / 10);

        % Reversible code-bit mask. Separated from channel, payload and noise streams.
        rng(420000000 + isc*100000 + tr*1000 + jf*10 + r, 'twister');
        scr = uint8(randi([0 1], E_ofdm, 1));
        cw_raw = nrRateMatchLDPC(enc_cell{k}, E_ofdm, rv, '16QAM', 1);
        cw_scr = bitxor(uint8(cw_raw), scr);
        s_sym  = nrSymbolModulate(double(cw_scr), '16QAM');

        rng(202615500 + isc*100000 + tr*100 + t_fr, 'twister');
        X_tf = zeros(M, N); X_tf(dmrs_mask) = dmrs_seq; X_tf(data_mask) = s_sym;
        Y_tf = ofdm_demod(add_awgn(apply_channel(ofdm_mod(X_tf, Ncp), ch_m, M, N, Ncp), s2), M, N, Ncp);

        if use_true_diag
            H_e = compute_true_ofdm_diag_csi_loc(ch_m, M, N, Ncp);
        else
            H_e = est_ofdm_dmrs_flex_s15(Y_tf, dmrs_seq, dmrs_rows, dmrs_cols, M, N, l_max, W_dop);
        end
        if is_pic
            Y_tf = cancel_two_tone_ici_loc(Y_tf,H_e,A_dop,nu0,Tsym_ofdm/(M+Ncp),dmrs_mask,dmrs_seq,s2);
        end
        h_d = H_e(data_mask); y_d = Y_tf(data_mask); h2 = max(abs(h_d).^2, 1e-6);
        z_eq = conj(h_d) .* y_d ./ h2;
        if tr == 1 && jf <= 2 && r == 1
            z_cst  = [z_cst; z_eq(:)];
            tx_cst = [tx_cst; s_sym(:)];
        end
        llr_scr = qam16_3gpp_llr_loc(z_eq, s2 ./ h2);
        llr_raw = llr_scr;
        llr_raw(scr == 1) = -llr_raw(scr == 1);
        if r==1, llr_r1(k,:) = llr_score_loc(llr_raw,cw_raw); end
        rec_rv = nrRateRecoverLDPC(llr_raw, K_info, R_ofdm, rv, '16QAM', 1);
        if isempty(sbuf), sbuf = rec_rv; else, sbuf = sbuf + rec_rv; end
        [dec,nit,checks] = nrLDPCDecode(sbuf, bgn, ldpc_it, 'Algorithm', 'Normalized min-sum');
        iters(k,r) = nit;
        parity(k,r) = all(~checks(:));
        [tb_h, ~] = nrCodeBlockDesegmentLDPC(dec, bgn, K_info + 16);
        [b_hat, crc_e] = nrCRCDecode(tb_h, crc_poly);
        ok_c = (crc_e == 0);
        decoded(k,:) = uint8(b_hat(:).');
        ok_b = isequal(decoded(k,:), bits_mc(k,:));
        ok_d = ok_c && ok_b;
        crc_mat(k, r) = ok_c; bits_eq_mat(k, r) = ok_b; deliv_mat(k, r) = ok_d;
        if ok_c
            crc_ok(k) = true; delivered(k) = ok_d;
            if r == 1, init_ok(k) = ok_d; end
            break;
        end
    end
end
out = struct('crc_ok', crc_ok, 'delivered', delivered, 'init_ok', init_ok, 'ntx', ntx, ...
    'decoded_bits',decoded,'iter',iters,'parity',parity,'tx_mask',tx_mask,'snr_mask',snr_mask,'input_crc',input_crc, ...
    'crc_mat',crc_mat,'bits_eq_mat',bits_eq_mat,'deliv_mat',deliv_mat,'llr_r1',llr_r1, ...
    'alpha_r1', zeros(n_b, 1), 'bypass_r1', ones(n_b, 1), 'nn_ran_r1', zeros(n_b, 1), 'used_nn_r1', zeros(n_b, 1), ...
    'alpha_mat', zeros(n_b, max_tx), 'bypass_mat', ones(n_b, max_tx), 'nn_ran_mat', zeros(n_b, max_tx), 'used_nn_mat', zeros(n_b, max_tx), ...
    'cst_rv0', struct('z', z_cst, 'tx', tx_cst));
end

function out = run_otfs16_arm_s15(enc_cell, bits_mc, ch_trajs, snr_trajs, W_phys_otfs, U_bg_trajs, ...
    tr_id_blk, tb_loc_blk, slot_mat, kmax_fix, p_ref, info_ref, didx_0based, rows, derot, xp, n_l, W_win, ...
    E_otfs, K_info, R_otfs, bgn, crc_poly, ldpc_it, rv_seq, ...
    mode_s, ckpt_name, sigma2_model, kappa_base, alpha_bp_in, max_iter, P_max, pyExe, gpuPy, outDir, isc, arm_id, snr_boost_dB)
M = p_ref.M; N = p_ref.N; Ncp = p_ref.Ncp; MN = M * N;
n_b = numel(enc_cell);
max_tx = numel(rv_seq);
crc_ok = false(n_b, 1); delivered = false(n_b, 1); init_ok = false(n_b, 1); ntx = zeros(n_b, 1);
crc_mat = false(n_b,max_tx); bits_eq_mat = crc_mat; deliv_mat = crc_mat;
llr_r1 = zeros(n_b,4); % bits, hard errors, logistic loss in bits, predicted wrong-count
alpha_mat  = zeros(n_b, max_tx); bypass_mat = ones(n_b, max_tx);
nn_ran_mat = zeros(n_b, max_tx); used_nn_mat = zeros(n_b, max_tx);
soft_buf = cell(n_b,1); coded_r1 = cell(n_b,1);
z_cst = []; tx_cst = [];
decoded = zeros(size(bits_mc),'uint8');
iters = zeros(n_b,max_tx); parity = false(n_b,max_tx);
tx_mask = zeros(n_b,max_tx); snr_mask = zeros(n_b,max_tx); input_crc = zeros(n_b,max_tx);
use_nn  = ~strcmp(mode_s, 'single_v2');
is_1f   = strcmp(mode_s, 'neural_1f');
max_ring_err = 0.0;
pow_scale = 10^(-snr_boost_dB / 20);  % 含 CP 等期望样点功率敏感性诊断缩放（默认 snr_boost_dB = 0 -> 1.0）

% Precompute protected observations. Each arm has its own history and sent-slot map.
% Order is (group of four TBs, round, frame within group). GPU batches can
% span independent trajectories. A skipped slot keeps its background value.
U_ring = U_bg_trajs;
sent = false(size(snr_trajs));
if snr_boost_dB ~= 0
    for tr = 1:numel(U_ring)
        for tt = 1:size(snr_trajs,2)
            dy = otfs_demod((pow_scale-1)*W_phys_otfs{tr,tt},M,N,Ncp);
            du = ((ifft(dy(rows,:),[],2)*sqrt(N)).*derot)/xp;
            U_ring{tr}(tt,:,:) = squeeze(U_ring{tr}(tt,:,:)) + du;
        end
    end
end
ledger = U_ring;
lsig = (log10(max(sqrt(10.^(-(snr_trajs+snr_boost_dB)/10)/xp^2),1e-4))+1.5)/1.5;
crc_obj = java.util.zip.CRC32();
for group = 0:3
for r_idx = 1:max_tx
    active_ids = find(~crc_ok & floor((tb_loc_blk-1)/4)==group);
    n_act = numel(active_ids);
    if n_act == 0, break; end
    rv = rv_seq(r_idx);

    X_nn_all   = zeros(n_act, 4, 4, 5, 16, 'single');
    U_cur_all  = zeros(n_act, 4, 16);
    Y_otfs_all = zeros(n_act, M, N);
    sym_r1_act = cell(n_act, 1);
    scr_act    = cell(n_act, 1);
    alpha_vec  = zeros(n_act, 1);
    bp_mask    = true(n_act, 1);
    sig2_act   = zeros(n_act, 1);

    for ii = 1:n_act
        k  = active_ids(ii);
        tr = tr_id_blk(k); jf = tb_loc_blk(k);
        t_f  = slot_mat(jf, r_idx);
        ch_m = ch_trajs{tr}{t_f};
        s2   = 10^(-(snr_trajs(tr, t_f) + snr_boost_dB) / 10);

        % 统一确定性码位加扰
        rng(420000000 + isc*100000 + tr*1000 + jf*10 + r_idx, 'twister');
        scr = uint8(randi([0 1], E_otfs, 1));
        scr_act{ii} = scr;
        cw_raw = nrRateMatchLDPC(enc_cell{k}, E_otfs, rv, '16QAM', 1);
        if r_idx==1, coded_r1{k} = cw_raw; end
        cw_scr = bitxor(uint8(cw_raw), scr);
        d_otfs = nrSymbolModulate(double(cw_scr), '16QAM');
        if tr == 1 && jf <= 2 && r_idx == 1, sym_r1_act{ii} = d_otfs; end

        % 复用唯一物理帧噪声 W_phys_otfs{tr, t_f}（严格确保同物理帧复用噪声）
        r_ot = apply_channel(otfs_mod(dd_assemble(d_otfs, info_ref), Ncp), ch_m, M, N, Ncp) + pow_scale * W_phys_otfs{tr, t_f};
        Y_otfs = otfs_demod(r_ot, M, N, Ncp);
        U_cur  = ((ifft(Y_otfs(rows, :), [], 2) * sqrt(N)) .* derot) / xp;

        assert(~sent(tr,t_f),'Slot collision');
        u_ref = squeeze(U_ring{tr}(t_f,:,:));
        max_ring_err = max(max_ring_err,max(abs(U_cur(:)-u_ref(:))));
        assert(max_ring_err < 1e-12,'Protected observation changed');
        U_ring{tr}(t_f,:,:) = U_cur;
        ledger{tr}(t_f,:,:) = U_cur;
        sent(tr,t_f) = true;

        U_cur_all(ii, :, :)  = U_cur;
        Y_otfs_all(ii, :, :) = Y_otfs;
        sig2_act(ii)         = s2;

        if use_nn
            V_cur = fft(U_cur, [], 2) / sqrt(N);
            pcr_i = max(abs(V_cur(:)).^2) / max(sum(abs(V_cur(:)).^2), 1e-12);
            sig_eff2  = s2 / (xp^2);
            kappa_eff = kappa_base * (1.0 + 2.5 * max(pcr_i - 0.55, 0.0));
            alpha_raw = sig_eff2 / (sig_eff2 + kappa_eff * sigma2_model);
            alpha_vec(ii) = alpha_raw;
            bp_mask(ii) = bypass_loc(alpha_raw,alpha_bp_in);

            if ~bp_mask(ii)
                % 逐帧读取历史 5 帧真实 SNR 特征（消除路堑阶跃窗广播误差！）
                snr_w  = snr_trajs(tr, t_f - W_win + 1 : t_f) + snr_boost_dB;
                lsig_w = (log10(max(sqrt(10.^(-snr_w / 10) / (xp^2)), 1e-4)) + 1.5) / 1.5;
                U_hist = zeros(W_win, n_l, N);
                vmask  = ones(W_win, N);
                if is_1f
                    U_hist(W_win, :, :) = U_cur;
                    lsig_w(:) = lsig_w(end); % training 1F sees current noise metadata only
                    vmask(1:W_win-1, :) = 0;
                else
                    hist = t_f-W_win+1:t_f-1;
                    U_hist(:,:,:) = U_ring{tr}(t_f-W_win+1:t_f,:,:);
                    assert(isequal(U_hist,ledger{tr}(t_f-W_win+1:t_f,:,:)));
                    assert(max(abs(lsig_w-lsig(tr,t_f-W_win+1:t_f)))<1e-14);
                    tx_mask(k,r_idx) = sum(sent(tr,hist).*2.^(0:3));
                    snr_mask(k,r_idx) = sum((snr_trajs(tr,hist)==11.5).*2.^(0:3));
                end
                for il = 1:n_l
                    un_l = squeeze(U_hist(:, il, :));
                    x_in = zeros(4, W_win, N);
                    x_in(1, :, :) = real(un_l); x_in(2, :, :) = imag(un_l);
                    x_in(3, :, :) = repmat(lsig_w(:), 1, N);
                    x_in(4, :, :) = vmask;
                    X_nn_all(ii, il, :, :, :) = single(x_in);
                    actual = squeeze(X_nn_all(ii,il,:,:,:));
                    assert(isequal(squeeze(actual(1,:,:)),single(real(un_l))) && ...
                           isequal(squeeze(actual(2,:,:)),single(imag(un_l))) && ...
                           isequal(squeeze(actual(3,:,:)),single(repmat(lsig_w(:),1,N))));
                end
                crc_obj.reset();
                crc_obj.update(typecast(reshape(X_nn_all(ii,:,:,:,:),[],1),'int8'));
                input_crc(k,r_idx) = double(crc_obj.getValue());
            end
        end
    end

    % 仅对未旁路样本调用 GPU 网络（真实记录 nn_ran 与 used_nn）
    run_nn_idx = find(use_nn & ~bp_mask);
    U_gr = zeros(n_act, 4, 16);
    U_gi = zeros(n_act, 4, 16);
    if ~isempty(run_nn_idx)
        X_jepa_all = X_nn_all(run_nn_idx, :, :, :, :);
        save(fullfile(outDir, 'gpu_tx_pack.mat'), '-v7', 'X_jepa_all');
        worker_request_loc(gpuPy,ckpt_name);
        J = load(fullfile(outDir, 'gpu_jepa_out.mat'));
        assert(all(isfinite(J.U_jepa_gpu_r(:))) && all(isfinite(J.U_jepa_gpu_i(:))));
        U_gr(run_nn_idx, :, :) = reshape(double(J.U_jepa_gpu_r), numel(run_nn_idx), 4, 16);
        U_gi(run_nn_idx, :, :) = reshape(double(J.U_jepa_gpu_i), numel(run_nn_idx), 4, 16);
    end

    Y_sub_r     = zeros(n_act, MN, 'single');
    Y_sub_i     = zeros(n_act, MN, 'single');
    dpow_all    = zeros(n_act, MN, 'single');
    P_paths_all = zeros(n_act, 1, 'int32');
    l_taps_all  = zeros(n_act, P_max, 'int32');
    ph_r_all    = zeros(n_act, P_max, MN, 'single');
    ph_i_all    = zeros(n_act, P_max, MN, 'single');
    pha_r_all   = zeros(n_act, P_max, MN, 'single');
    pha_i_all   = zeros(n_act, P_max, MN, 'single');

    for ii = 1:n_act
        k  = active_ids(ii);
        s2 = sig2_act(ii);
        p_rx = p_ref; p_rx.k_max = kmax_fix;
        Y_otfs = squeeze(Y_otfs_all(ii, :, :));

        alpha_raw = alpha_vec(ii);
        bp_flag   = bp_mask(ii);
        ran_flag  = use_nn && ~bp_flag;
        if ~ran_flag
            ch_f = est_gridless(Y_otfs, info_ref, p_rx, s2, max_iter);
        else
            U_cur  = squeeze(U_cur_all(ii, :, :));
            U_gpu  = squeeze(U_gr(ii, :, :)) + 1j * squeeze(U_gi(ii, :, :));
            U_fuse = (1 - alpha_raw) * U_cur + alpha_raw * U_gpu;
            Y_fuse = Y_otfs;
            Y_fuse(rows, :) = fft((U_fuse * xp) .* conj(derot), [], 2) / sqrt(N);
            e_fuse   = xp^2 * sum(abs(U_fuse(:)).^2);
            sig2_den = min(0.05 * s2, 0.012 * e_fuse / (n_l * N));
            sig2_thr = ((1 - alpha_raw)^2) * s2 + (alpha_raw^2) * sig2_den;
            ch_f     = est_gridless(Y_fuse, info_ref, p_rx, sig2_thr, max_iter);
        end
        alpha_mat(k, r_idx)   = alpha_raw;
        bypass_mat(k, r_idx)  = double(bp_flag);
        nn_ran_mat(k, r_idx)  = double(ran_flag);
        used_nn_mat(k, r_idx) = double(ran_flag);

        [y_sub, dp_v, P_f, lt_v, ph_c, pha_c] = matrix_free_otfs_prep_loc(Y_otfs, ch_f, info_ref, M, N, P_max);
        Y_sub_r(ii, :)  = single(real(y_sub));
        Y_sub_i(ii, :)  = single(imag(y_sub));
        dpow_all(ii, :) = single(dp_v);
        P_paths_all(ii) = int32(P_f);
        l_taps_all(ii, :) = lt_v;
        ph_r_all(ii, :, :)  = single(real(ph_c));
        ph_i_all(ii, :, :)  = single(imag(ph_c));
        pha_r_all(ii, :, :) = single(real(pha_c));
        pha_i_all(ii, :, :) = single(imag(pha_c));

        % 无矩阵星座均衡（消除全部稠密矩阵构造！）
        if ~isempty(sym_r1_act{ii}) && (arm_id == 7 || arm_id == 8)
            z_ot = mrc_sic_matrix_free_eq_loc(y_sub, dp_v, P_f, lt_v, ph_c, pha_c, info_ref, s2, 16, 0.55);
            z_cst  = [z_cst; z_ot(:)];
            tx_cst = [tx_cst; sym_r1_act{ii}(:)];
        end
    end

    sig2 = sig2_act;
    save(fullfile(outDir, 'gpu_fuse_pack.mat'), '-v6', ...
        'Y_sub_r', 'Y_sub_i', 'dpow_all', 'P_paths_all', 'l_taps_all', ...
        'ph_r_all', 'ph_i_all', 'pha_r_all', 'pha_i_all', 'didx_0based', 'sig2');
    worker_request_loc(gpuPy,'mrc');
    G = load(fullfile(outDir, 'gpu_mrc_out.mat'));
    llr_act = reshape(double(G.llr_gpu_all), n_act, E_otfs);
    assert(all(isfinite(llr_act(:))));

    for ii = 1:n_act
        k = active_ids(ii);
        ntx(k) = r_idx;
        llr_raw = llr_act(ii, :).';
        scr = scr_act{ii};
        llr_raw(scr == 1) = -llr_raw(scr == 1);
        if r_idx==1, llr_r1(k,:) = llr_score_loc(llr_raw,coded_r1{k}); end
        rec_rv = nrRateRecoverLDPC(llr_raw, K_info, R_otfs, rv, '16QAM', 1);
        if isempty(soft_buf{k}), soft_buf{k} = rec_rv; else, soft_buf{k} = soft_buf{k} + rec_rv; end
        [dec,nit,checks] = nrLDPCDecode(soft_buf{k}, bgn, ldpc_it, 'Algorithm', 'Normalized min-sum');
        iters(k,r_idx) = nit;
        parity(k,r_idx) = all(~checks(:));
        [tb_h, ~] = nrCodeBlockDesegmentLDPC(dec, bgn, K_info + 16);
        [b_hat, crc_e] = nrCRCDecode(tb_h, crc_poly);
        ok_c = (crc_e == 0);
        decoded(k,:) = uint8(b_hat(:).');
        ok_b = isequal(decoded(k,:), bits_mc(k,:));
        ok_d = ok_c && ok_b;
        crc_mat(k, r_idx) = ok_c; bits_eq_mat(k, r_idx) = ok_b; deliv_mat(k, r_idx) = ok_d;
        if ok_c
            crc_ok(k) = true; delivered(k) = ok_d;
            if r_idx == 1, init_ok(k) = ok_d; end
        end
    end
end
end
assert(nnz(sent)==sum(ntx) && all(ntx>0));
out = struct('crc_ok', crc_ok, 'delivered', delivered, 'init_ok', init_ok, 'ntx', ntx, ...
    'decoded_bits',decoded,'iter',iters,'parity',parity,'tx_mask',tx_mask,'snr_mask',snr_mask,'input_crc',input_crc, ...
    'crc_mat',crc_mat,'bits_eq_mat',bits_eq_mat,'deliv_mat',deliv_mat,'llr_r1',llr_r1, ...
    'alpha_r1', alpha_mat(:, 1), 'bypass_r1', bypass_mat(:, 1), ...
    'nn_ran_r1', nn_ran_mat(:, 1), 'used_nn_r1', used_nn_mat(:, 1), ...
    'alpha_mat', alpha_mat, 'bypass_mat', bypass_mat, ...
    'nn_ran_mat', nn_ran_mat, 'used_nn_mat', used_nn_mat, ...
    'max_ring_err', max_ring_err, 'cst_rv0', struct('z', z_cst, 'tx', tx_cst));
end

function H_est = est_ofdm_dmrs_flex_s15(Y_tf, dmrs_seq, dmrs_rows, dmrs_cols, M, N, l_max, W_dop)
n_c = numel(dmrs_cols);
X_p = reshape(dmrs_seq, numel(dmrs_rows), n_c);
H_col = zeros(M, n_c);
for ic = 1:n_c
    h_ls  = Y_tf(dmrs_rows, dmrs_cols(ic)) ./ X_p(:, ic);
    h_tau = ifft(h_ls, numel(dmrs_rows));
    h_tau(l_max + 2 : end) = 0;
    H_col(:, ic) = fft(h_tau, M);
end
if ~isempty(W_dop)
    H_est = (W_dop * (H_col.')).';
else
    H_est = interp1(dmrs_cols,H_col.',1:N,'linear','extrap').';
end
end

function H_diag = compute_true_ofdm_diag_csi_loc(ch, M, N, Ncp)
% 计算真实频域对角 CSI（仅用于定位误差来源诊断，保留接收端物理 ICI）
H_diag = zeros(M, N);
k_ax = (0:M-1).';
for s = 0:N-1
    n_start = s * (M + Ncp);
    n_sym   = (0:M-1).';
    H_s = zeros(M, 1);
    for i = 1:ch.P
        li = ch.l(i); ki = ch.k(i); hi = ch.h(i);
        mean_dop = mean(exp(1j * 2*pi * ki * (n_start + n_sym - li) / (M * N)));
        H_s = H_s + hi * mean_dop * exp(-1j * 2*pi * k_ax * li / M);
    end
    H_diag(:, s + 1) = H_s;
end
end

function [y_sub, dp_v, P_f, lt_v, ph_c, pha_c] = matrix_free_otfs_prep_loc(Y_otfs, ch_f, info_ref, M, N, P_max)
MN = M * N;
n_l = max(ch_f.l(:)) + 1;
if isempty(n_l), n_l = 4; end
n_l = max(n_l, 4);
assert(ch_f.P <= P_max, 'matrix_free_otfs_prep_loc: 检出路径数 %d 超出 P_max=%d', ch_f.P, P_max);
P_f = ch_f.P;
lt_v = zeros(1, P_max, 'int32');
ph_c = zeros(P_max, MN);
pha_c = zeros(P_max, MN);
n_ax = (0 : MN - 1);
g_by_l = zeros(n_l, MN);
for i = 1:P_f
    li = ch_f.l(i);
    lt_v(i) = int32(li);
    ph = ch_f.h(i) * exp(1j * 2*pi * ch_f.k(i) * (n_ax - li) / MN);
    ph_c(i, :)  = ph;
    pha_c(i, :) = conj(ph(mod(n_ax + li, MN) + 1));
    g_by_l(li + 1, :) = g_by_l(li + 1, :) + ph;
end
Xp = zeros(M, N);
Xp(info_ref.lp + 1, info_ref.kp + 1) = info_ref.pilot_amp;
xt_p = reshape(ifft(Xp, [], 2) * sqrt(N), MN, 1);
rt_p = zeros(MN, 1);
for li = 0:(n_l - 1)
    gl = g_by_l(li + 1, :).';
    if any(gl)
        rt_p = rt_p + gl .* circshift(xt_p, li);
    end
end
Yp = fft(reshape(rt_p, M, N), [], 2) / sqrt(N);
y_sub = reshape(Y_otfs - Yp, MN, 1);
g_pow = abs(g_by_l).^2;
base_n = (0:M-1).' + (0:N-1) * M;
dpow_m = zeros(M, 1);
for li = 0:(n_l - 1)
    idx_sh = mod(base_n + li, MN) + 1;
    dpow_m = dpow_m + mean(reshape(g_pow(li + 1,idx_sh(:)),M,N),2);
end
dp_v = repmat(dpow_m, N, 1);
end

function z_eq = mrc_sic_matrix_free_eq_loc(y_sub, dp_v, P_f, lt_v, ph_c, pha_c, info, s2, n_iter, omega)
% 无矩阵稀疏 OTFS-MRC-SIC 均衡（零 1024×1024 矩阵构造）
M = info.M; N = info.N; MN = M * N;
dmask = double(info.data_mask(:));
idn = 1.0 ./ (dp_v + s2);
idp = 1.0 ./ max(dp_v, 1e-6);
r = y_sub(:);
x = zeros(MN, 1);
a16 = [-3, -1, 1, 3] / sqrt(10);

for it = 1:n_iter
    % 伴随匹配 H^H r
    rt = reshape(ifft(reshape(r, M, N), [], 2) * sqrt(N), MN, 1);
    gt = zeros(MN, 1);
    for i = 1:P_f
        li = double(lt_v(i));
        gt = gt + (pha_c(i, :).') .* circshift(rt, -li);
    end
    mf = reshape(fft(reshape(gt, M, N), [], 2) / sqrt(N), MN, 1);
    c = x + mf .* idn;
    % 16QAM 软期望投影
    v_eff = max((s2+0.5*0.65^(it-1)).*idp,1e-4);
    c_re = real(c); c_im = imag(c);
    er = -((c_re - a16).^2) ./ v_eff;
    ei = -((c_im - a16).^2) ./ v_eff;
    pr = exp(er - max(er, [], 2)); pr = pr ./ sum(pr, 2);
    pi_ = exp(ei - max(ei, [], 2)); pi_ = pi_ ./ sum(pi_, 2);
    x_hat = (pr * a16.' + 1j * (pi_ * a16.')) .* dmask;
    dx = omega * (x_hat - x);
    x  = x + dx;
    % 正向残差更新 r = r - H dx
    dt = reshape(ifft(reshape(dx, M, N), [], 2) * sqrt(N), MN, 1);
    ht = zeros(MN, 1);
    for i = 1:P_f
        li = double(lt_v(i));
        ht = ht + (ph_c(i, :).') .* circshift(dt, li);
    end
    r = r - reshape(fft(reshape(ht, M, N), [], 2) / sqrt(N), MN, 1);
end
rt = reshape(ifft(reshape(r, M, N), [], 2) * sqrt(N), MN, 1);
gt = zeros(MN, 1);
for i = 1:P_f
    li = double(lt_v(i));
    gt = gt + (pha_c(i, :).') .* circshift(rt, -li);
end
mf = reshape(fft(reshape(gt, M, N), [], 2) / sqrt(N), MN, 1);
z_all = x + mf .* idp;
z_eq = z_all(info.data_mask(:));
end

function z_eq = mrc_sic_dense_ref_loc(Y, H, info, s2, n_iter, omega)
% 仅用于 S15-1b 单元测试对比参考
didx = find(info.data_mask(:)); pidx = find(info.pilot_mask(:));
y = Y(:) - H(:, pidx) * info.pilot_amp;
Hd = H(:, didx);
dp = sum(abs(Hd).^2, 1).';
r = y; x = zeros(numel(didx), 1);
a16 = [-3, -1, 1, 3] / sqrt(10);
for it = 1:n_iter
    c = x + (Hd' * r) ./ (dp + s2);
    v_eff = max((s2+0.5*0.65^(it-1))./max(dp,1e-6),1e-4);
    er = -((real(c) - a16).^2) ./ v_eff;
    ei = -((imag(c) - a16).^2) ./ v_eff;
    pr = exp(er - max(er, [], 2)); pr = pr ./ sum(pr, 2);
    pi_ = exp(ei - max(ei, [], 2)); pi_ = pi_ ./ sum(pi_, 2);
    x_hat = pr * a16.' + 1j * (pi_ * a16.');
    dx = omega * (x_hat - x);
    x = x + dx;
    r = r - Hd * dx;
end
z_eq = x + (Hd' * r) ./ max(dp, 1e-6);
end

function st = pack_diag_loc(o, K_info, L_samp, T_nat, D_nat)
S = sum(o.delivered); Q = sum(o.ntx); N = numel(o.delivered);
Lv = T_nat + (o.ntx - 1) * D_nat;
st = struct('succ_cnt', S, 'n_blocks', N, 'tot_tx', Q, 'false_ack_cnt', sum(o.crc_ok & ~o.delivered), ...
    'init_pct', 100*mean(o.init_ok), 'fin_pct', 100*mean(o.delivered), ...
    'se_cp', (K_info * S) / (L_samp * Q), 'lat_cap_nat_ms', mean(Lv));
end

function [lo, hi] = bootstrap_pooled_se_loc(S_v, Q_v, K_info, L_samp, n_boot, seed)
rng(seed, 'twister');
nt = numel(S_v);
idx = randi(nt, nt, n_boot);
Sb = sum(S_v(idx), 1);
Qb = sum(Q_v(idx), 1);
se_b = (K_info * Sb) ./ (L_samp * Qb);
qs = quantile(se_b, [0.025, 0.975]);
lo = qs(1); hi = qs(2);
end

function [dp, lo, hi] = bootstrap_paired_se_diff_loc(Sa, Qa, La, Sb, Qb, Lb, K_info, n_boot, seed)
dp = (K_info * sum(Sa)) / (La * sum(Qa)) - (K_info * sum(Sb)) / (Lb * sum(Qb));
rng(seed, 'twister');
nt = numel(Sa);
idx = randi(nt, nt, n_boot);
sea = (K_info * sum(Sa(idx), 1)) ./ (La * sum(Qa(idx), 1));
seb = (K_info * sum(Sb(idx), 1)) ./ (Lb * sum(Qb(idx), 1));
qs = quantile(sea - seb, [0.025, 0.975]);
lo = qs(1); hi = qs(2);
end

function res = stratified_bootstrap_rel_loc(sc_list, a1, L1, a2, L2, K_info, n_boot, seed)
rng(seed, 'twister');
S1_b = zeros(1, n_boot); Q1_b = zeros(1, n_boot);
S2_b = zeros(1, n_boot); Q2_b = zeros(1, n_boot);
S1_0 = 0; Q1_0 = 0; S2_0 = 0; Q2_0 = 0;
for i = 1:numel(sc_list)
    s1 = sc_list{i}.S_traj(:, a1); q1 = sc_list{i}.Q_traj(:, a1);
    s2 = sc_list{i}.S_traj(:, a2); q2 = sc_list{i}.Q_traj(:, a2);
    S1_0 = S1_0 + sum(s1); Q1_0 = Q1_0 + sum(q1);
    S2_0 = S2_0 + sum(s2); Q2_0 = Q2_0 + sum(q2);
    nt = numel(s1);
    idx = randi(nt, nt, n_boot);
    S1_b = S1_b + sum(s1(idx), 1); Q1_b = Q1_b + sum(q1(idx), 1);
    S2_b = S2_b + sum(s2(idx), 1); Q2_b = Q2_b + sum(q2(idx), 1);
end
se1_0 = (K_info * S1_0) / (L1 * Q1_0);
se2_0 = (K_info * S2_0) / (L2 * Q2_0);
se1_b = (K_info * S1_b) ./ (L1 * Q1_b);
se2_b = (K_info * S2_b) ./ (L2 * Q2_b);
rel_b = 100 * (se1_b ./ se2_b - 1.0);
abs_b = se1_b - se2_b;
q_rel = quantile(rel_b, [0.025, 0.975]);
q_abs = quantile(abs_b, [0.025, 0.975]);
res = struct('se1', se1_0, 'se2', se2_0, ...
    'abs_diff', se1_0 - se2_0, 'abs_lo', q_abs(1), 'abs_hi', q_abs(2), ...
    'rel_pct', 100*(se1_0/se2_0 - 1.0), 'rel_lo', q_rel(1), 'rel_hi', q_rel(2));
end

function agg = compute_pooled_s15_loc(sc_list, arm_keys, K_info, MN, L_ofdm_s, L_otfs_s, T_otfs_ms, T_ofdm_ms, D_otfs_ms, D_ofdm_ms)
agg = struct();
n_sc = numel(sc_list);
for ia = 1:numel(arm_keys)
    ak = arm_keys{ia};
    is_ofdm = (ia <= 4);
    L_s = is_ofdm * L_ofdm_s + (~is_ofdm) * L_otfs_s;
    T_n = is_ofdm * T_ofdm_ms + (~is_ofdm) * T_otfs_ms;
    D_n = is_ofdm * D_ofdm_ms + (~is_ofdm) * D_otfs_ms;
    S_tot = 0; Q_tot = 0; N_tot = 0;
    se_eq = 0; lat_nat_eq = 0;
    for i = 1:n_sc
        a = sc_list{i}.arms.(ak);
        S_tot = S_tot + a.succ_cnt;
        Q_tot = Q_tot + a.tot_tx;
        N_tot = N_tot + sc_list{i}.n_blocks;
        se_eq = se_eq + a.se_cp;
        lat_nat_eq = lat_nat_eq + a.lat_cap_nat_ms;
    end
    ntx_m = Q_tot / N_tot;
    agg.(ak) = struct( ...
        'succ_tot', S_tot, 'n_blocks_tot', N_tot, 'tot_tx', Q_tot, ...
        'fin_pct', 100 * S_tot / N_tot, 'ntx_mean', ntx_m, 'retx_mean', ntx_m - 1.0, ...
        'se_cp_pooled', (K_info * S_tot) / (L_s * Q_tot), 'se_cp_equal_sc', se_eq / n_sc, ...
        'se_grid_pooled', (K_info * S_tot) / (MN * Q_tot), ...
        'lat_cap_norm_ms', T_otfs_ms + (ntx_m - 1.0) * D_otfs_ms, ...
        'lat_cap_nat_ms',  T_n       + (ntx_m - 1.0) * D_n, ...
        'lat_cap_nat_equal_sc_ms', lat_nat_eq / n_sc);
end
end

function sw = run_bypass_sweep_verify_loc(s2_5f,s2_reg,kappa_base,thr,x_chk,worker,outDir)
% Exercise the strict comparator and actual GPU dispatch on archived inputs.
snr_up = [22 26 30 34 37 38 40 42 45];
snr_seq = [snr_up fliplr(snr_up(1:end-1))];
kappas = [kappa_base 8.5]; svars = [s2_5f s2_reg];
models = {'stage15_5f_sup_best.pt','stage15_5f_reg_best.pt'};
sw = struct('alpha_threshold',thr,'strict_less_than',true,'hysteresis_in_s15',false,...
    'boundary_eq_bypass',double(bypass_loc(thr,thr)),...
    'thr_snrp_5f_dB_k4_k8p5',-10*log10(thr/(1-thr)*kappas*s2_5f),...
    'thr_snrp_reg_dB_k4_k8p5',-10*log10(thr/(1-thr)*kappas*s2_reg));
for im = 1:2
    for kap = kappas
        v = 10.^(-snr_seq/10);
        a = [v./(v+kap*svars(im)) thr-eps(thr) thr thr+eps(thr)];
        idx = find(~bypass_loc(a,thr));
        assert(isequal(bypass_loc(a(end-2:end),thr),logical([1 0 0])));
        X_jepa_all = repmat(reshape(x_chk(1:4,:,:,:),1,4,4,5,16),numel(idx),1,1,1,1);
        save(fullfile(outDir,'gpu_tx_pack.mat'),'X_jepa_all','-v7');
        worker_request_loc(worker,models{im});
        J = load(fullfile(outDir,'gpu_jepa_out.mat'));
        assert(size(J.U_jepa_gpu_r,1)==numel(idx) && all(isfinite(J.U_jepa_gpu_r(:))) && all(isfinite(J.U_jepa_gpu_i(:))));
        ran = false(size(a)); ran(idx) = true;
        raw = squeeze(X_jepa_all(1,:,1,:,:)); raw = squeeze(raw(:,end,:));
        fused = repmat(reshape(raw,1,4,16),numel(a),1,1);
        fused(idx,:,:) = fused(idx,:,:) + reshape(a(idx),[],1,1).*(J.U_jepa_gpu_r-fused(idx,:,:));
        used = squeeze(any(any(fused~=reshape(raw,1,4,16),3),2)).';
        assert(isequal(used,ran));
        names = {'sup','reg'};
        field = sprintf('%s_k%d',names{im},round(10*kap));
        sw.(field) = struct('snr_p_dB',snr_seq,'alpha',a,'bypass',~ran,'nn_ran',ran,'used_nn',used,...
            'last_three','threshold minus eps, equal, plus eps');
    end
end
end

function b = bypass_loc(alpha,thr)
b = alpha < thr;
end

function tp = run_twopath_resolution_diag_loc(p_ref, info_ref, max_iter)
% 一审 §3：同延双径在不同多普勒间距 Δk 与功率比下的 SI-NOMP 检出率、条件数与频率误差
rng(20261530, 'twister');
dks = [0.25, 0.50, 0.75, 1.00, 1.50];
prs = [0, 6, 12];
n_mc = 40;
% Repeat the same design at three SNRs.
M = p_ref.M; N = p_ref.N; Ncp = p_ref.Ncp;
p_rx = p_ref; p_rx.k_max = 2;
ns = (0:N-1).';
rows_out = [];
for snr = [7 13 19]
s2 = 10^(-snr/10);
for dk = dks
    for pr = prs
        A2 = exp(1j * 2*pi * ns * [0, dk] / N) / sqrt(N);
        c2 = cond(A2);
        n_det2 = 0; err_k = []; n_false = 0; tol = min(0.15,dk/3);
        for it = 1:n_mc
            k1 = -0.5 * dk + 0.2 * (2*rand() - 1);
            k2 = k1 + dk;
            p1 = 1 / (1 + 10^(-pr/10)); p2 = 1 - p1;
            ch = struct('P', 2, 'l', [0; 0], 'k', [k1; k2], ...
                'h', [sqrt(p1)*exp(1j*2*pi*rand()); sqrt(p2)*exp(1j*2*pi*rand())]);
            X0 = dd_assemble(zeros(info_ref.n_data, 1), info_ref);
            Y0 = otfs_demod(add_awgn(apply_channel(otfs_mod(X0, Ncp), ch, M, N, Ncp), s2), M, N, Ncp);
            ch_h = est_gridless(Y0, info_ref, p_rx, s2, max_iter);
            kh0 = sort(ch_h.k(ch_h.l == 0));
            % Disjoint tolerance bands enforce distinct, one-to-one matches.
            d1 = min([abs(kh0(:)-k1);inf]); d2 = min([abs(kh0(:)-k2);inf]);
            hits = double(d1<=tol)+double(d2<=tol);
            n_false = n_false + (ch_h.P>hits);
            if hits==2
                n_det2 = n_det2+1;
                err_k(end+1) = (d1+d2)/2; %#ok<AGROW>
            end
        end
        rows_out = [rows_out; struct('delta_k', dk, 'pow_ratio_dB', pr, 'cond_2path', c2, ...
            'snr_dB',snr,'tolerance',tol,'any_spurious_pct',100*n_false/n_mc,...
            'both_detected_pct',100*n_det2/n_mc,'mean_k_err',mean([err_k NaN],'omitnan'))]; %#ok<AGROW>
    end
end
end
tp = struct('snr_dB',[7 13 19],'n_mc_per_cell',n_mc,'results',rows_out);
end

function kd = run_jpeg_s15_4arm_loc(root, outDir, p_ref, info_ref, didx_0based, rows, derot, xp, n_l, W_win, ...
    mask_pub2, data_pub2, seq_pub2, mask_4uni, data_4uni, seq_4uni, dmrs_rows, cols_pub2, cols_4uni, ...
    E_pub2, E_4uni, E_otfs, K_info, R_pub2, R_4uni, R_otfs, bgn, crc_poly, ldpc_it, rv_seq, ...
    Tsym_ofdm, T_otfs_ms, T_ofdm_ms, D_otfs_ms, D_ofdm_ms, L_otfs_s, L_ofdm_s, ...
    kmax_fix, sigma2_5f, kappa_base, alpha_bp_in, max_iter, P_max, pyExe, gpuPy)
% Stage 15 新时间线 + 新加扰 + 新 5F 纯监督模型下的 4 路 JPEG 图像传输仿真（独立轨迹）
tx_jpg = fullfile(root, 'demo', 'samples', 'user_custom_2.jpg');
fid = fopen(tx_jpg, 'rb'); raw_u8 = fread(fid, Inf, 'uint8=>uint8'); fclose(fid);
n_bytes = numel(raw_u8);
% 纯基础 MATLAB 字节<->比特转换（零 Communications Toolbox 依赖）
bits_mat = zeros(n_bytes, 8);
for bi_c = 1:8
    bits_mat(:, bi_c) = double(bitget(raw_u8, 9 - bi_c));
end
bits_all = reshape(bits_mat.', [], 1);
n_blk = ceil(numel(bits_all) / K_info);
bits_pad = [bits_all; zeros(n_blk * K_info - numel(bits_all), 1)];
bits_mc = uint8(reshape(bits_pad, K_info, n_blk).');
enc_mc = cell(n_blk, 1);
for k = 1:n_blk
    enc_mc{k} = nrLDPCEncode(nrCodeBlockSegmentLDPC(nrCRCEncode(double(bits_mc(k, :).'), crc_poly), bgn), bgn);
end

% 合成双站 350 km/h @ 13 dB（与图 8 上排星座采用同一配置，轨迹独立）
n_traj_k = ceil(n_blk / 16);
N_FPT = 16; max_tx = 4; L_tr = 4 + N_FPT * max_tx;
slot_mat = zeros(N_FPT, max_tx);
for k = 1:N_FPT
    bat = floor((k-1)/4); proc = mod(k-1, 4); t0 = 4 + bat*16 + proc + 1;
    for r = 1:max_tx, slot_mat(k, r) = t0 + 4*(r-1); end
end
tr_id = floor((0:n_blk-1).' / 16) + 1;
tb_loc = mod((0:n_blk-1).', 16) + 1;

p_sc = sys_params('frac_doppler', true, 'v_kmh', 350, 'pilot_dB', 10);
M = p_ref.M; N = p_ref.N; Ncp = p_ref.Ncp;
ch_ot_t = cell(n_traj_k, 1); ch_of_t = cell(n_traj_k, 1);
snr_m = repmat(13.0, n_traj_k, L_tr);
W_ph = cell(n_traj_k, L_tr); U_bg = cell(n_traj_k, 1);
s2_13 = 10^(-13.0 / 10);
for itj = 1:n_traj_k
    opts_o = struct('a0_ms2',0.40,'jerk_ms3',0.50,'d0_m',50,'rho_nlos',0.992);
    rng(33000000+itj,'twister');
    [ch_ot_t{itj},ch_of_t{itj}] = gen_shared_clock_pair(p_sc,L_tr,'hst_sfn',opts_o,L_otfs_s,L_ofdm_s);
    Us = zeros(L_tr, n_l, N);
    for tt = 1:L_tr
        rng(202615500 + 9*100000 + itj*100 + tt,'twister');
        w_tt = sqrt(s2_13/2) * (randn(L_otfs_s, 1) + 1j*randn(L_otfs_s, 1));
        W_ph{itj, tt} = w_tt;
        d_bg = zeros(info_ref.n_data,1);
        Yb = otfs_demod(apply_channel(otfs_mod(dd_assemble(d_bg, info_ref), Ncp), ch_ot_t{itj}{tt}, M, N, Ncp) + w_tt, M, N, Ncp);
        Us(tt, :, :) = ((ifft(Yb(rows, :), [], 2) * sqrt(N)) .* derot) / xp;
    end
    U_bg{itj} = Us;
end

o_p2 = run_ofdm16_arm_s15(enc_mc, bits_mc, ch_of_t, snr_m, tr_id, tb_loc, slot_mat, ...
    mask_pub2, data_pub2, seq_pub2, dmrs_rows, cols_pub2, M, N, Ncp, p_ref.l_max, ...
    E_pub2, K_info, R_pub2, bgn, crc_poly, ldpc_it, rv_seq, 'linear', 350, p_ref.fc, Tsym_ofdm, 0.0, false, 9);
o_4l = run_ofdm16_arm_s15(enc_mc, bits_mc, ch_of_t, snr_m, tr_id, tb_loc, slot_mat, ...
    mask_4uni, data_4uni, seq_4uni, dmrs_rows, cols_4uni, M, N, Ncp, p_ref.l_max, ...
    E_4uni, K_info, R_4uni, bgn, crc_poly, ldpc_it, rv_seq, 'linear', 350, p_ref.fc, Tsym_ofdm, 0.0, false, 9);
o_4d = run_ofdm16_arm_s15(enc_mc, bits_mc, ch_of_t, snr_m, tr_id, tb_loc, slot_mat, ...
    mask_4uni, data_4uni, seq_4uni, dmrs_rows, cols_4uni, M, N, Ncp, p_ref.l_max, ...
    E_4uni, K_info, R_4uni, bgn, crc_poly, ldpc_it, rv_seq, '2tone', 350, p_ref.fc, Tsym_ofdm, 0.0, false, 9);
o_ot = run_otfs16_arm_s15(enc_mc, bits_mc, ch_ot_t, snr_m, W_ph, U_bg, tr_id, tb_loc, slot_mat, ...
    kmax_fix, p_ref, info_ref, didx_0based, rows, derot, xp, n_l, W_win, ...
    E_otfs, K_info, R_otfs, bgn, crc_poly, ldpc_it, rv_seq, ...
    'neural_5f', 'stage15_5f_sup_best.pt', sigma2_5f, kappa_base, alpha_bp_in, max_iter, P_max, pyExe, gpuPy, outDir, 9, 7, 0.0);

% Retain actual final decoded bits even when the CRC fails.
arms_k = {'pub2', 'fgr4_lin', 'fgr4_dop', 'otfs_5f_sup'};
outs_k = {o_p2, o_4l, o_4d, o_ot};
Ls_k   = [L_ofdm_s, L_ofdm_s, L_ofdm_s, L_otfs_s];
Ts_k   = [T_ofdm_ms, T_ofdm_ms, T_ofdm_ms, T_otfs_ms];
Ds_k   = [D_ofdm_ms, D_ofdm_ms, D_ofdm_ms, D_otfs_ms];
kd = struct('scene', '合成双站 (350 km/h @ 13 dB)', 'n_bytes', n_bytes, 'n_blocks', n_blk, ...
    'tx_file', 'user_custom_2.jpg', 'rx_bytes_map', struct());
copyfile(tx_jpg, fullfile(outDir, 'user_custom_2.jpg'));
for j = 1:4
    oj = outs_k{j}; ak = arms_k{j};
    b_rx = oj.decoded_bits;
    assert(all(all(b_rx(oj.delivered,:)==bits_mc(oj.delivered,:))));
    kd.rx_bytes_map.(ak) = [double(oj.init_ok) double(oj.crc_ok) double(oj.delivered) double(oj.ntx)];
    b_flat = reshape(b_rx.', [], 1);
    b_8 = reshape(double(b_flat(1 : n_bytes*8)), 8, []).';
    u8_rx = uint8(b_8 * [128; 64; 32; 16; 8; 4; 2; 1]);
    fn_rx = sprintf('rx_jpeg_s15_%s.jpg', ak);
    f_o = fopen(fullfile(outDir, fn_rx), 'wb'); fwrite(f_o, u8_rx, 'uint8'); fclose(f_o);
    b_err = sum(u8_rx ~= raw_u8);
    Lv = Ts_k(j) + (oj.ntx - 1) * Ds_k(j);
    kd.(ak) = struct('file', fn_rx, 'succ_cnt', sum(oj.delivered), 'init_pct', 100*mean(oj.init_ok), ...
        'fin_pct', 100*mean(oj.delivered), 'byte_err', b_err, 'exact_match', (b_err == 0), ...
        'se_cp', (K_info * sum(oj.delivered)) / (Ls_k(j) * sum(oj.ntx)), ...
        'lat_cap_nat_ms', mean(Lv));
end
fprintf('  [JPEG Stage 15 双站350四路] 2列=%d/%d | 4列线=%d/%d | 4列双频=%d/%d | OTFS-5F纯监督=%d/%d (错%d B)\n', ...
    kd.pub2.succ_cnt, n_blk, kd.fgr4_lin.succ_cnt, n_blk, kd.fgr4_dop.succ_cnt, n_blk, kd.otfs_5f_sup.succ_cnt, n_blk, kd.otfs_5f_sup.byte_err);
end

function st = calc_evm_stats(c)
z = c.z(:); tx = c.tx(:);
err = abs(z - tx);
rms_tx = sqrt(mean(abs(tx).^2));
st = struct('n_sym', numel(z), ...
    'rms_pct', 100 * sqrt(mean(err.^2)) / max(rms_tx, 1e-12), ...
    'med_pct', 100 * median(err), ...
    'p90_pct', 100 * quantile(err, 0.90), ...
    'oob_pct', 100 * mean(abs(real(z)) > 1.55 | abs(imag(z)) > 1.55));
end

function tc = tinv_975_loc(df)
x = betaincinv(0.05,df/2,0.5);
tc = sqrt(df*(1-x)/x);
end

function Yc = cancel_two_tone_ici_loc(Y,H,A,nu0,Ts,mask,pilots,s2)
% Parallel cancellation using only the same fitted two-tone diagonal model.
% Divide each tone by the mean intra-symbol phase, then synthesize off-diagonal ICI.
M = size(Y,1);
B = exp(2j*pi*nu0*Ts*(0:M-1).'*[1 -1]);
B = B./mean(B,1);
C = (A\H.').';
Yc = Y;
for it = 1:2
    X = conj(H).*Yc./(abs(H).^2+s2);
    X = (min(3,max(-3,2*round((real(X)*sqrt(10)-1)/2)+1))+...
        1j*min(3,max(-3,2*round((imag(X)*sqrt(10)-1)/2)+1)))/sqrt(10);
    X(mask) = pilots;
    ici = zeros(size(X));
    for tone = 1:2
        Z = (C(:,tone)*A(:,tone).').*X;
        ici = ici + fft((B(:,tone)-1).*ifft(Z,[],1),[],1);
    end
    Yc = Y-ici;
end
end

function layouts = validate_layout_loc(p,Ts,uni,nonu)
% Independent channel-only validation. Never consult the test TBs to select a layout.
layouts = struct();
for v = [350 500]
    ps = sys_params('frac_doppler',true,'v_kmh',v);
    H = zeros(p.N,80);
    rng(35000000+v,'twister');
    for it = 1:80
        tr = gen_dd_channel_seq(ps,1,'hst_sfn',struct());
        ch = tr{1};
        H(:,it) = exp(2j*pi*(0:p.N-1).'*Ts*ch.k.'*p.dopp_res)*ch.h;
    end
    for pct = [95 100 105]
        A = exp(2j*pi*(0:p.N-1).'*Ts*ps.nu_max*(pct/100)*[1 -1]);
        for ix = 1:2
            cols = uni; nm = 'uni';
            if ix==2, cols=nonu; nm='nonu'; end
            Ap = A(cols,:); W = A*pinv(Ap);
            mse = norm(W*H(cols,:)-H,'fro')^2/numel(H)+10^(-13/10)*norm(W,'fro')^2/p.N;
            layouts.(sprintf('v%d_%s_pct%d',v,nm,pct)) = struct('cond',cond(Ap),'G',norm(W,'fro')^2/p.N,'validation_mse',mse);
        end
    end
end
end

function worker = start_worker_loc(exe,script,folder)
cmd = java.util.ArrayList();
for a = {exe,'-u','-X','utf8',script,folder}, cmd.add(java.lang.String(a{1})); end
pb = java.lang.ProcessBuilder(cmd);
pb.redirectErrorStream(true);
worker.proc = pb.start();
worker.reader = java.io.BufferedReader(java.io.InputStreamReader(worker.proc.getInputStream(),'UTF-8'));
worker.sender = java.io.PrintWriter(worker.proc.getOutputStream(),true);
worker_request_loc(worker,'');
end

function worker_request_loc(worker,job)
token = 'READY';
if ~isempty(job)
    worker.sender.println(java.lang.String(job));
    token = 'DONE';
end
while true
    line = worker.reader.readLine();
    assert(~isempty(line) || worker.proc.isAlive(),'GPU worker exited unexpectedly');
    if strcmp(char(line),token), return; end
    if ~startsWith(char(line),'S15_'), fprintf('%s\n',char(line)); end
end
end

function stop_worker_loc(worker)
worker.sender.println('quit');
worker.sender.close();
worker.reader.close();
end

function h = text_sha_loc(file)
txt = strrep(fileread(file),sprintf('\r\n'),sprintf('\n'));
md = java.security.MessageDigest.getInstance('SHA-256');
md.update(typecast(unicode2native(txt,'UTF-8'),'int8'));
h = lower(reshape(dec2hex(typecast(md.digest(),'uint8'),2).',1,[]));
end

function score = llr_score_loc(llr,cw)
s = double(llr(:)).*(1-2*double(cw(:)));
score = [numel(s),sum(s<0)+0.5*sum(s==0),sum(log1p(exp(-s))/log(2)),sum(1./(1+exp(abs(s))))];
end

function llr = qam16_3gpp_llr_loc(z, v)
z = z(:); inv_v = 1 ./ max(v(:), 1e-4);
a = [-3, -1, 1, 3] / sqrt(10);
zr = real(z); zi = imag(z);
er0 = -((zr - a(1)).^2) .* inv_v; er1 = -((zr - a(2)).^2) .* inv_v;
er2 = -((zr - a(3)).^2) .* inv_v; er3 = -((zr - a(4)).^2) .* inv_v;
ei0 = -((zi - a(1)).^2) .* inv_v; ei1 = -((zi - a(2)).^2) .* inv_v;
ei2 = -((zi - a(3)).^2) .* inv_v; ei3 = -((zi - a(4)).^2) .* inv_v;
lse2 = @(x, y) max(x, y) + log(1 + exp(-abs(x - y)));
llr = zeros(4 * numel(z), 1);
llr(1:4:end) = max(min(lse2(er2, er3) - lse2(er0, er1), 60), -60);
llr(2:4:end) = max(min(lse2(ei2, ei3) - lse2(ei0, ei1), 60), -60);
llr(3:4:end) = max(min(lse2(er1, er2) - lse2(er0, er3), 60), -60);
llr(4:4:end) = max(min(lse2(ei1, ei2) - lse2(ei0, ei3), 60), -60);
end
