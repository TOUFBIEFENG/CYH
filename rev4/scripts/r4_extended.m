function r4_extended(job)
part_id=4;
t_all0    = tic;
rev3Root  = 'D:\otfs_jepa_v2_rev4_tvt';
rev2Root  = 'D:\otfs_jepa_v2_rev2';
cleanRoot = 'D:\otfs_jepa_hsr_clean';

addpath(fullfile(cleanRoot, 'src', 'matlab_phy', 'utils'), ...
        fullfile(cleanRoot, 'src', 'matlab_phy', 'modulation'), ...
        fullfile(cleanRoot, 'src', 'matlab_phy', 'channel'), ...
        fullfile(cleanRoot, 'src', 'matlab_phy', 'estimation'), ...
        fullfile(cleanRoot, 'src', 'matlab_phy', 'detection'));

cfg=jsondecode(fileread(fullfile(rev3Root,'work',[job '.json']))); workDir=fullfile(rev3Root,'work',job);
resDir=fullfile(rev3Root,'results','link',job);
ftDir   = fullfile('D:\otfs_jepa_v2_rev3_dejepa', 'results', 'finetune');
if ~exist(workDir, 'dir'), mkdir(workDir); end
if ~exist(resDir,  'dir'), mkdir(resDir);  end
auditJsonl = fullfile(workDir, 'worker_load_audit.jsonl');
assert(~isfile(auditJsonl));

% Frozen OpenCL Fixed MRC kernel & Ref checkpoint strict SHA-256
clPath = fullfile(cleanRoot, 'src', 'kernels', 'otfs_sparse_mrc_16qam_fused.cl');
clSha  = file_sha256_chunked(clPath);
mrcCmd = sprintf('mrc_fixed|%s|%s', clPath, clSha);

refCkpt = fullfile(cleanRoot, 'weights', 'stage15_5f_sup_best.pt');
refShaExpected = '7f4649bcf71d4b63c7f6e6b06ce61014b099f42c38606b570406ed98c7338b06';
refSha = file_sha256_chunked(refCkpt);
assert(strcmpi(refSha, refShaExpected), sprintf('Frozen Ref SHA mismatch: %s', refSha));
shared_s2 = 0.00038761517498642206;

% Build arm manifest
arm_keys = {}; arm_ckpts = {}; arm_shas = {}; arm_kinds = {}; arm_s2 = []; arm_modes = {}; arm_meta = {};

assert(strcmp(clSha,cfg.kernel))
for ia=1:numel(cfg.arms)
    if iscell(cfg.arms), a=cfg.arms{ia}; else, a=cfg.arms(ia); end
    arm_keys{ia}=a.name; arm_ckpts{ia}=a.path; arm_shas{ia}=a.sha; arm_kinds{ia}=a.kind;
    assert(strcmp(file_sha256_chunked(a.path),a.sha))
    arm_s2(ia)=a.sigma;arm_modes{ia}=a.mode;
    arm_meta{ia}=struct('arm',a.name,'protocol','U','fusion_mode',a.mode,'seed_idx',a.seed,'calib_rule',a.rule);
end
N_ARM = numel(arm_keys);

pyExe = fullfile(cleanRoot, '.venv', 'Scripts', 'python.exe');
gpuPy = start_worker_loc(pyExe, fullfile(rev3Root, 'scripts', 'r4_worker.py'), workDir);
cleanWorker = onCleanup(@() stop_worker_loc(gpuPy)); %#ok<NASGU>

K_info = 1760; crc_poly = '16'; bgn = 2; ldpc_it = 25; rv_seq = [0, 2, 3, 1]; max_tx = 4;
p_ref = sys_params('frac_doppler', true, 'pilot_dB', 10);
M = p_ref.M; N = p_ref.N; Ncp = p_ref.Ncp; MN = M * N;
Fs_Hz = M * 15e3; L_otfs_s = MN + Ncp; L_ofdm_s = N * (M + Ncp);
T_otfs_ms = L_otfs_s / Fs_Hz * 1e3; D_otfs_ms = 4.0 * T_otfs_ms;

info_ref = dd_layout(p_ref);
didx = find(info_ref.data_mask(:)); didx_0based = int32(didx - 1);
E_otfs = info_ref.n_data * 4; R_otfs = K_info / E_otfs;
n_l = p_ref.l_max + 1; rows = (info_ref.lp : info_ref.lp + p_ref.l_max) + 1;
derot = exp(-1j * 2 * pi * info_ref.kp * (0:N-1) / N); xp = info_ref.pilot_amp; kmax_fix = 2;

W_win = 5; n_pre = 4; N_FPT = 16; L_traj_tot = 68;
slot_mat = zeros(N_FPT, max_tx);
for k = 1:N_FPT
    bat = floor((k-1)/4); proc = mod(k-1, 4); t0 = n_pre + bat*16 + proc + 1;
    for r = 1:max_tx, slot_mat(k, r) = t0 + 4*(r-1); end
end

sc_cfg = { ...
    struct('id', 1, 'key', 'static_0',    'v', 0,   'mode', 'static',          'snr', 14.0, 'drop', false, 'n_traj', 20, 'opts', struct()), ...
    struct('id', 2, 'key', 'viaduct_350', 'v', 350, 'mode', 'zhengxi_viaduct', 'snr', 13.0, 'drop', false, 'n_traj', 20, 'opts', struct('a0_ms2',  0.25, 'jerk_ms3',  0.30, 'd0_m', 50, 'K_dB', 4.16, 'rho_nlos', 0.992)), ...
    struct('id', 3, 'key', 'hst_sfn_350', 'v', 350, 'mode', 'hst_sfn',         'snr', 13.0, 'drop', false, 'n_traj', 40, 'opts', struct('a0_ms2',  0.40, 'jerk_ms3',  0.50, 'd0_m', 50, 'K_dB', [],   'rho_nlos', 0.992)), ...
    struct('id', 4, 'key', 'cutting_350', 'v', 350, 'mode', 'zhengxi_cutting', 'snr', 13.0, 'drop', true,  'n_traj', 20, 'opts', struct('a0_ms2', -0.75, 'jerk_ms3', -0.60, 'd0_m', 25, 'K_dB', 1.50, 'rho_nlos', 0.992)), ...
    struct('id', 5, 'key', 'eva_400',     'v', 400, 'mode', 'eva_seq',         'snr', 14.0, 'drop', false, 'n_traj', 20, 'opts', struct('a0_ms2', -1.10, 'jerk_ms3',  0.85, 'd0_m', [], 'K_dB', [],   'rho_nlos', 0.992)), ...
    struct('id', 6, 'key', 'hst_sfn_500', 'v', 500, 'mode', 'hst_sfn',         'snr', 13.0, 'drop', false, 'n_traj', 20, 'opts', struct('a0_ms2',  0.40, 'jerk_ms3',  0.50, 'd0_m', 50, 'K_dB', [],   'rho_nlos', 0.992))  ...
};
N_SC = numel(sc_cfg);
for ix=1:6
 sc_cfg{ix}.n_traj=cfg.counts(ix);
 if cfg.snr>0, sc_cfg{ix}.snr=cfg.snr;sc_cfg{ix}.drop=false;end
end
fid_diag=fopen(fullfile(resDir,'frames.csv'),'w');
fprintf(fid_diag,'scene,method,tr,tb,r,frame,s2,alpha,bypass,threshold,P,empty,falsepaths,strong,miss,energy,raw,net,fused,cross,bits,errors,bcesum,crc,ok,pilotgap\n');

t_drop_lo = 24 * T_otfs_ms * 1e-3; t_drop_hi = 43 * T_otfs_ms * 1e-3;

trajCsvPath = fullfile(resDir, sprintf('r4_bg2_part%d_per_trajectory.csv', part_id));
tbCsvPath   = fullfile(resDir, sprintf('r4_bg2_part%d_per_tb.csv', part_id));
fid_traj = fopen(trajCsvPath, 'w', 'n', 'UTF-8');
fprintf(fid_traj, 'scene_id,scene_key,traj_id,method,arm,protocol,fusion_mode,seed_idx,S,Q\n');
fid_tb = fopen(tbCsvPath, 'w', 'n', 'UTF-8');
fprintf(fid_tb, 'scene_id,scene_key,traj_id,tb_id,method,arm,protocol,fusion_mode,seed_idx,start_frame,end_frame,n_tx,crc_ok,delivered,init_ok\n');

sc_res = cell(N_SC, 1);
fprintf('\n===== REV3 PHASE 3 BG2 PART %d (6 Scenarios x %d Arms, STRICT Stage 15 Fixed MRC) =====\n', part_id, N_ARM);
for isc = 1:N_SC
    sc = sc_cfg{isc}; t_sc = tic;
    N_TRAJ = sc.n_traj; N_MC = N_TRAJ * N_FPT;
    p_sc = sys_params('frac_doppler', true, 'v_kmh', sc.v, 'pilot_dB', 10);

    ch_otfs_trajs = cell(N_TRAJ, 1); snr_otfs_mat = zeros(N_TRAJ, L_traj_tot);
    W_phys_otfs = cell(N_TRAJ, L_traj_tot); U_bg_trajs = cell(N_TRAJ, 1);
    enc_mc = cell(N_MC, 1); bits_mc = zeros(N_MC, K_info, 'uint8');
    tr_id_mc = zeros(N_MC, 1); tb_loc_mc = zeros(N_MC, 1);

    for itj = 1:N_TRAJ
        sd_ch = cfg.offset + 31000000 + isc * 1000 + itj;
        if isfield(cfg,'ood') && cfg.ood
            rng(sd_ch,'twister');
            ch_otfs_trajs{itj}=r4_ood(p_sc,L_traj_tot,sc.v);
            t_ot=(0:L_traj_tot-1)*T_otfs_ms*1e-3;
        elseif strcmp(sc.mode, 'static')
            rng(sd_ch, 'twister'); ch0 = gen_dd_channel(p_ref); ch0.k(:) = 0; ch0.nu(:) = 0;
            ch_otfs_trajs{itj} = repmat({ch0}, L_traj_tot, 1);
            t_ot = (0:L_traj_tot-1) * T_otfs_ms * 1e-3;
        else
            rng(sd_ch, 'twister');
            [ch_otfs_trajs{itj}, ~] = gen_shared_clock_pair(p_sc, L_traj_tot, sc.mode, sc.opts, L_otfs_s, L_ofdm_s);
            t_ot = (0:L_traj_tot-1) * L_otfs_s / Fs_Hz;
        end
        snr_ot = repmat(sc.snr, 1, L_traj_tot);
        if sc.drop, snr_ot(t_ot >= t_drop_lo - 1e-12 & t_ot <= t_drop_hi + 1e-12) = 11.5; end
        snr_otfs_mat(itj, :) = snr_ot;

        U_s = zeros(L_traj_tot, n_l, N);
        for tt = 1:L_traj_tot
            s2_tt = 10^(-snr_ot(tt) / 10);
            rng(cfg.offset+202615500 + isc * 100000 + itj * 100 + tt, 'twister');
            w_tt = sqrt(s2_tt / 2) * (randn(L_otfs_s, 1) + 1j * randn(L_otfs_s, 1));
            W_phys_otfs{itj, tt} = w_tt;
            d_bg = zeros(info_ref.n_data, 1);
            r_bg = apply_channel(otfs_mod(dd_assemble(d_bg, info_ref), Ncp), ch_otfs_trajs{itj}{tt}, M, N, Ncp) + w_tt;
            Y_bg = otfs_demod(r_bg, M, N, Ncp);
            U_s(tt, :, :) = ((ifft(Y_bg(rows, :), [], 2) * sqrt(N)) .* derot) / xp;
        end
        U_bg_trajs{itj} = U_s;

        rng(cfg.offset+32000000 + isc * 1000 + itj, 'twister');
        for jf = 1:N_FPT
            k = (itj - 1) * N_FPT + jf; tr_id_mc(k) = itj; tb_loc_mc(k) = jf;
            b_k = randi([0 1], K_info, 1); bits_mc(k, :) = uint8(b_k.');
            enc_mc{k} = nrLDPCEncode(nrCodeBlockSegmentLDPC(nrCRCEncode(b_k, crc_poly), bgn), bgn);
        end
    end

    S_traj = zeros(N_TRAJ, N_ARM); Q_traj = zeros(N_TRAJ, N_ARM); arms_st = struct();
    for ia = 1:N_ARM
        jepaCmd = sprintf('%s|%s|%s', arm_kinds{ia}, arm_ckpts{ia}, arm_shas{ia});
        o = run_otfs_arm_diag_loc(enc_mc, bits_mc, ch_otfs_trajs, snr_otfs_mat, W_phys_otfs, U_bg_trajs, ...
            tr_id_mc, tb_loc_mc, slot_mat, kmax_fix, p_ref, info_ref, didx_0based, rows, derot, xp, n_l, W_win, ...
            E_otfs, K_info, R_otfs, bgn, crc_poly, ldpc_it, rv_seq, ...
            jepaCmd, arm_s2(ia), 4.0, 0.06, 10, 12, gpuPy, workDir, isc, mrcCmd, arm_modes{ia},cfg,fid_diag,arm_keys{ia});

        S = sum(o.delivered); Q = sum(o.ntx); Lv = T_otfs_ms + (o.ntx - 1) * D_otfs_ms;
        em = arm_meta{ia};
        arms_st.(arm_keys{ia}) = struct( ...
            'arm', em.arm, 'protocol', em.protocol, 'fusion_mode', em.fusion_mode, 'seed_idx', em.seed_idx, ...
            'calib_rule', em.calib_rule, 'ckpt_path', arm_ckpts{ia}, 'ckpt_sha256', arm_shas{ia}, ...
            'succ_cnt', S, 'n_blocks', N_MC, 'tot_tx', Q, 'sigma2_used', arm_s2(ia), ...
            'false_ack_cnt', sum(o.crc_ok & ~o.delivered), ...
            'init_pct', 100*mean(o.init_ok), 'bler_r1_pct', 100*(1 - mean(o.init_ok)), ...
            'fin_pct', 100*mean(o.delivered), 'se_cp', (K_info*S)/(L_otfs_s*Q), ...
            'lat_cap_nat_ms', mean(Lv), ...
            'hard_ber_r1', sum(o.llr_r1(:,2))/sum(o.llr_r1(:,1)), ...
            'llr_bce_r1', sum(o.llr_r1(:,3))/sum(o.llr_r1(:,1)), ...
            'diag_r1', o.diag_r1);

        for itj = 1:N_TRAJ
            m_t = (tr_id_mc == itj);
            st_i = sum(o.delivered(m_t)); qt_i = sum(o.ntx(m_t));
            S_traj(itj, ia) = st_i; Q_traj(itj, ia) = qt_i;
            fprintf(fid_traj, '%d,%s,%d,%s,%s,%s,%s,%d,%d,%d\n', ...
                isc, sc.key, itj, arm_keys{ia}, em.arm, em.protocol, em.fusion_mode, em.seed_idx, st_i, qt_i);
        end
        for k = 1:N_MC
            tr = tr_id_mc(k); jf = tb_loc_mc(k);
            sf = slot_mat(jf, 1); ef = slot_mat(jf, o.ntx(k));
            fprintf(fid_tb, '%d,%s,%d,%d,%s,%s,%s,%s,%d,%d,%d,%d,%d,%d,%d\n', ...
                isc, sc.key, tr, jf, arm_keys{ia}, em.arm, em.protocol, em.fusion_mode, em.seed_idx, ...
                sf, ef, o.ntx(k), double(o.crc_ok(k)), double(o.delivered(k)), double(o.init_ok(k)));
        end
    end

    sc_res{isc} = struct('key', sc.key, 'n_traj', N_TRAJ, 'n_blocks', N_MC, 'S_traj', S_traj, 'Q_traj', Q_traj, 'arms', arms_st);
    fprintf('  [%d/6 %-11s] done (%.1fs)\n', isc, sc.key, toc(t_sc));
end
fclose(fid_diag);fclose(fid_traj); fclose(fid_tb);

pool4 = compute_pool_loc(sc_res(2:5), arm_keys, K_info, L_otfs_s, T_otfs_ms, D_otfs_ms);
pool5 = compute_pool_loc(sc_res(2:6), arm_keys, K_info, L_otfs_s, T_otfs_ms, D_otfs_ms);

% Strict Ref anchor verification on Part 1!
anchor_check = struct('performed', false);
if part_id == 1
    q_m4 = pool4.ref_sup_fixed.tot_tx;
    s_m4 = pool4.ref_sup_fixed.succ_tot;
    q_500 = sc_res{6}.arms.ref_sup_fixed.tot_tx;
    assert(q_m4 == 1930 && q_500 == 358, sprintf('ANCHOR FAIL! Expected Q_mob4=1930, Q_500=358; got %d, %d', q_m4, q_500));

    % Per-trajectory exact match against frozen Rev2 exp2_2_per_trajectory.csv
    rev2Csv = fullfile(rev2Root, 'results', 'exp2_2_per_trajectory.csv');
    T_r2 = readtable(rev2Csv);
    T_ref = T_r2(strcmp(T_r2.method, 'ref_D0_fixed'), :);
    max_dS = 0; max_dQ = 0;
    for isc = 1:6
        rows_sc = T_ref(T_ref.scene_id == isc, :);
        [~, ord] = sort(rows_sc.traj_id);
        rows_sc = rows_sc(ord, :);
        max_dS = max(max_dS, max(abs(double(rows_sc.S) - sc_res{isc}.S_traj(:, 1))));
        max_dQ = max(max_dQ, max(abs(double(rows_sc.Q) - sc_res{isc}.Q_traj(:, 1))));
    end
    assert(max_dS == 0 && max_dQ == 0, sprintf('ANCHOR PER-TRAJ FAIL! max_dS=%d max_dQ=%d', max_dS, max_dQ));
    anchor_check = struct('performed', true, 'mob4_S', s_m4, 'mob4_Q', q_m4, 'sfn500_Q', q_500, ...
        'per_traj_max_abs_dS_vs_rev2', max_dS, 'per_traj_max_abs_dQ_vs_rev2', max_dQ, 'passed', true);
    fprintf('  [ANCHOR VERIFIED] Ref Fixed MRC: mob4 S=%d Q=%d (exp 1930), sfn500 Q=%d (exp 358), per-traj max|dS|=0 max|dQ|=0!\n', s_m4, q_m4, q_500);
end

% Copy worker audit jsonl into results/bg2/ for permanent archive
auditArchive = fullfile(resDir, sprintf('r4_bg2_part%d_worker_audit.jsonl', part_id));
copyfile(auditJsonl, auditArchive);

res_all = struct( ...
    'run_id', sprintf('r4_bg2_part%d', part_id), ...
    'part_id', part_id, ...
    'detector', 'Stage15_Original_Fixed_MRC_ONLY', ...
    'opencl_kernel_path', clPath, ...
    'opencl_kernel_sha256', clSha, ...
    'worker_audit_jsonl', auditArchive, ...
    'per_trajectory_csv', trajCsvPath, ...
    'per_tb_csv', tbCsvPath, ...
    'anchor_check', anchor_check, ...
    'elapsed_s', toc(t_all0), ...
    'arm_keys', {arm_keys}, ...
    'scenes', {sc_res}, ...
    'pool4_1600tb', pool4, ...
    'pool5_1920tb', pool5);

out_json = fullfile(resDir, sprintf('r4_bg2_part%d.json', part_id));
fid = fopen(out_json, 'w', 'n', 'UTF-8'); fwrite(fid, jsonencode(res_all, 'PrettyPrint', true), 'char'); fclose(fid);

fprintf('\n================ REV3 BG2 PART %d SUMMARY (4-Mobile Pooled SE_cp) ================\n', part_id);
for ia = 1:N_ARM
    ak = arm_keys{ia};
    fprintf('  [%-20s] mob4_SE=%.5f (S=%4d, Q=%4d) | sfn500_SE=%.5f (Q=%3d)\n', ...
        ak, pool4.(ak).se_cp_pooled, pool4.(ak).succ_tot, pool4.(ak).tot_tx, ...
        sc_res{6}.arms.(ak).se_cp, sc_res{6}.arms.(ak).tot_tx);
end
fprintf('REV3_BG2_PART_%d_DONE saved=%s (%.1fs)\n', part_id, out_json, toc(t_all0));
end

%% Helpers
function out = run_otfs_arm_diag_loc(enc_cell, bits_mc, ch_trajs, snr_trajs, W_phys_otfs, U_bg_trajs, ...
    tr_id_blk, tb_loc_blk, slot_mat, kmax_fix, p_ref, info_ref, didx_0based, rows, derot, xp, n_l, W_win, ...
    E_otfs, K_info, R_otfs, bgn, crc_poly, ldpc_it, rv_seq, ...
    jepaCmd, sigma2_model, kappa_base, alpha_bp_in, max_iter, P_max, gpuPy, outDir, isc, mrcCmd, fusion_mode,cfg,fid_diag,method)

N_MC = numel(enc_cell); M = p_ref.M; N = p_ref.N; Ncp = p_ref.Ncp; MN = M * N;
ns_row = 0:(N-1); lp = info_ref.lp; U_ring = U_bg_trajs;
delivered = false(N_MC, 1); crc_ok = false(N_MC, 1); init_ok = false(N_MC, 1);
ntx = zeros(N_MC, 1); soft_buf = cell(N_MC, 1); llr_r1 = zeros(N_MC, 4); coded_r1 = cell(N_MC, 1);
diag_r1 = struct();

for r_idx = 1:numel(rv_seq)
    rv = rv_seq(r_idx); active_ids = find(~crc_ok); n_act = numel(active_ids);
    if n_act == 0, break; end
    U_cur_all = zeros(n_act, n_l, N); Y_otfs_all = zeros(n_act, M, N);
    X_nn_all = zeros(n_act, n_l, 4, W_win, N, 'single'); scr_act = cell(n_act, 1);
    alpha_vec = zeros(n_act, 1); bp_mask = true(n_act, 1); sig2_act = zeros(n_act, 1);

    for ii = 1:n_act
        k = active_ids(ii); tr = tr_id_blk(k); jf = tb_loc_blk(k); t_f = slot_mat(jf, r_idx);
        ch_m = ch_trajs{tr}{t_f}; s2 = 10^(-snr_trajs(tr, t_f) / 10);
        rng(cfg.offset+420000000 + isc*100000 + tr*1000 + jf*10 + r_idx, 'twister');
        scr = uint8(randi([0 1], E_otfs, 1)); scr_act{ii} = scr;
        cw_raw = nrRateMatchLDPC(enc_cell{k}, E_otfs, rv, '16QAM', 1);
        if r_idx == 1, coded_r1{k} = cw_raw; end
        d_otfs = nrSymbolModulate(double(bitxor(uint8(cw_raw), scr)), '16QAM');
        r_ot = apply_channel(otfs_mod(dd_assemble(d_otfs, info_ref), Ncp), ch_m, M, N, Ncp) + W_phys_otfs{tr, t_f};
        Y_otfs = otfs_demod(r_ot, M, N, Ncp);
        U_cur = ((ifft(Y_otfs(rows, :), [], 2) * sqrt(N)) .* derot) / xp;
        U_ring{tr}(t_f, :, :) = U_cur;
        if isfield(cfg,'bias')
            s2=s2*10^(-cfg.bias/10);
            sig2_act(ii)=s2;
        end
        U_cur_all(ii, :, :) = U_cur; Y_otfs_all(ii, :, :) = Y_otfs; sig2_act(ii) = s2;

        if isfield(cfg,'estimate') && cfg.estimate
            history=U_ring{tr}(t_f-4:t_f,:,:);
            V_hist=fft(history,[],3)/sqrt(N);
            edge=mean(abs(V_hist(:,:,[6:12])).^2,'all');
            s2=max(edge*xp^2,1e-9); sig2_act(ii)=s2;
        end
        if startsWith(fusion_mode,'net')
            alpha_vec(ii) = 1.0; bp_mask(ii) = false;
        else
            V_cur = fft(U_cur, [], 2) / sqrt(N);
            pcr_i = max(abs(V_cur(:)).^2) / max(sum(abs(V_cur(:)).^2), 1e-12);
            sig_eff2 = s2 / (xp^2);
            kappa_eff = kappa_base * (1.0 + 2.5 * max(pcr_i - 0.55, 0.0));
            alpha_raw = sig_eff2 / (sig_eff2 + kappa_eff * sigma2_model);
            alpha_vec(ii) = alpha_raw; bp_mask(ii) = (alpha_raw < alpha_bp_in);
        end
        if startsWith(fusion_mode,'common'),alpha_vec(ii)=0.7;bp_mask(ii)=false;end
        if strcmp(fusion_mode,'raw'),alpha_vec(ii)=0;bp_mask(ii)=true;end
        if ~bp_mask(ii)
            snr_w = snr_trajs(tr, t_f - W_win + 1 : t_f);
            if isfield(cfg,'bias'),snr_w=snr_w+cfg.bias;end
            if isfield(cfg,'estimate') && cfg.estimate,snr_w(:)=-10*log10(s2);end
            lsig_w = (log10(max(sqrt(10.^(-snr_w / 10) / (xp^2)), 1e-4)) + 1.5) / 1.5;
            U_hist = U_ring{tr}(t_f - W_win + 1 : t_f, :, :);
            vmask = ones(W_win, N);
            for il = 1:n_l
                un_l = squeeze(U_hist(:, il, :)); x_in = zeros(4, W_win, N);
                x_in(1,:,:) = real(un_l); x_in(2,:,:) = imag(un_l);
                x_in(3,:,:) = repmat(lsig_w(:), 1, N); x_in(4,:,:) = vmask;
                X_nn_all(ii, il, :, :, :) = single(x_in);
            end
        end
    end

    run_nn_idx = find(~bp_mask); U_gr = zeros(n_act, 4, 16); U_gi = zeros(n_act, 4, 16);
    if ~isempty(run_nn_idx)
        X_jepa_all = X_nn_all(run_nn_idx, :, :, :, :);
        save(fullfile(outDir, 'gpu_tx_pack.mat'), '-v7', 'X_jepa_all');
        worker_request_loc(gpuPy, jepaCmd);
        J = load(fullfile(outDir, 'gpu_jepa_out.mat'));
        U_gr(run_nn_idx,:,:) = reshape(double(J.U_jepa_gpu_r), numel(run_nn_idx), 4, 16);
        U_gi(run_nn_idx,:,:) = reshape(double(J.U_jepa_gpu_i), numel(run_nn_idx), 4, 16);
    end

    Y_sub_r = zeros(n_act, MN, 'single'); Y_sub_i = zeros(n_act, MN, 'single');
    dpow_all = zeros(n_act, MN, 'single'); P_paths_all = zeros(n_act, 1, 'int32');
    l_taps_all = zeros(n_act, P_max, 'int32');
    ph_r_all = zeros(n_act, P_max, MN, 'single'); ph_i_all = zeros(n_act, P_max, MN, 'single');
    pha_r_all = zeros(n_act, P_max, MN, 'single'); pha_i_all = zeros(n_act, P_max, MN, 'single');

    e_raw_sum = 0; e_net_sum = 0; e_fus_sum = 0; p_cln_sum = 0;
    v_acc = 0; q_acc = 0; c_acc = 0; n_samp_nn = 0; thr_ratio_sum = 0; n_thr = 0;
    tot_paths_sum = 0; empty_rows_cnt = 0; empty_rows_fp = 0; strong_rows_cnt = 0; strong_rows_miss = 0;

    for ii = 1:n_act
        k = active_ids(ii); tr = tr_id_blk(k); jf = tb_loc_blk(k); t_f = slot_mat(jf, r_idx);
        s2 = sig2_act(ii); p_rx = p_ref; p_rx.k_max = kmax_fix;
        Y_otfs = squeeze(Y_otfs_all(ii, :, :)); U_cur = squeeze(U_cur_all(ii, :, :));
        ran_flag = ~bp_mask(ii);

        if ~ran_flag
            U_gpu = U_cur; U_fuse = U_cur; sig2_thr = s2;
            ch_f = est_gridless(Y_otfs, info_ref, p_rx, s2, max_iter);
        else
            alpha_raw = alpha_vec(ii);
            U_gpu = squeeze(U_gr(ii,:,:)) + 1j * squeeze(U_gi(ii,:,:));
            U_fuse = (1 - alpha_raw) * U_cur + alpha_raw * U_gpu;
            Y_fuse = Y_otfs; Y_fuse(rows, :) = fft((U_fuse * xp) .* conj(derot), [], 2) / sqrt(N);
            e_fuse = xp^2 * sum(abs(U_fuse(:)).^2);
            sig2_den = min(0.05 * s2, 0.012 * e_fuse / (n_l * N));
            sig2_thr = ((1 - alpha_raw)^2) * s2 + (alpha_raw^2) * sig2_den;
            if endsWith(fusion_mode,'fixed'),sig2_thr=0.1*s2;end
            ch_f = est_gridless(Y_fuse, info_ref, p_rx, sig2_thr, max_iter);
        end

        if r_idx>=1
            ne=empty_rows_cnt;nf=empty_rows_fp;ns=strong_rows_cnt;nm=strong_rows_miss;
            ch_m = ch_trajs{tr}{t_f}; U_cln = zeros(n_l, N); true_row_pow = zeros(n_l, 1);
            for ip = 1:ch_m.P
                li = ch_m.l(ip); ki = ch_m.k(ip);
                ht = ch_m.h(ip) * exp(1j * 2 * pi * lp * ki / MN);
                U_cln(li+1, :) = U_cln(li+1, :) + (ht / sqrt(N)) * exp(1j * 2 * pi * ki * ns_row / N);
                true_row_pow(li+1) = true_row_pow(li+1) + abs(ch_m.h(ip))^2;
            end
            e0 = U_cur - U_cln; e1 = U_gpu - U_cln; ef = U_fuse - U_cln;
            e_raw_sum = e_raw_sum + sum(abs(e0(:)).^2); e_net_sum = e_net_sum + sum(abs(e1(:)).^2);
            e_fus_sum = e_fus_sum + sum(abs(ef(:)).^2); p_cln_sum = p_cln_sum + sum(abs(U_cln(:)).^2);
            if ran_flag
                v_acc = v_acc + mean(abs(e0(:)).^2); q_acc = q_acc + mean(abs(e1(:)).^2);
                c_acc = c_acc + mean(real(e0(:) .* conj(e1(:)))); n_samp_nn = n_samp_nn + 1;
            end
            thr_ratio_sum = thr_ratio_sum + (sig2_thr / s2); n_thr = n_thr + 1;
            tot_paths_sum = tot_paths_sum + ch_f.P;
            tot_tp = sum(true_row_pow);
            for il = 1:n_l
                det_l = sum(ch_f.l == (il - 1));
                if true_row_pow(il) == 0
                    empty_rows_cnt = empty_rows_cnt + 1;
                    if det_l > 0, empty_rows_fp = empty_rows_fp + 1; end
                elseif true_row_pow(il) >= 0.10 * tot_tp
                    strong_rows_cnt = strong_rows_cnt + 1;
                    if det_l == 0, strong_rows_miss = strong_rows_miss + 1; end
                end
            end
        end

        gap=max(abs(U_cur-squeeze(U_bg_trajs{tr}(t_f,:,:))),[],'all');
        assert(gap<1e-9,'background pilot differs from transmitted pilot');
        details(ii,:)=[tr jf r_idx t_f s2 alpha_vec(ii) bp_mask(ii) sig2_thr ch_f.P empty_rows_cnt-ne empty_rows_fp-nf strong_rows_cnt-ns strong_rows_miss-nm sum(abs(U_cln(:)).^2) sum(abs(e0(:)).^2) sum(abs(e1(:)).^2) sum(abs(ef(:)).^2) sum(real(e0(:).*conj(e1(:)))) gap];
        [y_sub, dp_v, P_f, lt_v, ph_c, pha_c] = matrix_free_otfs_prep_loc(Y_otfs, ch_f, info_ref, M, N, P_max);
        Y_sub_r(ii,:) = single(real(y_sub)); Y_sub_i(ii,:) = single(imag(y_sub));
        dpow_all(ii,:) = single(dp_v); P_paths_all(ii) = int32(P_f); l_taps_all(ii,:) = lt_v;
        ph_r_all(ii,:,:) = single(real(ph_c)); ph_i_all(ii,:,:) = single(imag(ph_c));
        pha_r_all(ii,:,:) = single(real(pha_c)); pha_i_all(ii,:,:) = single(imag(pha_c));
    end

    if r_idx == 1
        diag_r1 = struct( ...
            'nmse_raw_pilot', e_raw_sum / max(p_cln_sum, 1e-12), ...
            'nmse_net_direct', e_net_sum / max(p_cln_sum, 1e-12), ...
            'nmse_fused', e_fus_sum / max(p_cln_sum, 1e-12), ...
            'v_per_sample_nn', v_acc / max(n_samp_nn, 1), ...
            'q_per_sample_nn', q_acc / max(n_samp_nn, 1), ...
            'c_cross_nn', c_acc / max(n_samp_nn, 1), ...
            'alpha_mean', mean(alpha_vec), 'bypass_rate', mean(double(bp_mask)), ...
            'sig2_thr_over_s2_mean', thr_ratio_sum / max(n_thr, 1), ...
            'paths_total_mean', tot_paths_sum / n_act, ...
            'empty_row_false_path_rate', empty_rows_fp / max(empty_rows_cnt, 1), ...
            'strong_row_miss_rate', strong_rows_miss / max(strong_rows_cnt, 1));
    end

    sig2 = sig2_act;
    if isfield(cfg,'frontonly') && cfg.frontonly
      for kk=1:n_act
       cc=active_ids(kk);
       sig2(kk)=10^(-snr_trajs(tr_id_blk(cc),slot_mat(tb_loc_blk(cc),r_idx))/10);
      end
    end
    save(fullfile(outDir, 'gpu_fuse_pack.mat'), '-v6', 'Y_sub_r','Y_sub_i','dpow_all','P_paths_all','l_taps_all','ph_r_all','ph_i_all','pha_r_all','pha_i_all','didx_0based','sig2');
    worker_request_loc(gpuPy, mrcCmd);
    G = load(fullfile(outDir, 'gpu_mrc_out.mat'));
    llr_act = reshape(double(G.llr_gpu_all), n_act, E_otfs);

    for ii = 1:n_act
        k = active_ids(ii); ntx(k) = r_idx;
        llr_raw = llr_act(ii, :).'; scr = scr_act{ii}; llr_raw(scr == 1) = -llr_raw(scr == 1);
        if r_idx == 1, llr_r1(k, :) = llr_score_loc(llr_raw, coded_r1{k}); end
        rec_rv = nrRateRecoverLDPC(llr_raw, K_info, R_otfs, rv, '16QAM', 1);
        if isempty(soft_buf{k}), soft_buf{k} = rec_rv; else, soft_buf{k} = soft_buf{k} + rec_rv; end
        [dec, ~, ~] = nrLDPCDecode(soft_buf{k}, bgn, ldpc_it, 'Algorithm', 'Normalized min-sum');
        [tb_h, ~] = nrCodeBlockDesegmentLDPC(dec, bgn, K_info + 16);
        [b_hat, crc_e] = nrCRCDecode(tb_h, crc_poly);
        ok_c = (crc_e == 0); ok_b = isequal(uint8(b_hat(:).'), bits_mc(k, :)); ok_d = ok_c && ok_b;
        cw_check=nrRateMatchLDPC(enc_cell{k}, E_otfs, rv, '16QAM', 1);
        score4=llr_score_loc(llr_raw,cw_check);
        fprintf(fid_diag,'%d,%s',isc,method);
        fprintf(fid_diag,',%.12g',[details(ii,1:18) score4(1:3) ok_c ok_d details(ii,19)]);
        fprintf(fid_diag,'\n');
        if ok_c
            crc_ok(k) = true; delivered(k) = ok_d;
            if r_idx == 1, init_ok(k) = ok_d; end
        end
    end
end
out = struct('crc_ok', crc_ok, 'delivered', delivered, 'init_ok', init_ok, 'ntx', ntx, 'llr_r1', llr_r1, 'diag_r1', diag_r1);
end

function [y_sub, dp_v, P_f, lt_v, ph_c, pha_c] = matrix_free_otfs_prep_loc(Y_otfs, ch_f, info_ref, M, N, P_max)
MN = M * N; n_l = max(max(ch_f.l(:)) + 1, 4); if isempty(n_l), n_l = 4; end
P_f = ch_f.P; lt_v = zeros(1, P_max, 'int32'); ph_c = zeros(P_max, MN); pha_c = zeros(P_max, MN);
n_ax = (0 : MN - 1); g_by_l = zeros(n_l, MN);
for i = 1:P_f
    li = ch_f.l(i); lt_v(i) = int32(li);
    ph = ch_f.h(i) * exp(1j * 2 * pi * ch_f.k(i) * (n_ax - li) / MN);
    ph_c(i, :) = ph; pha_c(i, :) = conj(ph(mod(n_ax + li, MN) + 1));
    g_by_l(li + 1, :) = g_by_l(li + 1, :) + ph;
end
Xp = zeros(M, N); Xp(info_ref.lp + 1, info_ref.kp + 1) = info_ref.pilot_amp;
xt_p = reshape(ifft(Xp, [], 2) * sqrt(N), MN, 1); rt_p = zeros(MN, 1);
for li = 0:(n_l - 1)
    gl = g_by_l(li + 1, :).'; if any(gl), rt_p = rt_p + gl .* circshift(xt_p, li); end
end
Yp = fft(reshape(rt_p, M, N), [], 2) / sqrt(N); y_sub = reshape(Y_otfs - Yp, MN, 1);
g_pow = abs(g_by_l).^2; base_n = (0:M-1).' + (0:N-1) * M; dpow_m = zeros(M, 1);
for li = 0:(n_l - 1)
    idx_sh = mod(base_n + li, MN) + 1; dpow_m = dpow_m + mean(reshape(g_pow(li + 1, idx_sh(:)), M, N), 2);
end
dp_v = repmat(dpow_m, N, 1);
end

function agg = compute_pool_loc(sc_list, arm_keys, K_info, L_s, T_n, D_n)
agg = struct();
for ia = 1:numel(arm_keys)
    ak = arm_keys{ia}; S_tot = 0; Q_tot = 0; N_tot = 0;
    for i = 1:numel(sc_list)
        a = sc_list{i}.arms.(ak); S_tot = S_tot + a.succ_cnt; Q_tot = Q_tot + a.tot_tx; N_tot = N_tot + sc_list{i}.n_blocks;
    end
    ntx_m = Q_tot / N_tot;
    agg.(ak) = struct('succ_tot', S_tot, 'n_blocks_tot', N_tot, 'tot_tx', Q_tot, ...
        'fin_pct', 100 * S_tot / N_tot, 'ntx_mean', ntx_m, ...
        'se_cp_pooled', (K_info * S_tot) / (L_s * Q_tot), 'lat_cap_nat_ms', T_n + (ntx_m - 1.0) * D_n);
end
end

function worker = start_worker_loc(exe, script, folder)
cmd = java.util.ArrayList();
for a = {exe, '-B', '-u', '-X', 'utf8', script, folder}, cmd.add(java.lang.String(a{1})); end
pb = java.lang.ProcessBuilder(cmd); pb.redirectErrorStream(true);
worker.proc = pb.start();
worker.reader = java.io.BufferedReader(java.io.InputStreamReader(worker.proc.getInputStream(), 'UTF-8'));
worker.sender = java.io.PrintWriter(worker.proc.getOutputStream(), true);
worker_request_loc(worker, '');
end

function worker_request_loc(worker, job)
token = 'READY'; if ~isempty(job), worker.sender.println(java.lang.String(job)); token = 'DONE'; end
while true
    line = worker.reader.readLine();
    assert(~isempty(line) || worker.proc.isAlive(), 'GPU worker exited unexpectedly');
    if strcmp(char(line), token), return; end
    fprintf('%s\n', char(line));
end
end

function stop_worker_loc(worker)
worker.sender.println('quit'); worker.sender.close(); worker.reader.close();
end

function score = llr_score_loc(llr, cw)
s = double(llr(:)) .* (1 - 2 * double(cw(:)));
score = [numel(s), sum(s < 0) + 0.5 * sum(s == 0), sum(log1p(exp(-s)) / log(2)), sum(1 ./ (1 + exp(abs(s))))];
end

function h = file_sha256_chunked(fpath)
md = java.security.MessageDigest.getInstance('SHA-256');
fid = fopen(fpath, 'rb');
assert(fid > 0, sprintf('Cannot open file for SHA-256: %s', fpath));
cln = onCleanup(@() fclose(fid)); %#ok<NASGU>
chunkBytes = 1048576; % 1 MiB
while true
    buf = fread(fid, chunkBytes, '*int8');
    if isempty(buf), break; end
    md.update(buf, 0, numel(buf));
end
h = lower(reshape(dec2hex(typecast(md.digest(), 'uint8'), 2).', 1, []));
end

