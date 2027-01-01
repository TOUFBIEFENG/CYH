function make_holdout(path,n,seed6,seed8)
assert(~isfile(path));
root='D:\otfs_jepa_hsr_clean\src\matlab_phy';
addpath(fullfile(root,'utils'),fullfile(root,'modulation'),fullfile(root,'channel'));
p=sys_params('frac_doppler',true);info=dd_layout(p);
test_600=gen_fullspeed_split(n,[600,600],[6,30],seed6,p,info,'independent_600');
test_800=gen_fullspeed_split(n,[800,800],[6,30],seed8,p,info,'independent_800');
save(path,'test_600','test_800','-v7');
end

function sp = gen_fullspeed_split(n_seq, v_rng, snrp_rng, seed_base, p_base, info0, name)
t_s = tic;
M   = p_base.M;  N = p_base.N;  MN = M * N;  lp = info0.lp;
n_l = p_base.l_max + 1;
W   = 5;
ns_row = 0 : N - 1;
n_rows = n_seq * n_l;

X_noisy = zeros(n_rows, 4, W, N, 'single');
X_clean = zeros(n_rows, 2, W, N, 'single');
meta    = zeros(n_rows, 4,       'single');

rng(seed_base, 'twister');
idx = 0;
for s = 1:n_seq
    % 10% 概率强制抽纯静态 0 km/h 或低速 0~80 km/h，其余均匀覆盖全速域 [v_rng(1), v_rng(2)]
    if v_rng(1) == 0 && rand() < 0.08
        v_kmh = 0;
    else
        v_kmh = v_rng(1) + (v_rng(2) - v_rng(1)) * rand();
    end
    snr_p = snrp_rng(1) + (snrp_rng(2) - snrp_rng(1)) * rand();
    sig_e = 10^(-snr_p / 20);
    lsig  = (log10(max(sig_e, 1e-4)) + 1.5) / 1.5;

    % 随机三阶机械加速度与变加速度 Jerk（涵盖 CR450/磁浮牵引加速与紧急制动）
    a0_m  = -3.0 + 5.0 * rand();   % [-3.0, +2.0] m/s^2
    jk_m  = -2.0 + 4.0 * rand();   % [-2.0, +2.0] m/s^3
    vlen  = W;
    if rand() < 0.15, vlen = randi([1, W - 1]); end

    p_v = sys_params('frac_doppler', true, 'v_kmh', v_kmh);
    opts = struct('a0_ms2', a0_m, 'jerk_ms3', jk_m, 'rho_nlos', 0.992);

    u_r = rand();
    if u_r < 0.45
        md = 'eva_seq';
    elseif u_r < 0.65
        md = 'zhengxi_cutting';
    elseif u_r < 0.80
        md = 'hst_sfn';
    elseif u_r < 0.90
        md = 'zhengxi_viaduct';
    else
        md = 'winner_d2a';
    end
    [ch_seq, ~] = gen_dd_channel_seq(p_v, W, md, opts);

    U_c = zeros(W, n_l, N);
    for w = 1:W
        ch = ch_seq{w};
        for i = 1:ch.P
            li = ch.l(i);
            ki = ch.k(i);
            ht = ch.h(i) * exp(1j * 2 * pi * lp * ki / MN);
            U_c(w, li + 1, :) = U_c(w, li + 1, :) + reshape(ht * exp(1j * 2 * pi * ki * ns_row / N) / sqrt(N), 1, 1, N);
        end
    end

    U_n   = U_c + (sig_e / sqrt(2)) * (randn(size(U_c)) + 1j * randn(size(U_c)));
    vmask = ones(W, N);
    if vlen < W
        pad_n = W - vlen;
        U_n(1:pad_n, :, :) = 0;
        vmask(1:pad_n, :)  = 0;
    end

    for il = 1:n_l
        idx = idx + 1;
        un_l = squeeze(U_n(:, il, :));
        uc_l = squeeze(U_c(:, il, :));
        X_noisy(idx, 1, :, :) = single(real(un_l));
        X_noisy(idx, 2, :, :) = single(imag(un_l));
        X_noisy(idx, 3, :, :) = single(lsig * ones(W, N));
        X_noisy(idx, 4, :, :) = single(vmask);
        X_clean(idx, 1, :, :) = single(real(uc_l));
        X_clean(idx, 2, :, :) = single(imag(uc_l));
        meta(idx, :)          = single([v_kmh, snr_p, il - 1, vlen]);
    end
end

uc_l = double(X_clean(:, 1, W, :)) + 1j * double(X_clean(:, 2, W, :));
un_l = double(X_noisy(:, 1, W, :)) + 1j * double(X_noisy(:, 2, W, :));
nm_raw = sum(abs(un_l(:) - uc_l(:)).^2) / sum(abs(uc_l(:)).^2);
fprintf('  [%s] rows=%5d (%d seq) | 耗时 %.1f s | 裸单帧NMSE=%.4f\n', name, n_rows, n_seq, toc(t_s), nm_raw);

sp.X_noisy = X_noisy;
sp.X_clean = X_clean;
sp.meta    = meta;
end
