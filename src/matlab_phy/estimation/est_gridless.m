function [ch_hat, stats] = est_gridless(Y, info, p, sigma2, max_iter)
%EST_GRIDLESS 基于旁瓣复相位比与牛顿精修的无网格连续多普勒信道估计（SI-NOMP）
%   [ch_hat, stats] = est_gridless(Y, info, p, sigma2, max_iter)
%   Y        : M×N 接收 DD 域符号
%   info     : dd_layout 输出（导频位置、幅度、估计区域 est_mask）
%   p        : sys_params 输出（M, N, l_max, k_max）
%   sigma2   : 噪声方差（停止门限与 est_omp 严格一致：|est_mask|·sigma2）
%   max_iter : 最大迭代次数 / 最大检出路径数（默认 10）
%
%   核心原理（变分数多普勒泄露为标尺，零过采样字典膨胀）：
%     1) 时延行正交解耦：导频经路径 (l_i, k_i, h_i) 严格落在行 lp + l_i 上，
%        沿多普勒维做逆酉 FFT 并解旋导频相位，将每行观测映射为长度 N 的慢时间
%        范德蒙德（Vandermonde）复正弦叠加信号 u_l[n] = Σ h̃_i · a(k_i)[n] + w_l[n]；
%     2) Candan 三点旁瓣复相位比闭式反演：利用主瓣 V_0 与左右旁瓣 V_{-1}, V_{+1}
%        在孤立无噪单音且选峰正确时满足的三角恒等式，估计主区间连续偏移 δ̂ ∈ [-0.5, 0.5]；
%     3) 一维牛顿最大似然精修（2 步）与行内微型最小二乘投影：使用长度 N 的
%        慢时间向量。噪声、多音与顺序消除残差下不保证无偏、达到 CRLB 或固定收敛阶。
%
%   输出：
%     ch_hat : 标准信道结构（.P .l .k .h），可直接送入 dd_channel_matrix
%     stats  : 统计信息（.n_iter, .n_newton, .mac_count, .mac_count_no_bt）
%
%   [REVIEW-FIX 修订记录（分支 fix/review-audit）]：
%     - [REVIEW-FIX P0-3] 将单行防重保护由全局 break 改为局部候选掩码屏蔽并 continue，
%       避免同延多径或残差回指时提前腰斩其余时延行尚未检出的真实路径。
%     - [REVIEW-FIX P1-2] 补齐 newton_refine_1d 中单调性回退检验 a_try' * r_vec 的 N 次复数内积计数，
%       同时保留 stats.mac_count_no_bt 以便与旧口径历史日志严格对照。
%   [REVIEW-V2 二次审阅改进记录（分支 fix/review-audit-v2）]：
%     - [REVIEW-V2-1] 修正模式 A 行重置机制下的 max_trials 严格理论上界：
%       max_iter + (n_l + max_iter - 1) * numel(col_cand)，消除最坏情形提前截断隐患。
%     - [REVIEW-V2-2] 精简模式 B blocked_obs 屏蔽逻辑，直接永久屏蔽已选整数格点。
%     - [REVIEW-V2-3] 将同延多径 (P_l >= 2) 的 1 轮 1D 交替牛顿升级为行内 Golub-Pereyra
%       Variable Projection 联合阻尼近似高斯-牛顿精修（最多 3 步），略去残差微分中与残差成正比的一阶项
%       -(A^+)^H (dA)^H r（保留精确目标函数梯度），利用精确 Gram 化简
%       D_p^H D_p = D_k^H D_k - (Q_a^H D_k)^H (Q_a^H D_k) 将单步复杂度降至 O(N P_l^2)，
%       近邻同延多径仍可能漏检或产生额外峰。

if nargin < 5 || isempty(max_iter), max_iter = 10; end

M    = info.M;
N    = info.N;
lp   = info.lp;
kp   = info.kp;
lmax = p.l_max;
kmax = p.k_max;
n_l  = lmax + 1;
rows = (lp : lp + lmax) + 1;
n_obs = nnz(info.est_mask);

m_cand   = (-kmax : kmax).';
col_cand = mod(m_cand, N) + 1;
n_fft_mac = (N / 2) * log2(N);

% 检查估计区域是否覆盖完整多普勒轴（分数多普勒模式 vs 整数窄保护带模式）
full_dopp = all(info.est_mask(rows, :), 'all');

k_row  = cell(n_l, 1);
ht_row = cell(n_l, 1);
n_iter_exec = 0;
n_newt_exec = 0;
mac_count   = 0;
mac_bt_add  = 0;

if full_dopp
    %% 模式 A：标准分数多普勒全多普勒轴观测（慢时间范德蒙德行解耦）
    Y_est = Y(rows, :);                                 % n_l × N
    ns    = (0:N-1).';
    derot = exp(-1j * 2*pi * kp * (0:N-1) / N);
    U     = (ifft(Y_est, [], 2) * sqrt(N)) .* derot;    % 严格酉变换，保持噪声方差不变
    R_u   = U;
    V     = fft(R_u, [], 2) / sqrt(N);                  % V(il, mod(m,N)+1) = a(m)^H * r_l
    mac_count = mac_count + n_l * (2 * n_fft_mac + N);

    y_energy = real(U(:)' * U(:));
    thr      = max(n_obs * sigma2, 1e-24 * max(1, y_energy));

    % [REVIEW-FIX P0-3] 候选格点局部屏蔽掩码，防止单行防重误触发全局 break
    % [REVIEW-V2-1] 修正行重置下严格最坏上界：每次接受最多释放单行 numel(col_cand) 个屏蔽位
    blocked_cand = false(n_l, numel(col_cand));
    max_trials   = max_iter + (n_l + max_iter - 1) * numel(col_cand);
    gam          = 1j * 2*pi / N;

    for step_guard = 1:max_trials
        if n_iter_exec >= max_iter || real(R_u(:)' * R_u(:)) <= thr
            break;
        end

        % 仅在 n_l × (2*kmax+1) 整数网格上找残差最大峰（例如 4×5 = 20 点）
        mag_cand = abs(V(:, col_cand));
        mag_cand(blocked_cand) = -1;
        [max_val, lin_idx] = max(mag_cand(:));
        if max_val <= 0
            break;
        end
        [il_star, im_star] = ind2sub(size(mag_cand), lin_idx);
        m0 = m_cand(im_star);

        % 第一步：Candan (2011) 三点旁瓣复相位比初值
        V_row = V(il_star, :);
        V0    = V_row(mod(m0,     N) + 1);
        Vm1   = V_row(mod(m0 - 1, N) + 1);
        Vp1   = V_row(mod(m0 + 1, N) + 1);
        delta0 = candan_offset(Vm1, V0, Vp1, N);
        k_init = max(min(m0 + delta0, kmax), -kmax);
        mac_count = mac_count + 6;

        % 第二步：2 步一维牛顿最大似然精修（利用全长 N 慢时间样本相干增益）
        r_vec = R_u(il_star, :).';
        [k_hat, n_step, n_bt] = newton_refine_1d(r_vec, k_init, ns, N, kmax, 2);
        n_newt_exec = n_newt_exec + n_step;
        mac_count   = mac_count + n_step * (3 * N) + n_bt * N;
        mac_bt_add  = mac_bt_add + n_bt * N;

        % [REVIEW-FIX P0-3] 防重保护：仅屏蔽当前候选格点并继续检索其余格点/其余时延行
        k_list = k_row{il_star};
        if ~isempty(k_list) && min(abs(k_list - k_hat)) < 1e-3
            blocked_cand(il_star, im_star) = true;
            continue;
        end

        % 第三步：行内微型最小二乘正交投影（基于瘦 QR，便于复用正交基 Q_a）
        k_list = [k_list; k_hat]; %#ok<AGROW>
        P_l    = numel(k_list);
        u_vec  = U(il_star, :).';
        A_row  = exp(gam * (ns * k_list.')) / sqrt(N);
        [Q_a, R_a] = qr(A_row, 0);
        ht_vec = R_a \ (Q_a' * u_vec);
        r_new  = u_vec - A_row * ht_vec;
        mac_count = mac_count + N * (P_l^2 + 2 * P_l);

        % [REVIEW-V2-3 / R2-P1-4] 若同抽头检出多径 (P_l >= 2)，执行行内 Variable Projection 阻尼近似高斯-牛顿精修
        % （保留投影一阶雅可比项 P_A^⊥ (dA) h_hat，目标梯度精确；单步复杂度 O(N P_l^2)）
        if P_l >= 2
            e_curr = real(r_new' * r_new);
            lam    = 1e-4;
            max_gn = 3;
            for gn = 1:max_gn
                if e_curr <= 1e-26 * max(1, y_energy)
                    break;
                end
                D_k  = (gam * ns) .* (A_row .* (ht_vec.'));      % N × P_l 频率一阶导数矩阵
                C_q  = Q_a' * D_k;                               % P_l × P_l 子空间投影系数
                % 利用 Q_a^H r_new = 0 与正交投影幂等性做精确 Gram 降阶：
                %   D_p^H D_p = D_k^H D_k - C_q^H C_q,  D_p^H r_new = D_k^H r_new
                H_gn = real(D_k' * D_k - C_q' * C_q);
                H_gn = 0.5 * (H_gn + H_gn.');
                g_gn = real(D_k' * r_new);
                % 诚实计入 D_k(N*P_l) + C_q(N*P_l^2) + 对称Gram(N*P_l*(P_l+1)/2) + g_gn(N*P_l) + 小矩阵求逆(P_l^3)
                mac_count   = mac_count + round(N * (1.5 * P_l^2 + 2.5 * P_l) + P_l^3);
                n_newt_exec = n_newt_exec + 1;

                tr_s  = max(trace(H_gn) / P_l, 1e-12);
                H_reg = H_gn + lam * diag(max(diag(H_gn), 1e-4 * tr_s)) + (1e-8 * tr_s) * eye(P_l);
                if rcond(H_reg) < 1e-12
                    lam = min(lam * 10, 1e2);
                    continue;
                end
                dk = H_reg \ g_gn;
                max_step = max(abs(dk));
                if max_step > 0.25
                    dk = dk * (0.25 / max_step);
                end
                k_try = max(min(k_list + dk, kmax), -kmax);
                if any(diff(sort(k_try)) < 1e-3)
                    lam = min(lam * 10, 1e2);
                    continue;
                end

                A_try = exp(gam * (ns * k_try.')) / sqrt(N);
                [Q_try, R_try] = qr(A_try, 0);
                ht_try = R_try \ (Q_try' * u_vec);
                r_try  = u_vec - A_try * ht_try;
                mac_count = mac_count + N * (P_l^2 + 2 * P_l);
                e_try = real(r_try' * r_try);
                if e_try < e_curr
                    k_list = k_try;  A_row = A_try;  Q_a = Q_try;
                    ht_vec = ht_try; r_new = r_try;
                    e_drop = e_curr - e_try;
                    e_curr = e_try;
                    lam    = max(lam * 0.25, 1e-7);
                    if max_step < 1e-9 || (sigma2 > 0 && e_drop <= 5e-3 * max(e_curr, thr / n_l))
                        break;
                    end
                else
                    lam = min(lam * 10, 1e2);
                end
            end
        end

        k_row{il_star}  = k_list;
        ht_row{il_star} = ht_vec;
        R_u(il_star, :) = r_new.';
        V(il_star, :)   = fft(R_u(il_star, :)) / sqrt(N);
        if P_l >= N
            blocked_cand(il_star, :) = true;
        else
            blocked_cand(il_star, :) = false;
        end
        mac_count       = mac_count + n_fft_mac;
        n_iter_exec     = n_iter_exec + 1;
    end
else
    %% 模式 B：兼容整数多普勒窄保护带观测（仅使用 est_mask / guard_mask 内无数据干扰格点）
    obs_m = m_cand;                                     % 估计区域内多普勒偏移 [-kmax, kmax]
    n_m   = numel(obs_m);
    col_obs = mod(kp + obs_m, N) + 1;
    Y_obs   = Y(rows, col_obs);                         % n_l × n_m
    R_obs   = Y_obs;
    ns      = (0:N-1).';
    F_obs   = exp(-1j * 2*pi * (obs_m * ns.') / N) / sqrt(N);   % n_m × N 截断酉 DFT 矩阵

    y_energy = real(Y_obs(:)' * Y_obs(:));
    thr      = max(n_obs * sigma2, 1e-24 * max(1, y_energy));

    % [REVIEW-FIX P0-3] 模式 B 同样采用局部候选掩码屏蔽，禁止单行防重全局 break
    blocked_obs  = false(n_l, n_m);
    max_trials_b = max_iter + n_l * n_m;

    for step_guard = 1:max_trials_b
        if n_iter_exec >= max_iter || real(R_obs(:)' * R_obs(:)) <= thr
            break;
        end
        mag_obs = abs(R_obs);
        mag_obs(blocked_obs) = -1;
        [max_val, lin_idx] = max(mag_obs(:));
        if max_val <= 0
            break;
        end
        [il_star, im_star] = ind2sub(size(R_obs), lin_idx);
        m0 = obs_m(im_star);

        % 窄保护带（整数多普勒模式）下仅使用严格无数据干扰的 est_mask 区域
        k_hat = m0;
        mac_count = mac_count + n_m;

        k_list = k_row{il_star};
        if ~isempty(k_list) && min(abs(k_list - k_hat)) < 1e-3
            blocked_obs(il_star, im_star) = true;
            continue;
        end

        k_list  = [k_list; k_hat]; %#ok<AGROW>
        P_l     = numel(k_list);
        Phi_row = F_obs * (exp(1j * 2*pi * (ns * k_list.') / N) / sqrt(N));   % n_m × P_l
        y_vec   = Y_obs(il_star, :).';
        ht_vec  = Phi_row \ y_vec;
        r_new   = y_vec - Phi_row * ht_vec;

        k_row{il_star}    = k_list;
        ht_row{il_star}   = ht_vec;
        R_obs(il_star, :) = r_new.';
        % [REVIEW-V2-2] 模式 B 整数格点一经选中永久屏蔽，无需清空再 ismember 回填
        if P_l >= n_m
            blocked_obs(il_star, :) = true;
        else
            blocked_obs(il_star, im_star) = true;
        end
        mac_count         = mac_count + n_m * (P_l^2 + 2 * P_l);
        n_iter_exec       = n_iter_exec + 1;
    end
end

%% 汇总输出标准 ch_hat 结构
l_out  = zeros(0, 1);
k_out  = zeros(0, 1);
ht_out = zeros(0, 1);
for il = 1:n_l
    if ~isempty(k_row{il})
        ni = numel(k_row{il});
        l_out  = [l_out;  repmat(il - 1, ni, 1)]; %#ok<AGROW>
        k_out  = [k_out;  k_row{il}];             %#ok<AGROW>
        ht_out = [ht_out; ht_row{il}];            %#ok<AGROW>
    end
end

ch_hat.P = numel(l_out);
ch_hat.l = l_out;
ch_hat.k = k_out;
ch_hat.h = ht_out ./ (info.pilot_amp * exp(1j * 2*pi * lp * k_out / (M * N)));

if nargout > 1
    stats.n_iter          = n_iter_exec;
    stats.n_newton        = n_newt_exec;
    stats.mac_count       = mac_count;
    stats.mac_count_no_bt = mac_count - mac_bt_add;
end
end

%% ---------- 局部辅助函数 ----------
function delta = candan_offset(Vm1, V0, Vp1, N)
%CANDAN_OFFSET Candan (2011) 三点复旁瓣精确闭式频率偏移反演
%   无噪单径下为严格代数恒等式（机器精度 ~1e-16），无需过采样网格搜索
denom = 2 * V0 - Vm1 - Vp1;
if abs(denom) > 1e-15 * max(abs(V0), 1)
    ratio_re = real((Vm1 - Vp1) / denom);
    delta    = (N / pi) * atan(tan(pi / N) * ratio_re);
    delta    = max(min(delta, 0.5), -0.5);
else
    delta = 0;
end
end

function [k, steps_done, bt_done] = newton_refine_1d(r_vec, k_init, ns, N, kmax, n_steps)
%NEWTON_REFINE_1D 最大化匹配似然 J(k) = |a(k)^H r|^2 的一维牛顿精修
k = k_init;
gam = 1j * 2*pi / N;
steps_done = 0;
bt_done    = 0;
for s = 1:n_steps
    a  = exp(gam * k * ns) / sqrt(N);
    a1 = gam * (ns .* a);
    a2 = (gam^2) * ((ns.^2) .* a);
    g  = a'  * r_vec;
    g1 = a1' * r_vec;
    g2 = a2' * r_vec;
    J0 = abs(g)^2;
    d1 = 2 * real(conj(g) * g1);
    d2 = 2 * real(conj(g) * g2) + 2 * abs(g1)^2;
    steps_done = steps_done + 1;
    if d2 < -1e-15
        dk    = max(min(-d1 / d2, 0.25), -0.25);
        k_try = max(min(k + dk, kmax), -kmax);
        a_try = exp(gam * k_try * ns) / sqrt(N);
        bt_done = bt_done + 1;
        if abs(a_try' * r_vec)^2 > J0
            k = k_try;
        end
        if abs(dk) < 1e-9
            break;
        end
    else
        break;
    end
end
end
