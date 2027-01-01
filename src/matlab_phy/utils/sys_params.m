function p = sys_params(varargin)
%SYS_PARAMS 毕设统一仿真参数（所有脚本从这里取参数，保证前后一致）
%   p = sys_params()                    返回默认参数
%   p = sys_params('v_kmh', 300, ...)   覆盖指定字段
%
%   默认值参考：Raviteja et al., IEEE TVT 2019；3GPP EVA 信道

% ---------- OTFS 网格 ----------
p.M        = 64;          % 时延维格点数（子载波数）
p.N        = 16;          % 多普勒维格点数（OTFS 符号数）
p.mod_order = 4;          % QAM 阶数（4 = QPSK）

% ---------- 物理层 ----------
p.fc       = 4e9;         % 载频 (Hz)
p.df       = 15e3;        % 子载波间隔 (Hz)
p.c        = 3e8;         % 光速 (m/s)
p.v_kmh    = 500;         % 终端速度 (km/h)

% ---------- 信道 ----------
p.channel_model = 'simple';   % 'simple': P 径简化模型；'eva': 3GPP EVA 9 径
p.P             = 4;          % 路径数（仅 simple 模型使用）
p.max_delay_s   = 2.51e-6;    % 最大时延，EVA 为 2510 ns
p.frac_doppler  = false;      % false: 整数多普勒；true: 分数多普勒

% ---------- 导频（嵌入式导频 + 保护带，Raviteja 2019） ----------
p.pilot_dB = 10;          % 导频功率比数据符号平均功率高多少 (dB)
p.lp       = [];          % 导频时延位置（0 起算），留空 = 网格中心 floor(M/2)
p.kp       = [];          % 导频多普勒位置（0 起算），留空 = 网格中心 floor(N/2)

% ---------- 信道估计 ----------
p.thr_factor = 3;         % 阈值法门限 = thr_factor × 噪声标准差（Raviteja 2019 取 3）

% ---------- 仿真 ----------
p.SNR_dB   = 0:4:20;      % SNR 扫描范围 (dB)
p.n_trials = 500;         % 每个 SNR 点的蒙特卡洛次数
p.seed     = 2026;        % 随机种子，保证结果可复现

% ---------- 覆盖默认值 ----------
for i = 1:2:numel(varargin)
    assert(isfield(p, varargin{i}), 'sys_params: 未知参数 %s', varargin{i});
    p.(varargin{i}) = varargin{i+1};
end

% ---------- 派生量（不要手动修改） ----------
p.T          = 1 / p.df;                          % OTFS 符号时长 (s)
p.delay_res  = 1 / (p.M * p.df);                  % 时延分辨率 (s)
p.dopp_res   = 1 / (p.N * p.T);                   % 多普勒分辨率 (Hz)
p.nu_max     = (p.v_kmh / 3.6) * p.fc / p.c;      % 最大多普勒频移 (Hz)
p.l_max      = ceil(p.max_delay_s / p.delay_res); % 最大时延抽头
p.k_max      = ceil(p.nu_max / p.dopp_res);       % 最大多普勒抽头
p.bits_per_sym = log2(p.mod_order);
p.Ncp        = p.l_max;                           % 整帧循环前缀长度（≥ l_max）
if isempty(p.lp), p.lp = floor(p.M / 2); end
if isempty(p.kp), p.kp = floor(p.N / 2); end
end
