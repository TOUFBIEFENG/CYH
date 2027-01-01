# V2 Rev4 二次冻结说明（独立留出仿真前锁定）

> **冻结标签**：`rev4-tvt-pre-holdout`（初版留出冻结于 `760bae6`）；`rev4-tvt-pre-holdout-r2`（独立留出链路启动前 `r4_extended.m` 的 `jsondecode` 细胞数组兼容修复，详见第八节，原标签未移动）  
> **冻结时间（本机）**：`2026-12-30 17:05+08:00`（`r2` 修复：`2026-12-30 17:12+08:00`）  
> **独立执行仓**：`D:\otfs_jepa_v2_rev4_tvt`（分支 `main`）  
> **独立留出性质声明**：本次生成与评测均由同一操作者在锁定后本地执行，严格称为**锁定后独立留出仿真（post-lock independent holdout simulation）**，不冒称第三方双盲试验。在生成 `results/holdout.mat` 及任何 `results/link/blind*` 之前完成本文提交与打标。

---

## 一、五个历史封存仓与外部依赖只读核验

通过 `python -B gate.py` 与 `python -B gate.py anchor`（2026-12-30 16:56）二次冻结前核验：

| 封存仓 / 外部依赖 | 锁定提交 / SHA-256 | 核验状态 |
|---|---|---|
| `D:\otfs_jepa_hsr_clean` | `49aa9b3f07e6ff85c737f8e1d64aad95c3be0f53` | CLEAN ✅ |
| `D:\otfs_jepa_v2_exp` | `b62415240d3603136977510297e0710e12ddf88b` | CLEAN ✅ |
| `D:\otfs_jepa_v2_rev1` | `5c9591bc473b1996052d574a7f6c604ffdbaa927` | CLEAN ✅ |
| `D:\otfs_jepa_v2_rev2` | `09fdccd0fb53a6216a73d95137a6affd5fc6696b` | CLEAN ✅ |
| `D:\otfs_jepa_v2_rev3_dejepa` | `f4778f37ba6bd2065e57f3d27130ee04e9c97e17`（1,161 清单文件含 905 非跟踪 `.pt`/`.npz` 零变动） | 1161/1161 ✅ |
| `stage3_fullspeed_data.mat` | `e635b538dc8dac5c1cae78ebb5dbf7c2c004cbfd478902ed9cf1413f304b7bef` | ✅ |
| `unlabeled_hsr_320k_xnoisy.bin` | `8cabfc99ab98d1b8fa79f26b6f701c57b7132d6fd9ec5bb966b85a36ce4e6f87` | ✅ |
| `otfs_sparse_mrc_16qam_fused.cl` | `3801d7c85c64b16dc12c9bcae01d352c36c801dbc0eb949f76b38aef14a696b4` | ✅ |
| `stage15_5f_sup_best.pt`（`ref_sup_fixed`） | `7f4649bcf71d4b63c7f6e6b06ce61014b099f42c38606b570406ed98c7338b06` | ✅ |
| 历史锚点三臂（`ref_sup_fixed`/`A_shared_U_s0`/`B_U_s0`） | 6,720 条逐 TB 记录差异 `0`（Ref 四移动 `1600/1930`，500 双站 `320/358`） | ✅ |

**硬件与软件环境**：Windows（16 GB RAM）、NVIDIA GeForce RTX 3070 Laptop GPU（8192 MiB，Driver `621.01`）、Python `3.11.4`（`D:\otfs_jepa_hsr_clean\.venv`）、PyTorch `2.6.0+cu124`（CUDA `12.4`）、NumPy `2.4.6`、SciPy `1.17.1`、MATLAB R2024a（`24.1.0.2537033` + 5G Toolbox `24.1`）、Windows 电源方案 `野兽模式`（`52521609-efc9-4268-b9ba-67dea73f18b2`，AC 睡眠/休眠均为 `0`）。

---

## 二、两次冻结之间的完整变更记录

| 阶段 / 提交 | 变更内容 | 原因与对测试独立性的影响 |
|---|---|---|
| `a5e9357` | 初始预注册协议 `REV4_PREREGISTRATION.md` | 首次冻结研究假设、主次终点与门槛 |
| `b1c8ced` | 开发矩阵 `design.json` 与 `PLAN_LOCK.md` | 锁定 21 臂开发对照与外部基线口径 |
| `da2a808` | NAF 热缓存字节核验、独立 CPU 开封脚本 `readout.py`、`inference.py` 新增 `pooled` 并改名 `abs_se → absolute` | 加强完整性审计；注：`confirm.py wait` 启动早于该提交，故 `results/dev_pair_stats.json` 保留旧字段名 `abs_se`，16 位数值已交叉验算完全一致 |
| `a0e8471` | 新增左偏零效应保护 `skew_guard.py` 与 `skew_limit.json`（见 `INTERIM.md`） | 盲测前发现 20 种子强左偏 `1-Z^2` 下原下界误拒率 `5.50%`，只加严六个主终点的单侧下界，不放宽任何门槛 |
| `ee4406b` | 记录开发集前 45 组验证结果 `CORE45.md` | 开发阶段记录，未触碰任何留出数据 |
| **本次二次冻结提交** | ① 修复 `inference.py` 第 5–21 行 `collect()` 对 `seed_idx = -1`（`ref_sup_fixed`）的匹配与切分缺陷；② 补齐 `literature_matrix.csv`；③ 纳入 `ANTIGRAVITY_HANDOFF.md`、`HOLDOUT_LOCK.json` 与本文 `REV4_FREEZE.md` | 原 `inference.py` 用 `f'{name}_s{i}'` 匹配 `ref_sup_fixed` 并在 `rsplit('_s',1)` 截断为 `ref`，会在 `readout.py:39` 必然崩溃；本修复不改变任何 `seed_idx >= 0` 臂的统计行为（与 `dev_pair_stats.json` 5 臂 16 位全等），并已通过 48 种子合成夹具全链预演 |

---

## 三、开发阶段选定对手与确认样本量锁定

1. **主候选（不可替换）**：`B`（纯跨帧带噪目标预训练，无 JEPA/SIGReg/SADL，部署活跃参数 `400,180`，预训练活跃参数 `400,178`，完整 checkpoint 参数 `441,908`）。
2. **仅依据 5 种子 1% 开发验证集 NMSE 均值锁定的对手（`results/dev_choice.json`）**：
   - `M* = M_tf`（验证均值 `0.25265` 优于 `M: 0.27414`）
   - `S = P`（验证均值 `0.25734` 优于 `I: 0.26935`）
   - `W = sparse`（验证均值 `0.21460` 优于 `wiener: 0.22375`、`lmmse: 0.35921`、`lmmse1: 0.36514`、`align: 1.62040`、`mean: 1.70635`、`raw: 4.51313`）
   - `L = NAFlast`（验证均值 `0.33494` 优于 `NAFalign: 0.39185`、`NAFmean: 0.82600`；适配 `384,642` 参数）
3. **确认规模与任务总数（`results/proposed_confirmation.json` & `HOLDOUT_LOCK.json`）**：
   - 独立确认训练种子数：`n = 48`（取值于 `3700..4998`，与开发 `0..4` 零重叠；`meets_planning = True`；注：`plan_confirm.py` 基于高斯方差分量名义功效，未计入额外左偏保守保护，故不宣称已保证实际功效 ≥80%）
   - 主留出分片：`k = 4`（每片 `[10, 20, 40, 20, 20, 20]` → **四移动主场景 400 轨 = 6,400 TB/模型**、500 双站 80 轨 = 1,280 TB/模型、静态 40 轨 = 640 TB/模型）
   - 独立结构 OOD 分片：`4`（`r4_ood.m` 四延迟行全占满 + 非对称多普勒 + 短遮挡，每片 `[20, 20, 20, 20, 20, 20]` → 四移动 OOD 320 轨、500 OOD 80 轨、静态压力 OOD 80 轨）
   - 离线独立留出集：`results/holdout.mat`（600 km/h 与 800 km/h 各 **2,400 个全新窗口**，由 `make_holdout.m` 在冻结后生成）
   - 臂与作业数：`48 × 10`（6 个 1% 主臂 + 3 个 5% 副臂 + 1 个 100% `A_shared` 副臂）+ `1` 历史锚点 `ref_sup_fixed` = **`481` 个唯一臂**；总计 **`156` 批 MATLAB BG2 作业**（96 主批 + 60 OOD 批，`ref_sup_fixed` 仅在每个分片的 `part00` 运行一次）。
4. **跨种子干净标签并集披露（`results/pre_holdout_audit.json`）**：
   - 单个种子内严格为 1%（88 训 + 22 验 = 110 序列）、5%（440 + 110 = 550）、100%（8,800 + 2,200 = 11,000），嵌套严格满足 `1% ⊂ 5% ⊂ 100%` 且训/验零交集，标定索引全部落于对应预算验证集内。
   - 跨种子并集（11,000 序列池中）：开发 5 种子 1% 并集为 **539 条**（435 训 / 110 验）；确认 48 种子 1% 并集为 **4,206 条**（3,520 训 / 994 验），5% 并集为 **10,085 条**。论文中严禁将跨 48 种子的总池使用量描述为全局仅用 110 条。
5. **随机流零碰撞**：共检查 `134,587` 个独立随机种子（开发、确认、8 分片信道/比特/噪声/扰码、离线 600/800、Bootstrap、安全终点），零碰撞且最大 MATLAB 种子为 `2,661,711,872 < 2^32`。

---

## 四、预注册假设、统计口径与裁决门槛

- **主效应估计量**：对每个确认种子 $i \in \{1,\dots,48\}$ 在目标场景集合内汇总正确交付数 $S_i$（严格剔除 CRC 假通过）与实际发送次数 $Q_i$，计算 $\mathrm{SE}_{cp,i} = \frac{1760}{1027}\frac{S_i}{Q_i}$，主效应为 $\mathrm{mean}_i\,100(\mathrm{SE}_{B,i}/\mathrm{SE}_{X,i}-1)$；另报 pooled 比值与绝对差。离线 NMSE 采用 $\Sigma\text{误差能量}/\Sigma\text{干净能量}$。
- **主族 6 项同时覆盖下界**（`B/A_shared`、`B/M_tf`、`B/P`、`B/sparse`、`B/NAFlast` 的主四移动相对增益，外加安全终点 `B/A_shared` 在 600/800 分层 5 帧齐全且导频 SNR `21.5–24 dB` 下的误差降幅）：
  - 联合重抽样（训练种子 × 分层轨迹，主终点与安全终点 `100,000` 次，其余 `20,000` 次），取三者最小值：
    `lower = min(q_{0.05/6}(boot), delta - t_{1-0.05/6, 47} * std(boot), delta - c_skew(48) * std_ddof0(per_seed) / sqrt(48))`
- **硬性裁决门槛（冻结不可变更）**：
  - **H1**：主四移动 `B/A_shared` 均值提升 `≥ +2%`、校正下界 `> 0%`，且安全终点下界 `> -5%`。
  - **H2**：主四移动 `B/M_tf` 与 `B/P` 分别 `≥ +1%` 且各自校正下界 `> 0%`（若仅一项通过，仅主张胜过对应项；若均未通过，撤回双任务独创优势主张）。
  - **H3**：主四移动 `B/sparse` 与 `B/NAFlast` 校正下界 `> -1%` 支持非劣，`> 0%` 支持优越；不显著不得写成等效。
  - **H4**：结合开发阶段 `Shuffle`/`Order`、AR(1) 相关性 $\rho$ 与物理压力测试单独解释跨帧机制。

---

## 五、冻结前已完成的关键审计证据与 Rev3 勘误

1. **Rev3 历史 `2.42×10⁻⁴` CPU 差异精确定位（`results/rev3_cpu_diff_audit.json`）**：
   - 核验全部 150 组 Rev3 运行：最大整组 NMSE 差 `2.4191×10⁻⁴` 出现在 **`A_shared_frozen_probe_1pct_120ep_protoU_frozen_probe_s1`（`test_600`，`nmse_cpu=1.88990` vs `archive=1.89014`，最差窗 `idx=256`，SNR `6.01 dB`，`hist=1`）**；最大单窗误差差 `0.019014` 出现在 `A_shared_frozen_probe_..._s0`（`test_800`，`idx=1015`，SNR `6.55 dB`，`hist=1`）。
   - 排除 25 组 frozen probe 后，其余 125 组微调模型最大整组差仅 `3.39×10⁻⁵`（`B_1pct_360ep_protoU` 最大仅 `1.20×10⁻⁵`）。
   - 跨精度实测证实根因为 NVIDIA Ampere cuDNN TF32 与 IEEE-754 FP32 尾数精度差异：关闭 TF32 后 `CPU FP32` 与 `CUDA FP32` 整组差降至 **`1.11×10⁻⁸`**（`B_U_s0` 为 `7.34×10⁻⁹`）。
2. **RTX 3070 实测时延与数值一致（`results/rtx3070_timing_and_precision.json`，1,000 次随机交错、单窗 4 行、不含磁盘 I/O、`野兽模式`）**：
   - `B` Deploy FP16 CUDA Graph：GPU-only 中位数 `0.306 ms`（P95 `0.558 ms`），含 H2D+D2H 中位数 `0.413 ms`（P95 `0.681 ms`）；`B` CPU FP32 `3.812 ms`；`NAFlast` CUDA FP32 `1.650 ms`；`sparse` CPU NumPy **`0.180 ms`**（P95 `0.314 ms`）；OpenCL 固定 MRC 核事件 **`0.130 ms`**，Host 全程 `0.445 ms`。
   - 复杂度：`B` 部署 `400,180` 参数 / `72.92M MACs/窗`；`NAFlast` `384,642` 参数 / `24.46M MACs/窗`；`sparse` `3` 调优标量；峰值 CUDA 显存 `29.33 MB`。
   - 200 窗数值一致：`Deploy FP16` 相对 `CUDA FP32 (no-TF32)` 最大逐元素差 `1.31×10⁻³`（P99 `5.59×10⁻⁴`），`sig2_den` 分支翻转 **`0/200`**。
3. **11/11 负控单测与 48 种子合成夹具预演全部通过（`results/negative_controls_audit.json`）**：
   - 验证了 `ANY` 通配符拦截、同长度单字节篡改拦截、热缓存磁盘篡改拦截、假 ACK 检测剔除、重复/漏 TB 拦截、`pilotgap` 越界拦截、`frames.csv` 与 `_per_tb.csv` 错位拦截、手算精确匹配、零交付 `S=0` 安全处理，以及 `make_holdout.m`（种子 `>2^31`）+ `readout.py` 含 `ref_sup_fixed` 48 种子全链通关。

---

## 六、已知局限与诚实边界声明（留作终审报告沿用）

1. `classical.py` 中 `wiener`/`sparse` 参数来自 `D:\otfs_v3_noise_audit01\calibration.json`（在无标注池前 4096 行噪声分裂标定，但原报告已披露调参前已知开发测试集表现）；本次全新独立留出 400 轨 + 320 OOD 轨 + 4800 窗离线将对其构成真正未见盲测。
2. `scripts/naf.py` 仅为 Gehlot 等 Eq. (5)–(7) 在 4×16 DD 域、末帧 1% 监督下的适配版，不代表作者原版 32×32 静态设置。
3. Stage 15 原始信道生成器在移动场景 `l=3` 常空，真实 4 延迟行占用仅由独立结构 OOD（`r4_ood.m`）覆盖并单列成表；`U_bg_trajs` 假设空闲 HARQ 槽仍持续发射导频；当前 `frames.csv` 字段不包含原始波形快照或逐比特 LLR，未采集字段严禁事后补造。
4. 开发阶段已观察到 `M_tf` 强于 `B` 且 `sparse` 在全部开发 BG2（含 OOD 与盲估噪）显著高于 1% 神经前端；本轮严守预注册不更换主候选 `B`，按独立留出开封结果如实裁决。

---

## 七、冻结核心工件 SHA-256 索引

| 文件 | 字节数 | SHA-256 |
|---|---:|---|
| `HOLDOUT_LOCK.json` | 315,117 | `406907b36b67c2a50c0843acc36f836564eff45cb5679f884ef9c75c06180d03` |
| `ANTIGRAVITY_HANDOFF.md` | 24,043 | `8b857862b03c8f2f0d528214c53605357dc224990f5dbcb78688a72173959da9` |
| `literature_matrix.csv` | 7,367 | `f276616570bb6a2b457f1b4ebdc18a9ea69580ed45a29b3ecf16f91084efa795` |
| `inference.py` | 2,832 | `09de41f078c7213e9dba8cd855ea2132b770cd1eada8b634af235a7b1b2168cf` |
| `readout.py` | 3,094 | `5b2aaeb2c1c0d0446cd8247bcb158f38ac6e39b28317c9c3187a9278b608b969` |
| `confirm.py` | 4,137 | `eb75cd4ce5016fb143bbadea7559ae1cb6079ffd0ab08b8d4f8332e7b8b328db` |
| `scripts/r4_extended.m` | 28,896 | `84c570d2a7a28bbf99d4f95b3f9f7382df7634f0723960dcf9a26066d44cefef` |
| `skew_guard.py` | 726 | `22cbad1ca90d151eaf8314de55efd73b25dc8a962b755d35d922f7a10b86c295` |
| `skew_limit.json` | 413 | `ce784cbb114dfa0597d65f13f0083a6f75234b15e5d0c6f78819445153bc0432` |
| `results/cov.npy` | 102,528 | `2ad6273dbfe1fe0f0674c27aef7ac0eda77c1f0988623a1439fa59201a337c89` |
| `results/dev_choice.json` | 2,316 | `aee34daa24b97273b34d0029a738207e9faaf33b83cb69da2ce8d986b7d2ee70` |
| `results/proposed_confirmation.json` | 29,272 | `e906dce80c1ea97073849ce982dd638ecf89a69d444bdfa30f918b5c80c4f05d` |
| `results/training_commitment.json` | 14,692 | `d1883999c749118072f98ff85e4232ef2f153b18274c31b1e629ee170c22e488` |
| `results/pre_holdout_audit.json` | 1,768 | `d869a4158c60facf4fb7c8cedad648e171f99397189593dfe6641a59ccf02d01` |
| `results/pre_holdout_weights_manifest.json` | 191,565 | `9d84eb2dc877057de311d8ae8d5a28b2d044ba7d1dda8f810396372bce5d29cd` |
| `results/rev3_cpu_diff_audit.json` | 4,042 | `58b40d2473ba2d3d77daa068926d5baea79264ce485dd94392fcbc98aab99428` |
| `results/rtx3070_timing_and_precision.json` | 3,249 | `658960735840548dad6fceeff639b6adb5f73dbd9a43d0c3f804c630f3db3de5` |
| `results/negative_controls_audit.json` | 1,360 | `527e13fe1b78a4a147cf1efeb1c7f339c1b533332d11707b9d2e76a9ce18ecf9` |

*注：全部 481 个锁定臂权重/配置（含 48 个 NAF 内层 `.pt`）的逐件路径、字节数与 SHA-256 完整登记于 `results/pre_holdout_weights_manifest.json`。*

---

## 八、独立留出链路启动前 `jsondecode` 结构体兼容修复与 `r2` 冻结说明

1. **事故时间与精确报错**：`2026-12-30 17:07+08:00`，在 `rev4-tvt-pre-holdout`（`760bae63d9285be68b5a6163e167f71a07f31783`）下启动 `confirm.py evaluate` 后，`make_holdout.m` 正常生成 `results/holdout.mat`（600/800 km/h 各 2,400 窗）并写入 `results/holdout_hash.json`，`confirm.py offline` 正常完成全部 480 个留出离线 `.npz` 文件（全程未读出任何指标）。随后在第 `1/156` 批链路作业 `blind00part00` 启动时，MATLAB 在 `scripts/r4_extended.m` 第 39 行（`arm_keys{ia}=a.name;`）立即抛出 `此类型的变量不支持使用点进行索引` 并退出（退出码 `1`），此时尚未启动 `r4_worker.py`，也未仿真任何一条轨迹或写入任何数据行。
2. **根因定位**：在每个分片的 `part00`（`blind00part00` 至 `blind07part00`）中，`confirm.py:47` 将 `d['reference']`（`ref_sup_fixed`）追加到前 20 个臂之后。前 20 个臂由 `extended.py:39` 生成（键序 `name, seed, path, sha, sigma, kind, mode, rule`），第 21 个臂 `ref_sup_fixed` 由 `confirm.py:39` 生成（键序 `name, path, sha, seed, mode, sigma, kind, rule`）。MATLAB R2024a `jsondecode` 遇到同数组元素键序不一致时返回 `21×1 cell` 而非 `21×1 struct`，导致 `r4_extended.m` 第 38 行 `cfg.arms(ia)` 与第 148 行 `cfg.arms(ia).kind` 索引失败。
3. **证据归档与盲测零污染证明**：原始失败日志与空目录已完整移至 `archive/incidents/incident_20261230_1707_jsondecode/`（含 `evaluate.log`、`evaluate.err`、`blind00part00.log`、空目录 `work_blind00part00` 与 `link_blind00part00`）。`HOLDOUT_LOCK.json`（SHA-256 `406907b36b67c2a50c0843acc36f836564eff45cb5679f884ef9c75c06180d03`）、`results/holdout.mat`、`results/holdout_hash.json`、全部 480 个未开封离线 `.npz` 与全部 481 个锁定权重均未改动。
4. **最小范围修复与不可变标签规则**：
   - `scripts/r4_extended.m`：第 34/38–39 行兼容 `iscell(cfg.arms)` 与 `struct` 数组并缓存 `arm_kinds{ia}`；第 148 行改用 `arm_kinds{ia}`。不改动物理层、信道、融合、MRC、LDPC、随机种子、样本量或统计口径。
   - `confirm.py`：第 7 行 `tag` 更新为 `rev4-tvt-pre-holdout-r2`；原标签 `rev4-tvt-pre-holdout` 严格保留在 `760bae6` 不移动、不删除。
   - 已在 MATLAB `-batch` 对 `work/blind00part00.json`（`iscell=1`，21 臂含 `ref_sup_fixed`）与 `work/dev0part0.json`（`isstruct=1`，20 臂）通过只读解析与全臂 SHA-256 校验后重新提交并打标 `rev4-tvt-pre-holdout-r2`。
