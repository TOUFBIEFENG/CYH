# 面向高铁 OTFS 系统的少标注多帧带噪导频自监督去噪与编码链路性能边界研究

**Self-Supervised Masked Pilot Denoising for High-Speed Railway OTFS: Label Efficiency and Coded Link Boundaries**

---

## 摘要

在 350–800 km/h 高速铁路（HSR）时变双选无线信道中，正交时频空（OTFS）调制通过将信息承载于时延–多普勒（DD）域显著改善了强多普勒扩展下的通信鲁棒性；然而，分数阶多普勒泄漏与信道快速时变老化仍严重制约单帧导频信道估计精度，而在实际外场获取海量干净信道真值标签用于监督神经网络训练的成本极高。本文面向冻结的 5G NR 编码 OTFS 接收链路（无网格稀疏路径提取 `SI-NOMP` + 固定 16 迭代无矩阵 OpenCL `MRC-SIC` + 5G NR `LDPC BG2` + 4 进程无冲突增量冗余 HARQ），系统研究利用连续多帧无标注带噪导频实施自监督掩码预训练的少标注增益、物理机理与端到端性能边界。

首先，在数学上严格展开带噪目标条件风险与干净风险的偏差恒等式，阐明跨帧与时频掩码带噪自监督无需相邻帧信道严格静态不变即可实现无偏风险优化的条件，给出含误差交叉项的线性可靠性融合框架以及零训练标签 3 标量频谱稀疏收缩解析式。其次，在固定部署骨干（400,180 活跃参数）与 80,000 个无标注五帧导频窗下，开展覆盖 21 臂同算力消融的开发阶段研究与 **48 个独立确认训练种子、156 批独立留出 BG2 链路（累计 6,221,440 个传输块，含 400 条主四移动全新轨迹、80 条 500 km/h 双站轨迹、40 条静态轨迹、320 条 4 延迟全占用结构 OOD 轨迹及 4,800 个全新离线窗）** 的锁定后独立留出验证。

实测结果表明：（1）在单模型实例 1% 干净标签预算下（单种子 88 训练 + 22 验证兼标定，严格满足 `1% ⊂ 5%` 嵌套零泄漏；跨 48 个确认种子在 11,000 标注池上的并集分别覆盖 `4,206/11,000` 与 `10,085/11,000` 序列），跨帧带噪自监督预训练 `B` 将主四移动编码频谱效率 `SE_cp` 从匹配从零监督基线 `A_shared` 的 `1.31020 bps/Hz` 提升至 `1.36842 bps/Hz`（**`+4.45%`**，`48/48` 种子全胜，95% 联合置信区间 `[+3.87%, +5.06%]`，左偏保守同时下界 `+3.43% > 0%`），在 500 km/h 双站（`+6.88%`）与 4 延迟结构 OOD（`+6.07%`）均全胜，离线匹配工作区误差降低 **`+17.09%`**（`47/48` 胜），显著优于同预算外部神经适配基线 `NAFlast`（`+6.14%`），并在离线开发曲线上展现约 10 倍标签效率（`1% B` 优于 `10% A_shared`；注：在预置 100 轮配置下 `1% B` 亦高于 `5% A_shared` `+4.66%`，但因 `5% A_shared` 仅 1,400 步尚未充分收敛，不作无条件 5 倍链路标签压缩宣称）；（2）消融证伪了手工双任务时序排程的独创优势，通用时频半行+整帧掩码 `M_tf`（`1.38258 bps/Hz`）在同等优化步数与更少监督目标量下相对 `B` 提升 **`+1.05%`**（即 `B/M_tf - 1 = -1.00%`；OOD 提升 **`+1.31%`**），且此前潜空间预测分支无独立增益；（3）揭示并量化了“目标—检测器三元接口失配”这一关键物理层边界：零训练标签（融合态共用同预算 22 条验证标定）的 3 标量频谱稀疏收缩 `sparse`（`1.46701 bps/Hz`）在移动编码链路上反超全部 1% 神经前端（`B` 低 `-6.72%`）乃至 100% 满标注神经网络（`1.45214 bps/Hz`），尽管 100% 神经网络在离线/融合导频 NMSE（`0.0559` vs `0.0678`）与空行虚警率（`14.51%` vs `23.49%`）上均显著更低。逐层误差传导表明，这一反转由 1% 少标注 L2 残差空行虚警（`64.2%–70.0%`）、100% 模型占用行低门限过检及 `sparse` 32 点 FFT 域纯实非负增益相位保真三重物理机制共同驱动，为下一代稀疏支集与相位感知自监督接收机设计指明了明确方向。

**关键词**：正交时频空（OTFS）；高速铁路通信；信道估计；自监督导频去噪；分数阶多普勒；稀疏路径检测

---

## Abstract

High-speed railway (HSR) orthogonal time frequency space (OTFS) receivers face severe fractional Doppler spread and rapid channel aging, yet obtaining abundant ground-truth channel labels for supervised neural pilot denoisers is impractical in field deployments. This paper investigates whether self-supervised masked noisy-pilot pretraining over unlabeled multi-frame OTFS observations reduces clean-label requirements and translates into coded link throughput under a frozen 5G NR LDPC-HARQ receiver with gridless sparse path extraction (SI-NOMP) and fixed maximum ratio combining. Through a pre-registered 48-seed post-lock holdout evaluation spanning 6.22 million transport blocks (where 1% denotes a single-model budget of 88 training plus 22 validation/calibration sequences, and the cross-48-seed pool union covers 4,206/11,000 sequences), 1%-labeled masked noisy-pilot pretraining improves four-mobile coded spectral efficiency by +4.45% over matched scratch supervision (48/48 seeds, 95% joint CI [+3.87%, +5.06%]), outperforms an adapted external neural baseline (+6.14%) and the 100-epoch 5%-labeled scratch run (+4.66%, noting the latter's 1,400-step under-convergence), and eliminates high-SNR negative transfer (+17.09% matched-zone NMSE reduction). However, general time-frequency masking surpasses hand-crafted causal/interpolation schedules by +1.05% on main mobility (+1.31% on OOD; B/M_tf - 1 = -1.00%/-1.23%), and a training-label-free three-scalar spectral shrinkage baseline (sharing the 22-sequence validation calibration when fused) surpasses all 1%-labeled (B trails by -6.72%) and even 100%-labeled neural frontends on coded mobility throughput. Layer-wise error-propagation analysis shows this reversal is jointly driven by 1% L2 empty-row false paths (64.2%–70.0%), 100%-model occupied-row low-threshold over-detection, and sparse's zero-phase-distortion real nonnegative spectral shrinkage, clarifying concrete boundaries for sparsity- and phase-aware receiver design.

**Index Terms**—Orthogonal time frequency space (OTFS), high-speed railway (HSR) communications, channel estimation, self-supervised pilot denoising, fractional Doppler, sparse path detection.

---

## 1 引言与研究背景

### 1.1 高铁 OTFS 信道估计与标签稀缺痛点

在 350–800 km/h 高速铁路通信场景（尤其含高速同频双基站覆盖区间、路堑突发遮挡与非匀速变加速运行）中，列车高速运动在时频域引入强烈的多普勒扩展与正负相反的双站多普勒频移，破坏传统 5G NR 循环前缀正交频分复用（CP-OFDM）的子载波正交性。正交时频空（OTFS）调制将数据与导频映射至时延–多普勒（DD）二维网格，利用物理传播路径在 DD 域的准静态稀疏性大幅提升高速移动可靠性。

然而，实际高铁接收机面临两个核心矛盾：
1. **分数阶多普勒与单帧导频噪底瓶颈**：受有限帧长 $N$ 限制，连续多普勒频移落于离散网格之外形成周期 Dirichlet 旁瓣泄漏，仅依靠当前单帧导频进行传统参数估计在低中 SNR 或突发衰减下易出现路径漏检与参数偏置；
2. **深度神经网络的干净真值标签获取难题**：监督深度学习信道估计器虽能利用连续多帧历史导频的时间相关性压低噪声，但从零训练往往依赖上万条无噪信道真值序列；在真实高铁沿线，接收端持续可获得的只有海量**带噪导频观测流**，干净真值标签极为稀缺。

### 1.2 相关工作与本文科学问题

现有带噪自监督去噪理论源于 Noise2Noise 与 Noise2Self 提出的条件独立噪声风险分解，时间盲点插值在 DeepInterpolation 等时序去噪任务中已有先例；无线领域近期出现了高铁 N2N-cGAN、多快照静态 OTFS 去噪（如基于乘法门控无激活块的帧级去噪）及面向无线基础模型的时频掩码预训练（WiFo、PilotWiMAE）。然而，已有研究大多停留在离线未编码导频 NMSE 层面，或隐含了多帧信道完全静态、测试分布内充分标注、无真实编码检测器耦合等强假设。

针对上述缺口，本文围绕以下四个预注册核心科学问题展开严格验证（所有对比均在**完全相同的部署骨干参数量 `400,180`、完全冻结的 `SI-NOMP` + 固定 16 迭代无矩阵 OpenCL `MRC-SIC` + 5G NR `LDPC BG2` 后端**下执行，彻底排除检测器调参混杂）：

1. **H1（少标注标签效率与高 SNR 安全性）**：在单模型实例 1% 干净标签预算（11,000 序列标注池中每独立种子严格嵌套划分 88 训练 + 22 验证兼标定；跨 48 粒确认种子池并集覆盖 `4,206/11,000` 序列）下，多帧带噪导频自监督预训练能否相对同初始化纯监督基线带来显著编码链路增益（≥+2% 且校正下界 >0%），并在高 SNR 匹配工作区避免负迁移（下界 >-5%）？
2. **H2（掩码策略机制归因）**：手工设计的“末帧因果预测 + 奇数批中间帧插值”双任务排程（`B`），在相同无标注池、相同优化步数和相同批视角数下，是否优于通用时频半行+整帧掩码（`M_tf`）或单任务末帧预测（`P`）？
3. **H3（竞争外部学习基线与零训练标签经典稀疏基线）**：在真实编码链路上，1% 自监督神经前端相对同预算外部适配网络（`NAFlast`）及零训练标签（融合态共用同预算 22 条验证标定）3 标量频谱稀疏收缩基线（`sparse`）的真实表现如何？
4. **H4（物理非平稳机理与误差传导边界）**：跨帧时间相关性强度（AR(1) 系数 $\rho$）、噪声失配、第 4 时延行真实占用（结构 OOD）以及 MSE 去噪目标与贪婪稀疏路径提取之间的三元接口失配如何共同决定端到端编码吞吐？

---

## 2 高铁 OTFS 系统、非匀速信道与无冲突 HARQ 数学模型

### 2.1 64×16 DD 域 OTFS 调制与整帧循环前缀方程

考虑时延维点数 $M=64$、多普勒维点数 $N=16$、整帧循环前缀长度 $N_{\mathrm{cp}}=3$、子载波间隔 $\Delta f = 15\text{ kHz}$ 的 OTFS 系统，采样率 $F_s = M\Delta f = 960\text{ kHz}$，单帧样点数 $L_{\mathrm{otfs}} = MN + N_{\mathrm{cp}} = 1027$，对应单帧持续时间：

$$
T_{\mathrm{otfs}} = \frac{MN + N_{\mathrm{cp}}}{F_s} = \frac{1027}{960\times 10^3} \approx 1.0698\text{ ms}
$$

发射端在 DD 网格 $\mathbf{X}_{\mathrm{dd}} \in \mathbb{C}^{M\times N}$ 嵌入单个高功率导频点 $(l_p, k_p)$（导频相对数据符号功率偏置 $+10\text{ dB}$，幅值 $x_p$），其周围保留完整保护带以防止数据符号能量向导频提取窗泄漏。通过沿多普勒维的酉逆离散傅里叶变换（IDFT）将 DD 网格直接映射至时延–时间域并按列向量化、添加长度为 $N_{\mathrm{cp}}$ 的整帧循环前缀：

$$
\mathbf{S}_{\mathrm{dt}} = \mathbf{X}_{\mathrm{dd}} \mathbf{F}_N^{\mathrm{H}}, \qquad \mathbf{s}_{\mathrm{tx}} = \mathbf{A}_{\mathrm{cp}}\,\mathrm{vec}(\mathbf{S}_{\mathrm{dt}}) \in \mathbb{C}^{MN + N_{\mathrm{cp}}}
$$

其中 $\mathbf{F}_N$ 为 $N\times N$ 酉 DFT 矩阵，满足 $\mathbf{F}_N^{\mathrm{H}}\mathbf{F}_N = \mathbf{I}_N$。

### 2.2 非匀速多径双时钟高铁信道建模

为刻画 350–500 km/h 实际高铁区间（高架、双站同频 SFN、路堑突发衰减及 EVA 扩展车辆信道）的非匀速多普勒漂移，令瞬时速度随初始加速度 $a_0$ 与加加速度（jerk）$j_0$ 连续演化：

$$
v(t) = v_0 + a_0 t + \frac{1}{2} j_0 t^2, \qquad \nu_i(t) = \frac{v(t)}{c} f_c \cos\theta_i(t)
$$

其中载频 $f_c = 4\text{ GHz}$，$c = 3\times 10^8\text{ m/s}$。经过 $P$ 条多径（整数时延抽头 $l_i \in \{0,1,2,3\}$，连续分数阶归一化多普勒 $k_i = \nu_i N T_{\mathrm{sym}}$，复路径增益 $h_i(t)$）与加性复高斯白噪声 $\mathbf{w}_t \sim \mathcal{CN}(\mathbf{0}, \sigma_w^2 \mathbf{I})$ 后，接收端去 CP 并沿多普勒维执行酉 DFT 得到接收 DD 网格 $\mathbf{Y}_{\mathrm{dd}}^{(t)}$。在保护带内截取时延行集合 $\mathcal{R}_p = \{l_p, \dots, l_p + l_{\max}\}$（共 $n_l = 4$ 行）并执行相位去旋与导频归一化，得到第 $t$ 帧的时延–时间域导频观测矩阵 $\mathbf{U}_t \in \mathbb{C}^{4\times 16}$：

$$
U_t[l, n] = \frac{1}{x_p}\left(\frac{1}{\sqrt{N}} \sum_{k=0}^{N-1} Y_{\mathrm{dd}}^{(t)}[l_p + l, k]\,e^{\mathrm{j} 2\pi k n / N}\right) e^{-\mathrm{j} 2\pi k_p n / N} = U_{\mathrm{clean},t}[l,n] + N_t[l,n]
$$

其中有效导频域复噪声方差为 $\sigma_p^2 = \sigma_w^2 / x_p^2$（实部与虚部各占 $\sigma_p^2/2$），干净信号满足：

$$
U_{\mathrm{clean},t}[l, n] = \sum_{i:\, l_i = l} \frac{h_i(t)}{\sqrt{N}}\, e^{\mathrm{j} 2\pi l_p k_i / (MN)}\, e^{\mathrm{j} 2\pi k_i n / N}
$$

对于第 4 延迟行真实占用的独立结构 OOD 族，构造 5 条覆盖全部 4 个时延行 $l \in \{0,1,2,3\}$ 且带非对称正负多普勒频移（系数 $[1, 0.55, -0.32, -0.80, -1.0]$，叠加 $\mathcal{N}(0, 0.08^2)$ 扰动）与中段突发深衰落遮挡（第 26–35 帧主径幅值衰减至 $0.05$）的独立时间演化信道：

$$
\mathbf{h}_t = 0.96\,\mathbf{h}_{t-1} \odot e^{\mathrm{j} 2\pi \Delta t\,\mathbf{k}} + \sqrt{1 - 0.96^2}\,\mathbf{c}_t, \qquad \Delta t = \frac{MN + N_{\mathrm{cp}}}{MN} = \frac{1027}{1024}
$$

其中 $\Delta t$ 为含整帧循环前缀的无量纲帧间隔。需特别披露的是，在 500 km/h 结构 OOD 中，由于名义最大多普勒 $|k| \approx 1.975 \pm 0.08$，约 **`61.4%`** 的轨迹至少有一条主径触及冻结接收机无网格搜索边界 $k_{\max,\mathrm{fix}} = 2$，构成“4 延迟全占用 + 边沿截断”双重压力场景。

### 2.3 四进程无冲突增量冗余 HARQ 与吞吐定义

系统采用 5G NR LDPC 基图 BG2（信息比特 $K_{\mathrm{info}}=1760$，CRC-16 校验，Normalized Min-Sum 25 次迭代），配合 4 进程无冲突交织 IR-HARQ（冗余版本序列 $\mathrm{RV} = [0, 2, 3, 1]$，最大发次 $R_{\max} = 4$）。每条轨迹含 4 帧导频预热槽与 64 个活跃帧（共 16 个传输块 TB），第 $k$ 个 TB 的第 $r$ 次发送位于固定槽位 $t(k,r) = 4 + 16\lfloor(k-1)/4\rfloor + ((k-1)\bmod 4) + 1 + 4(r-1)$，如图 1(b) 所示，严格保证同一物理帧内不存在重传碰撞。

定义含整帧 CP 开销的编码有效频谱效率（严格剔除任何 CRC-16 漏检假通过事件）：

$$
\mathrm{SE}_{\mathrm{cp}} = \frac{K_{\mathrm{info}} \sum S}{L_{\mathrm{otfs}} \sum Q} = \frac{1760}{1027} \cdot \frac{\sum S}{\sum Q} \quad (\text{bps/Hz})
$$

其中 $S \in \{0,1\}$ 仅当 CRC-16 通过且译码比特与原始信息比特逐位全等时取 $1$，$Q \in \{1,2,3,4\}$ 为实际发射次数。

![图 1：五帧 OTFS 导频信息边界、4 进程无冲突 IR-HARQ 槽位交织与冻结编码接收机误差传导链路](../figures/fig1_timing_info_boundary.png)

*图 1：五帧 OTFS 导频预训练与部署信息边界（a）、4 进程无冲突 IR-HARQ 槽位调度（b）及冻结后端接收机误差传导架构（c）。*

---

## 3 多帧带噪导频自监督去噪、传统稀疏收缩与可靠性融合理论

### 3.1 带噪目标条件风险分解与无偏性边界

设第 $t$ 帧（或被遮蔽时频槽位）的带噪导频目标为 $\mathbf{Y}_t = \mathbf{X}_t + \mathbf{N}_t$，模型输入上下文 $\mathbf{C}_t$ 严格不包含被遮目标位置的 I/Q 观测值，样本权重为 $w > 0$。展开带噪加权均方风险 $\mathcal{R}_{\mathrm{noisy}}(f) = \mathbb{E}[w\|f(\mathbf{C}_t) - \mathbf{Y}_t\|_2^2]$ 与干净风险 $\mathcal{R}_{\mathrm{clean}}(f) = \mathbb{E}[w\|f(\mathbf{C}_t) - \mathbf{X}_t\|_2^2]$ 之差：

$$
\mathcal{R}_{\mathrm{noisy}}(f) - \mathcal{R}_{\mathrm{clean}}(f) = \mathbb{E}\!\left[w\|\mathbf{N}_t\|_2^2\right] - 2\,\mathrm{Re}\,\mathbb{E}\!\left[w\langle f(\mathbf{C}_t) - \mathbf{X}_t,\, \mathbf{N}_t \rangle\right]
$$

当且仅当目标噪声满足条件零均值假设 $\mathbb{E}[\mathbf{N}_t \mid \mathbf{X}_t, \mathbf{C}_t, w] = \mathbf{0}$ 时，交叉项严格为零，此时最小化带噪风险等价于最小化干净风险：

$$
\arg\min_f \mathcal{R}_{\mathrm{noisy}}(f) = \arg\min_f \mathcal{R}_{\mathrm{clean}}(f)
$$

值得强调的是，该无偏性质**并不要求相邻帧干净信道严格相等（无需 $\mathbf{X}_t = \mathbf{X}_{t-1}$）**；在时变信道下，最优估计器 $f^*(\mathbf{C}_t) = \mathbb{E}[\mathbf{X}_t \mid \mathbf{C}_t]$ 的不可约最小干净风险由多帧条件协方差给出：

$$
\mathbf{P}_{\mathrm{pred}} = \mathbf{R}_{tt} - \mathbf{R}_{tC}(\mathbf{R}_{CC} + \mathbf{R}_{N})^{-1}\mathbf{R}_{Ct}
$$

而在 144 组受控数值验证中：当目标噪声与上下文独立时，经验超额交叉项最大绝对值仅 `4.64×10⁻³`（蒙特卡洛抽样涨落级）；若引入噪声相关泄漏，实测偏差与理论交叉项 $-2\mathrm{Re}\,\mathbb{E}[w\langle f-\mathbf{X}_t, \mathbf{N}_t\rangle]$ 的最大误差仅 `6.42×10⁻³`，严格证实了上述风险边界。

### 3.2 固定骨干结构、同算力掩码预训练与监督微调协议

所有神经臂共享完全相同的五帧二维残差卷积架构（4 个时延行共享权重并行推理，单 4 行导频窗计算量 `72.92M MACs`；预训练阶段启用共享骨干 + 重建头共 `400,178` 活跃参数，部署阶段采用共享骨干 + 监督解码头共 `400,180` 活跃参数，完整 checkpoint 含冻结历史缓冲共 `441,908` 参数）：输入为单行五帧四通道张量 $\mathbf{X}_{\mathrm{in}} \in \mathbb{R}^{4\times 5\times 16}$（通道依次为导频实部 `I`、虚部 `Q`、归一化对数噪声水平 `ch2` 与有效帧掩码 `vmask`）；特征骨干由输入层 `Conv2d(4→64, 3×3) + GELU` 与 3 个二维残差块 `ResConv2DBlock`（每块含双层 `Conv2d(64→64, 3×3)`、`GroupNorm(8, 64)`、GELU 与残差跳连）组成，提取时空特征 $\mathbf{F}\in\mathbb{R}^{64\times 5\times 16}$；全局动力学分支经 `Conv2d(64→16, 1×1)` 展平为 1,280 维后由 `Linear(1280→128)` 压缩为全局表征 $\mathbf{h}$；部署解码头将当前第 5 帧局部特征 $\mathbf{f}_{\mathrm{cur}}\in\mathbb{R}^{64\times 16}$ 与 $\mathbf{h}$ 经 `Linear(128→32)+GELU` 扩充的 $32\times 16$ 全局特征拼接（96 通道），通过两层 $1\times 1$ 一维卷积 `Conv1d(96→64→2)` 输出残差修正 $\Delta\mathbf{u}$，并由当前帧 `ch2` 驱动 Sigmoid 标量门控 $g_{\mathrm{noise}} = \sigma(w_g\,\mathrm{ch2}_{\mathrm{cur}} + b_g)$ 合成去噪估计：

$$
\hat{\mathbf{u}} = \mathbf{u}_{\mathrm{cur}} + g_{\mathrm{noise}}\,\Delta\mathbf{u}
$$

前期对照消融已证伪潜空间预测（JEPA）与 `SIGReg`/`SADL` 正则化的独立增益，故本文锁定验证的全部预训练臂均彻底移除潜空间分支，仅在 `80,000` 个五帧无标注窗（`320,000` 条时延行）上执行严格同优化步数（`12,500` 步，`18,740` 批视角）的带噪重建：

1. **锁定主候选 `B`（双任务跨帧掩码）**：主视角遮蔽末帧 $t=4$（并按 35% 概率随机丢弃一早期帧），奇数批叠加独立中间帧插值视角（均匀遮蔽 $m \in \{1,2,3\}$），加权损失 $\mathcal{L}_B = 1.5(\mathcal{L}_{\mathrm{last}} + 0.6\,\mathbb{I}_{\mathrm{odd}}\mathcal{L}_{\mathrm{mid}})$，逆方差权重 $w = \mathrm{valid}/(\sigma_p^2 + 0.025)$ 经批均值归一，累计有效监督复数格点 **`143.9M`**；
2. **通用时频掩码 `M_tf`**：随机选定单帧槽位后，按 **`50%/50%` 互斥概率**执行整帧遮蔽或帧内随机 8 点连续多普勒半行遮蔽，仅在被遮位置计算带噪重建损失，同时捕获帧间演进与帧内局部多普勒平滑结构；累计有效监督复数格点 **`105.3M`**（较 `B` 少 **`26.8%`**）；
3. **单任务对照 `P` / `I` 与时序负控 `Shuffle` / `Order`**：`P` 仅做因果末帧预测，`I` 仅做中间帧插值；`Shuffle` 跨独立轨迹置换可见上下文以排查边际分布记忆，`Order` 打乱同窗可见历史顺序以分离集合去噪与严格时序贡献。

下游监督微调采用统一学习率协议 U（骨干与解码头统一 `lr = 2.0e-3`、AdamW、`weight_decay = 2.0e-4`、余弦退火至 `1.0e-5`、第 5 轮后 EMA 衰减 `0.98`），采用带逆行功率加权的复数 L2 监督损失：

$$
w_l = \frac{1}{\bar{P}_l + 0.015}, \qquad \tilde{w}_l = \frac{w_l}{\mathrm{mean}(w_l)}, \qquad \mathcal{L}_{\mathrm{sup}} = \mathbb{E}\!\left[\tilde{w}_l\|\hat{\mathbf{u}}_l - \mathbf{u}_{\mathrm{clean},l}\|_2^2\right] + 0.5\,\mathrm{MSE}(\hat{\mathbf{u}}, \mathbf{u}_{\mathrm{clean}})
$$

其中 $\bar{P}_l$ 为干净时延行平均功率（对空行及极弱径行赋予约 `30×` 权重），并严格依据单种子预算内验证集复合准则 $\mathrm{NMSE}_{\mathrm{all}} + 0.4\,\mathrm{NMSE}_{\mathrm{weak}}$ 选择部署权重。

### 3.3 零训练标签 3 标量频谱稀疏收缩解析模型（`sparse`）

为严格检验神经前端相对经典信号处理的真实工程位置，本文构建了不含任何训练标签的 3 标量频谱稀疏收缩基线 `sparse`。对单行五帧观测 $\mathbf{y}_t \in \mathbb{C}^{16}$（有效掩码 $m_t \in \{0,1\}$、有效帧数 $L = \sum_t m_t$、已知导频域噪声方差 $v_t = \sigma_{p,t}^2$），先沿慢时间维执行 32 点补零 FFT 与归一化功率谱估计，再计算留一偏置校正的跨帧平均频箱信噪比 $a_f$：

$$
\mathbf{z}_t = \frac{1}{4}\mathrm{FFT}_{32}(\mathbf{y}_t), \qquad p_{t,f} = \frac{|z_{t,f}|^2}{v_t}, \qquad a_f = \frac{\sum_{t=0}^{4} m_t\, p_{t,f} - 0.75\,p_{\mathrm{cur},f}}{L - 0.75}
$$

随后仅凭 3 个开发期标定标量（门限中心 `3`、Sigmoid 斜率 `0.75`、维纳截断阈值 `1`）构造纯实数非负收缩增益 $g_f$ 并经截断逆变换还原当前帧：

$$
g_f = \sigma\!\bigl(0.75\sqrt{L}\,(a_f - 3)\bigr)\cdot\max\!\left(0,\,1 - \frac{1}{a_f}\right), \qquad \hat{\mathbf{y}}_{\mathrm{cur}} = 4\,\mathrm{IFFT}_{32}\!\left(\mathbf{z}_{\mathrm{cur}}\odot \mathbf{g}\right)_{0:15}
$$

该解析式具备两项关键物理性质：（1）当 $a_f \le 1$ 时 $g_f \equiv 0$，形成精确**零值死区**；（2）增益 $g_f \ge 0$ 为纯实数，**严格保持当前帧多普勒主峰复相位无畸变**。

### 3.4 带交叉项的可靠性融合与高 SNR 硬旁路

部署阶段，网络读取含当前帧在内的完整五帧观测输出 $\hat{\mathbf{U}}_{\mathrm{net}}$。由于网络输出误差 $\mathbf{e}_1 = \hat{\mathbf{U}}_{\mathrm{net}} - \mathbf{U}_{\mathrm{clean}}$ 与当前帧裸观测噪声 $\mathbf{e}_0 = \mathbf{U}_{\mathrm{cur}} - \mathbf{U}_{\mathrm{clean}}$ 存在不可忽略的相关交叉矩 $c = \mathrm{Re}\,\mathbb{E}[\mathbf{e}_0^{\mathrm{H}}\mathbf{e}_1]$，实际接收机采用基于当前帧谱集中度（PCR）的动态融合系数与高 SNR 硬旁路：

$$
\mathrm{PCR} = \frac{\max_{l,k}|V_{\mathrm{cur}}[l,k]|^2}{\sum_{l,k}|V_{\mathrm{cur}}[l,k]|^2}, \qquad \kappa_{\mathrm{eff}} = 4.0\bigl(1 + 2.5\max(\mathrm{PCR} - 0.55,\, 0)\bigr)
$$

$$
\alpha = \frac{\sigma_p^2}{\sigma_p^2 + \kappa_{\mathrm{eff}}\,\hat{\sigma}_{\mathrm{budget}}^2}, \qquad \mathbf{U}_{\mathrm{fuse}} = \begin{cases} \mathbf{U}_{\mathrm{cur}}, & \alpha < 0.06 \text{（高 SNR 硬旁路）} \\ (1-\alpha)\mathbf{U}_{\mathrm{cur}} + \alpha\hat{\mathbf{U}}_{\mathrm{net}}, & \alpha \ge 0.06 \end{cases}
$$

其中 $\hat{\sigma}_{\mathrm{budget}}^2$ 严格仅由当前种子预算内 22 条验证集高 SNR 序列标定，绝不触碰任何测试标签。需要明确的是，融合态 `sparse_fused` 与 1% 神经前端公平共用同一 22 条验证序列标定融合方差 $\hat{\sigma}_{\mathrm{budget}}^2$（因此 48 种子间存在微小标定方差波动 `se_std = 0.001616`），故属于**零训练标签（融合态共用同预算 22 条验证标定）**；只有未融合纯网 `sparse_net`（开发集 `SE_cp = 1.4371`）才完全不使用验证集干净标签。

---

## 4 编码接收机接口与“目标—检测器三元接口失配”机理

### 4.1 SI-NOMP 无网格提取与固定无矩阵 OpenCL MRC-SIC

融合后的导频观测回填至接收 DD 网格 $\mathbf{Y}_{\mathrm{fuse}}$，定义融合导频总能量 $E_{\mathrm{fuse}} = x_p^2\|\mathbf{U}_{\mathrm{fuse}}\|_F^2$，送入带动态停止门限 $\sigma_{\mathrm{thr}}^2 = (1-\alpha)^2\sigma_w^2 + \alpha^2\min(0.05\sigma_w^2,\,0.012 E_{\mathrm{fuse}}/(4N))$ 的迭代无网格正交匹配追踪（`SI-NOMP`），通过 Candan 三点旁瓣初估、单径阻尼牛顿连续多普勒精修及多径变投影联合分离，提取连续多普勒路径集合 $\{(l_i, \hat{k}_i, \hat{h}_i)\}_{i=1}^{\hat{P}}$。后端检测器严格锁定为冻结的固定 16 迭代无矩阵 OpenCL `Fixed MRC-SIC`（零起始迭代索引 $t \in \{0,\dots,15\}$，阻尼系数 $\omega=0.55$，指数退火 $v_{\mathrm{add}}(t)=0.50\times 0.65^t$，精确 16QAM 软 LLR），经解扰、速率恢复与 5G NR `LDPC BG2` 软合并译码完成闭环传输。

### 4.2 为何离线导频 MSE 更低未必带来更高编码吞吐？

如第 5 节锁定后独立留出实验所示，零训练标签（融合态共用 22 条验证标定）的 `sparse_fused` 不仅击败全部 1% 神经前端，甚至在移动编码吞吐上反超了 100% 满标注神经网络 `A_shared`——尽管 `100% A_shared` 的融合导频 NMSE（`0.0559` vs `0.0678`）与空行虚警率（`14.51%` vs `23.49%`）均**显著低于** `sparse_fused`。这一反例无法由单一空行虚警解释，而是由**三重物理机制共同驱动**：

1. **1% 少标注神经网络的空行残差虚警**：尽管下游微调采用了约 `30×` 逆行功率加权 L2 损失 $w_l = 1/(\bar{P}_l + 0.015)$，光滑 L2 目标仍缺乏精确零死区，导致 1% 卷积网络在无径空时延行保留微弱弥散残差，触发高达 **`64.2%–70.0%`** 的 `SI-NOMP` 空行虚警（轨迹加权平均检出 `8.85` 条径 vs `sparse` `6.35` 条）。但开发集固定高门限消融证实，仅将空行虚警从 `68.2%` 压至 `<1%` 仅回收不足 **`10%`** 的吞吐差距（`+0.0083` / `+0.0033 bps/Hz`）；
2. **100% 满标注模型在占用时延行的低门限过检**：`100% A_shared` 因验证标定方差更小（`0.000323` vs `0.000421`），导致融合权重 $\alpha$ 更高（四移动轨迹加权均值 `0.784` vs `0.734`，均权口径 `0.790` vs `0.741`）、动态停止门限 $\sigma_{\mathrm{thr}}^2/\sigma_w^2$ 更低（轨迹加权 `0.069` vs `0.092`，均权 `0.067` vs `0.088`），进而在非空占用行引入更多多余弱径（如 500 双站平均 `8.17` vs `7.81` 条、`eva_400` 平均 `7.15` vs `7.01` 条），放大了固定 `MRC-SIC` 的干扰对消误差；
3. **`sparse` 频域纯实非负收缩的相位保真优势**：`sparse` 在 32 点补零 FFT 域仅施加纯实数非负缩放增益 $g_f \ge 0$，严格保持当前帧多普勒主峰复相位无畸变，高度契合 `SI-NOMP` 的 Candan 三点相位比估频与双站反向多普勒 / 9 径 EVA 分辨；而多帧 CNN 隐式跨帧平滑引入的细微复相位偏置在强多径移动场景下削弱了贪婪路径分离精度。

---

## 5 锁定后 48 种子独立留出实验与全维度验证

### 5.1 实验协议、隔离门禁与统计口径

所有确认模型均在独立确认随机流（48 个独立种子，流编号 `3702..4998`，与开发 `0..4` 零重叠）下重新训练并完成预算内标定；481 个模型/权重 SHA-256 及 156 批任务配置在生成任何留出测试轨迹前冻结于锁定配置文件 `HOLDOUT_LOCK.json`。单种子内严格执行 `1%`（88 训 + 22 验）$\subset$ `5%`（440 训 + 110 验）嵌套零泄漏，但必须如实披露：跨 48 个独立确认种子在 11,000 标注池上的并集分别覆盖 **`4,206/11,000`（1%）** 与 **`10,085/11,000`（5%）**，因此本文的 `1%` 严格指代单个模型实例的干净标签预算而非跨种子累计仅使用 110 条样本。全链路累计核验 **`6,221,440` 个 TB**（主场景 `4,001,920` + 4 延迟 OOD `2,219,520`），导频保护带最大泄漏 `pilot_gap_max < 10⁻⁹`，共精准检出并从交付计数 `S` 中剔除 `32` 例 CRC-16 漏检假通过（主 `19` 例、OOD `13` 例）。主族 6 项同时覆盖下界结合 100,000 次种子×分层轨迹联合 Bootstrap、Bonferroni $t$ 界与左偏保护临界值 $c_{\mathrm{skew}}(48)=4.4$。独立纯 CPU 复算脚本与官方单次开封统计 `confirm.json`（含全部 600/800 离线指标与 8 组链路终点）往返核对最大绝对误差为 **`0.000e+00`**。

### 5.2 主族六项裁决与 48 种子独立留出全场景结果

表 1 与表 2 给出 48 种子锁定后独立留出的主族六项统计裁决与全场景轨迹聚合编码吞吐全景，图 2 展示了全部 48 个独立确认种子的配对效应分布、95% 联合置信区间与左偏保守同时下界。

**表 1：48 种子锁定后独立留出主族六项同时覆盖统计检验汇总（官方单次开封 `confirm.json`）**

| 主族对比（`B` vs `X`） | 留出终点口径 | 均值 $\Delta$ | 95% 联合 CI | 左偏保守下界 | 胜/负/平 | Holm $p$ | 裁决 |
|---|---|---:|---|---:|---|---:|---|
| **`B` vs `A_shared`（1%）** | 主四移动 `SE_cp` | **`+4.45%`** | `[+3.87%, +5.06%]` | **`+3.43%`** | `48/0/0` | `4.26e-14` | **H1 通过** |
| **安全终点 `B` vs `A_shared`** | 匹配区 NMSE（441窗） | **`+17.09%`** | `[+14.39%, +19.85%]` | **`+12.12%`** | `47/1/0` | `1.04e-12` | **安全通过** |
| `B` vs `M_tf`（1%） | 主四移动 `SE_cp` | `-1.00%` | `[-1.58%, -0.43%]` | `-2.25%` | `15/32/1` | `3.72e-02` | **H2 证伪** |
| `B` vs `P`（1%） | 主四移动 `SE_cp` | `-0.24%` | `[-0.68%, +0.21%]` | `-1.22%` | `19/29/0` | `1.93e-01` | **H2 证伪** |
| **`B` vs `NAFlast`（1%）** | 主四移动 `SE_cp` | **`+6.14%`** | `[+5.17%, +7.16%]` | **`+4.31%`** | `48/0/0` | `4.26e-14` | **H3 优越** |
| `B` vs `sparse`（0%训/22验*） | 主四移动 `SE_cp` | `-6.72%` | `[-7.49%, -5.97%]` | `-7.68%` | `0/48/0` | `4.26e-14` | **H3 劣于** |

*表注：\* `sparse_fused` 去噪器本体 0 训练标签（3 个开发期标定标量），融合方差 $\hat{\sigma}_{\mathrm{budget}}^2$ 与 1% 神经臂公平共用各自种子 22 条验证序列；反方向 `M_tf` 相对 `B` 的增幅为 `+1.05%`（OOD `+1.31%`）。*

**表 2：48 种子独立留出全场景编码吞吐（`SE_cp`，bps/Hz）与误差传导全景表**

| 方法（融合） | 标签口径 | 主四移动 | 500 双站 | 静态 | 4延迟 OOD | 离线 600/800† | 融合 NMSE | 空行虚警 | 首传 BLER |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|
| `sparse` | 0%训/22验* | **1.4670** | **1.6268** | 1.4112 | **1.2479** | 0.2005 / 0.2036 | 0.0678 | 23.49% | **16.63%** |
| `A_shared` | 100% | 1.4521 | 1.5432 | **1.5112** | — | **0.1860 / 0.2027** | **0.0559** | **14.51%** | 17.70% |
| `Ref`（锚点） | 100% | 1.4224 | 1.5254 | 1.5318 | 1.1470 | — | 0.0656 | 25.08% | 20.12% |
| `M_tf` | 5%‡ | 1.3997 | 1.4571 | 1.3585 | — | 0.2244 / 0.2600 | 0.0842 | 62.67% | 22.06% |
| `M_tf` | 1% | 1.3826 | 1.4413 | 1.3385 | 1.1118 | 0.2539 / 0.2914 | 0.0965 | 64.16% | 23.52% |
| `B` | 5%‡ | 1.3825 | 1.4573 | 1.3544 | — | 0.2341 / 0.2747 | 0.0863 | 63.51% | 23.54% |
| `P` | 1% | 1.3719 | 1.4191 | 1.3477 | 1.1001 | 0.2539 / 0.2914 | 0.0933 | 64.98% | 24.47% |
| **`B`（锁定）** | 1% | **1.3684** | **1.4326** | **1.3338** | **1.0976** | **0.2589 / 0.2998** | **0.0959** | **66.82%** | **24.76%** |
| `A_shared` | 1% | 1.3102 | 1.3407 | 1.2331 | 1.0349 | 0.2960 / 0.3498 | 0.1130 | 69.98% | 30.02% |
| `A_shared` | 5%‡ | 1.3078 | 1.3354 | 1.2156 | — | 0.2799 / 0.3348 | 0.1126 | 72.15% | 30.25% |
| `NAFlast` | 1% | 1.2899 | 1.2774 | 1.1897 | 0.9873 | 0.3385 / 0.3795 | 0.1467 | 44.83% | 32.21% |

*表注：\* `sparse_fused` 本体 0 训练标签，融合态共用各自种子 22 条验证序列标定融合方差（未融合纯网 `sparse_net` 开发集 `SE_cp = 1.4371`）；† `离线 600/800†` 列为纯去噪前端未融合离线 NMSE；‡ 5% 臂采用预置 100 轮（`1,400` 更新步）预算，少于 1% 臂 360 轮（`2,160` 步），其中 `5% A_shared` 最优验证轮次顶在第 `98/100` 轮存在欠收敛。*

![图 2：48 种子锁定后独立留出主族六项配对效应、95% 联合置信区间与左偏保护下界分布](../figures/fig5_holdout_48seed_paired_effects.png)

*图 2：48 种子独立留出主族配对效应森林图与逐种子散点（a）及安全匹配工作区、500 双站、4 延迟 OOD 与 5% 预算对照（b）。*

### 5.3 标签效率、同算力消融与跨帧物理机理

图 3 展示了从 1% 到 100% 干净标签预算的完整演进曲线：开发集未融合离线 600+800 合并 NMSE 中，`1% B`（`0.2742`）优于 `10% A_shared`（`0.2790`），展现约 10 倍离线标签效率；且 720 轮 1% 延长对照证实 `1% A_shared` 并未因欠收敛造成虚假优势（`720ep A_shared = 0.3233` 仍显著落后于 `360ep B = 0.2742`）。在 48 种子留出编码链路上，虽然 `1% B`（`1.36842`）亦以 `+4.66%`（`48/48` 全胜）高于预置 100 轮的 `5% A_shared`（`1.30775`），但鉴于 5% 臂仅执行 `14 × 100 = 1,400` 更新步（少于 1% 臂的 `2,160` 步与 2% 臂的 `2,420` 步）且 `5% A_shared` 最优验证轮次顶在第 `98/100` 轮存在欠收敛，本文不将该对比宣称为无条件 5 倍编码链路标签压缩倍数。

![图 3：1%–100% 干净标签预算下的未融合离线导频 NMSE 曲线（a）与 48 种子独立留出编码频谱效率对比（b）](../figures/fig2_label_efficiency_curve.png)

*图 3：开发 5 种子未融合离线标签效率曲线（a）与 48 种子独立留出 1%/5%/100% 编码吞吐对比（b）。*

图 4 的同算力消融明确区分了各组件真实贡献：在相同 `18,740` 批视角下，跨轨迹打乱负控 `Shuffle` 将离线 NMSE 从 `B` 的 `0.2742` 恶化至 `0.3140`（接近纯监督 `0.3270`），同窗顺序打乱 `Order` 退化至 `0.2876`；而通用时频半行+整帧掩码 `M_tf`（离线 `0.2633`，48 种子留出 `1.38258`，较 `B` 高 **`+1.05%`**、OOD 高 **`+1.31%`**）以少 `26.8%` 的有效监督格点略胜 `B`，说明自监督收益源于同轨迹相关带噪上下文的通用掩码重建，而非手工特定的双任务排程。

![图 4：同算力自监督掩码消融（开发 5 种子离线对比与 48 种子锁定后留出主场景/500 双站编码吞吐）](../figures/fig3_equal_compute_ablation.png)

*图 4：18,740 批视角同算力预训练消融（a）与 48 种子锁定后留出主四移动/500 双站编码吞吐（b）。*

图 5(a) 进一步在受控 AR(1) 信道上证实，随帧间相关系数 $\rho$ 从 `1.0` 降至 `0.0`，`B` 相对 `A_shared` 的 5 种子平均相对误差降幅由 **`26.51%`** 单调收缩至 **`7.41%`**（阴影为 ±1 SD；单种子 `s0` 为 `29.65% → 10.13%`），而在 $\rho = 0$ 处仍留存的约 `7.41%` 残余增益源于受控压力生成器跨 5 帧依然共享固定的多普勒支集与路径功率谱。图 5(b) 显示在统一微调学习率协议 U 下，48 种子留出在 `[6, 30] dB` 导频 SNR（对应数据 SNR `-4` 至 `20 dB`）全部七档上，主候选 `B` 均保持正向增益；仅 `M_tf` 在 600 km/h 导频 SNR `(27, 30] dB` 档轻微回落 `-0.5%`。需严格澄清：该 `(27, 30] dB` 档为**导频 SNR（对应数据 SNR `17–20 dB`）**，此时在线高 SNR 硬旁路触发率为 **`0.0%`**，属于高 SNR 边界的轻微模型波动；真正的高 SNR 硬旁路切入点位于**数据 SNR `27–30 dB`（导频 SNR `37–40 dB`）**。

![图 5：受控 AR(1) 5 种子帧间相关性衰减规律（a）与 48 种子留出七档导频 SNR 分层增益（b）](../figures/fig4_innovation_noise_gain.png)

*图 5：AR(1) 创新强度控制下 5 种子自监督增益单调衰减规律（a）及 48 种子留出七档导频 SNR 未融合误差降幅（b）。*

### 5.4 SNR 扫频、三元接口失配、噪声失配、结构 OOD 与硬件开销

图 6(a) 展示了 `4–30 dB` 数据 SNR（`14–40 dB` 导频 SNR）13 点全链路扫频：所有方法在低中 SNR 瀑布区拉开差距（在 `10 dB` 处 `M_tf` 略超 `sparse`），在数据 SNR `27 dB`（轨迹加权旁路率 `15.31%`，四场景均权 `18.36%`）与 `30 dB`（旁路率 `100%`）处平滑切入硬旁路，彻底消除了神经前端引入的高 SNR 额外退化并收敛至裸观测旁路基线 **`1.6770 bps/Hz`**（相对单发理论上限 $1760/1027 = 1.7137\text{ bps/Hz}$ 尚存 `7/320` 个 TB = `2.19%` 残余首传 BLER，源于 9 径 `eva_400` 与 `cutting_350` 后端固有干扰）。图 6(b) 直观呈现了第 4.2 节剖析的三元目标—检测器接口失配：1% 神经前端受制于 `64.2%–70.0%` 空行虚警，而 `100% A_shared` 虽同时具备更低融合 NMSE（`0.0559` vs `0.0678`）与更低空行虚警（`14.51%` vs `23.49%`），仍因占用行低门限过检与跨帧相位平滑在移动链路上略逊于 `sparse`。

![图 6：13 点 BG2 SNR 扫频与高 SNR 旁路率（a）及 48 种子三元目标—检测器接口失配分析（b）](../figures/fig6_snr_sweep_and_bypass.png)

*图 6：13 点 SNR 扫频与旁路曲线（a）及 48 种子留出空行虚警率、融合 NMSE 与编码吞吐关系气泡图（b）。*

图 7(a) 检验了全接收机注入 **`±1/±3/±6 dB` SNR 偏差（对应相反符号的噪声方差偏差 `-1/+1、-3/+3、-6/+6 dB`）** 及频带盲估噪（`Blind Est`）下的鲁棒性：在全部 7 种失配条件下，`B` 与 `M_tf` 始终稳定优于 `A_shared`（如 `-6 dB` SNR 偏差下 `B = 1.2532` 显著优于 `A_shared = 1.1619`），且 `sparse` 保持整体领先。尤为值得关注的是，当注入 `-1 dB` SNR 偏差（即**高估噪声方差 `+1 dB`**）时，因 `SI-NOMP` 动态停止门限随之抬升、有效压制了空行虚警，全部神经前端吞吐反而升至全曲线峰值（`B = 1.4679`、`M_tf = 1.4967`）；反之在方差低估侧（`+1/+3/+6 dB` SNR 偏差）下跌更陡，直接印证了上述门限偏低接口机理。图 7(b) 证实，在全部 4 个时延行均被真实路径占用并带正负非对称多普勒和 10 帧突发深衰落的 48 种子独立结构 OOD 测试（320 移动轨 + 80 双站轨；其中 500 双站 OOD 约 `61.4%` 轨迹触及 $k_{\max,\mathrm{fix}} = 2$ 边界）上，`B` 依然以 **`+6.07%`（`48/48`）** 与 **`+11.84%`（`44/48`）** 击败 `A_shared` 与 `NAFlast`，同时 `sparse` 保持 `1.24787 bps/Hz` 最高水平。

![图 7：SNR/噪声方差失配与盲估噪 BG2 鲁棒性（a）及 48 种子独立 4 延迟全占用结构 OOD 测试（b）](../figures/fig7_noise_mismatch_and_ood.png)

*图 7：SNR 与噪声方差失配及盲估噪 BG2 鲁棒性（a）与 48 种子 4 延迟结构 OOD 编码吞吐（b）。*

图 8 给出本机 RTX 3070 1,000 次随机交错单窗（4×16 导频窗，不含磁盘 I/O）实测计算开销：在同模式 **FP32 eager CUDA** 下，`B`/`M_tf`（`72.92M MACs`）中位数耗时为 **`1.503 ms`**（FP16 eager 为 **`1.731 ms`**），与 `NAFlast` FP32 eager **`1.650 ms`** 处于同一量级（注：`NAFlast` 计算量 `24.46M MACs` 约为 `B` 的 1/3）。经 FP16 CUDA Graph 捕获消除内核启动开销后，`B`/`M_tf` 耗时降至 **`0.306 ms`**（GPU-only）或 **`0.413 ms`**（含 H2D+D2H，P95 `0.681 ms`，峰值显存 `29.33 MB`），且在 200 窗数值校验中 FP16 相对 FP32(no-TF32) 的门限分支翻转为 **`0/200`**。将其与固定 OpenCL `MRC-SIC`（核事件 `0.130 ms`，Host 全程中位数 `0.445 ms`，P95 `0.716 ms`）相加，两模块**中位数之和 `0.858 ms`** 低于单 OTFS 帧时长 `1.070 ms`，但必须客观指出：**二者 P95 尾时延之和达 `1.397 ms`**，且上述数字**尚未计入 CPU/MATLAB 端 `SI-NOMP` 路径提取与 `LDPC BG2` 译码耗时**；相比之下，零训练标签 CPU `sparse` 仅需 **`0.180 ms`**（P95 `0.314 ms`），在当前冻结后端下构成了严格的帕累托前沿。

![图 8：性能—时延帕累托边界（a）与 RTX 3070 单窗各模块中位数/P95 时延分布（b）](../figures/fig8_perf_vs_complexity.png)

*图 8：RTX 3070 1,000 次交错实测单窗时延（含同模式 FP32 eager 对照）与 48 种子编码吞吐权衡（a）及各组件实时预算分解（b）。*

---

## 6 结论、适用边界与未来展望

本文通过预注册 48 种子锁定后独立留出编码链路评估（622 万 TB，独立纯 CPU 复算零误差），对高铁 OTFS 少标注多帧自监督导频去噪给出了经得起零信任审稿检验的科学定性：

1. **确证的正面贡献**：利用无标注连续多帧带噪导频进行掩码自监督预训练，可在单模型实例 1% 干净标签预算下带来稳定、全种子一致的编码链路增益（主四移动 `+4.45%`、500 双站 `+6.88%`、结构 OOD `+6.07%`，`48/48` 全胜），显著超越外部适配神经基线 `NAFlast`（`+6.14%`），在开发集离线导频估计上实现约 10 倍标签效率，并在统一微调学习率协议下完全消除高 SNR 负迁移（匹配区 `+17.09%`）；
2. **诚实划定的边界与被证伪假设**：潜空间预测（JEPA）与手工双任务排程均非必需，通用时频掩码 `M_tf` 监督目标量少 `26.8%` 且性能略优（`+1.05%` 主场景 / `+1.31%` OOD）；在预置 100 轮下 `5% A_shared` 存在欠收敛，故不作无条件 5 倍链路标签压缩宣称；在冻结的贪婪稀疏路径提取（`SI-NOMP`）后端下，受 1% L2 空行虚警（`64.2%–70.0%`）、100% 模型占用行低门限过检与 `sparse` 频域纯实非负增益相位保真三重物理机制共同作用，神经网络移动编码吞吐仍低于零训练标签（融合态共用 22 条验证标定）的 3 标量频谱稀疏收缩 `sparse`；
3. **未来研究方向**：将显式 DD 域支集稀疏性约束（如 $\ell_1$/组稀疏精确零死区）、复相位保真约束与检测器门限自适应机制引入多帧自监督去噪目标，使神经网络同时兼得“低强径 MSE”“零空行虚警”与“无相位畸变”，是突破当前编码链路帕累托前沿的下一阶段核心研究问题。

---

## 参考文献

[1] R. Hadani et al., "Orthogonal time frequency space modulation," in *Proc. IEEE WCNC*, Mar. 2017, pp. 1–6.  
[2] P. Raviteja, K. T. Phan, Y. Hong, and E. Viterbo, "Interference cancellation and iterative detection for orthogonal time frequency space modulation," *IEEE Trans. Wireless Commun.*, vol. 17, no. 10, pp. 6501–6515, Oct. 2018.  
[3] J. Lehtinen et al., "Noise2Noise: Learning image restoration without clean data," in *Proc. ICML*, Jul. 2018, pp. 2965–2974.  
[4] J. Batson and L. Royer, "Noise2Self: Blind denoising by self-supervision," in *Proc. ICML*, Jun. 2019, pp. 524–533.  
[5] J. Lecoq et al., "Removing independent noise in systems neuroscience data using DeepInterpolation," *Nature Methods*, vol. 18, pp. 1401–1408, Nov. 2021.  
[6] B. Mamandipoor, D. Ramasamy, and U. Madhow, "Newtonized orthogonal matching pursuit: Frequency estimation over the continuum," *IEEE Trans. Signal Process.*, vol. 64, no. 19, pp. 5066–5081, Oct. 2016.  
[7] C. Candan, "A method for fine resolution frequency estimation from three DFT samples," *IEEE Signal Process. Lett.*, vol. 18, no. 6, pp. 351–354, Jun. 2011.  
[8] B. Liu et al., "WiFo: Wireless foundation model for channel prediction," *arXiv preprint arXiv:2412.08908*, Dec. 2024.  
[9] S. Gehlot, S. Shinde, S. Srivastava, and S. K. Yadav, "Multi-Snapshot Deep Denoising for Channel Estimation in OTFS Modulated Systems," *arXiv preprint arXiv:2605.29777*, 2026.  
[10] 3GPP TS 38.212, "NR; Multiplexing and channel coding (LDPC BG2 & CRC-16)," Release 17.
