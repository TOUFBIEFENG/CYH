# 面向高铁 OTFS 系统的少标注多帧带噪导频自监督去噪与编码链路研究

**Self-Supervised Masked Pilot Denoising for High-Speed Railway OTFS: Label Efficiency and Coded Link Boundaries**

本仓库归档面向 350–800 km/h 高速铁路正交时频空（OTFS）系统的完整物理层仿真源码、多帧/时频掩码带噪导频自监督训练与评估管线、**48 个独立确认种子 × 156 批（累计 6,221,440 个传输块）锁定后独立留出 5G NR LDPC-HARQ 链路审计数据**、8 套高分辨率学术矢量图表，以及最新整理的学术论文与复现指南（原生 Word 公式 `.docx` 与矢量 `.pdf`）。

---

## 一、核心实验结论总览（48 种子独立留出实测）

全部结果基于严格冻结的后端接收机（`SI-NOMP` + 固定 16 迭代无矩阵 OpenCL `MRC-SIC` + MATLAB 5G Toolbox `LDPC BG2` + 4 进程无冲突 IR-HARQ），并经纯 CPU 独立复算脚本 `rev4/scripts/standalone_recompute_rev4.py` 往返核对（含 `off_600`、`off_800` 及全链路统计，最大绝对误差 **`0.000e+00`**）。单种子内严格执行 `1%`（88 训 + 22 验）$\subset$ `5%`（440 训 + 110 验）嵌套零泄漏；跨 48 粒确认种子（流编号 `3702..4998`）在 11,000 标注池上的并集分别覆盖 **`4,206/11,000`（1%）** 与 **`10,085/11,000`（5%）**。

| 核心研究问题 | 48 种子独立留出定性结论 | 关键量化指标（`n = 48` 独立种子，主四移动 400 轨 = 6,400 TB/模型） |
|---|---|---|
| **H1：少标注标签效率与高 SNR 安全保护** | **明确通过** | 1% 标签下跨帧自监督 `B`（`1.36842 bps/Hz`）胜同初始化纯监督 `A_shared`（`1.31020`）**`+4.45%`**（**`48/48` 全胜**，95% 联合 CI `[+3.87%, +5.06%]`，左偏保守下界 `+3.43% > 0%`）；匹配高 SNR 工作区 441 窗降误差 **`+17.09%`**（`47/48` 胜）；500 双站 **`+6.88%`**；4 延迟结构 OOD **`+6.07%`**；预置 100 轮下 `1% B` 亦高于 `5% A_shared` **`+4.66%`**（注：5% 仅跑 1,400 步存在欠收敛，不作无条件 5 倍链路压缩宣称） |
| **H2：手工双任务排程 vs 通用时频掩码** | **明确证伪** | 通用时频半行+整帧掩码 `M_tf`（`1.38258 bps/Hz`）稳定高于手工双任务 `B` **`+1.05%`**（即 `B/M_tf - 1 = -1.00%`；OOD `M_tf` 高 **`+1.31%`**，`B/M_tf - 1 = -1.23%`），且监督目标量少 `26.8%`；单任务末帧预测 `P`（`1.37185`）与 `B` 统计不可分 |
| **H3：对比外部神经与零训练标签稀疏收缩** | **分裂（胜外部神经 / 负于经典稀疏）** | 大幅胜过同预算外部神经基线 `NAFlast`（**`+6.14%`**，`48/48` 全胜；500 双站 `+12.53%`；OOD `+11.84%`）；但劣于零训练标签（融合态共用同预算 22 条验证标定）的 3 标量频谱稀疏收缩 `sparse`（`1.46701 bps/Hz`，`B/sparse = -6.72%`，`0/48`）。三元失配拆解证实：1% 神经前端空行虚警 `64.2%–70.0%`（轨迹加权路径 `8.85` vs `sparse` `6.35`）、100% 模型占用行低门限过检及 `sparse` 纯实非负增益相位保真共同驱动该反转 |
| **H4：跨帧时间相关性机理** | **明确支持** | 跨轨迹打乱负控 `Shuffle` 消除几乎全部收益；AR(1) 相关性 $\rho$ 从 `1.0` 降至 `0.0` 时 `B/A_shared` 5 种子平均相对误差降幅由 **`26.51%`** 单调衰减至 **`7.41%`**（单种子 `s0` 为 `29.65% -> 10.13%`；$\rho=0$ 残余源于跨 5 帧共享固定多普勒支集与功率谱） |
| **RTX 3070 实时性实测** | **中位数达标（附边界披露）** | 同模式 FP32 eager 下 `B/M_tf` 为 `1.503 ms`（FP16 eager `1.731 ms`），与 `NAFlast` FP32 eager `1.650 ms`（`24.46M MACs`）同量级；FP16 CUDA Graph 压降至 `0.306 ms`（含 H2D+D2H `0.413 ms`，P95 `0.681 ms`，`0/200` 门限分支翻转）+ OpenCL 固定 `MRC-SIC` Host 全程 `0.445 ms`（P95 `0.716 ms`）= **中位数 `0.858 ms < 1.070 ms`**，但 **P95 合计 `1.397 ms`** 且不含 CPU `SI-NOMP` 与 `LDPC BG2`；CPU `sparse` 仅需 `0.180 ms` |

---

## 二、仓库目录结构与交付文档索引

```text
.
├── README.md                          # 项目总览与复现指南
├── requirements.txt                   # Python 依赖清单
├── exports/
│   ├── docx/                          # 原生 Word 公式(OMML) + 三线表文档
│   │   ├── 00_README_项目总览与复现指南.docx
│   │   └── 01_面向高铁OTFS的少标注多帧自监督导频去噪与编码链路边界_学术论文.docx
│   └── pdf/                           # 矢量 PDF 文档
│       ├── 00_README_项目总览与复现指南.pdf
│       └── 01_面向高铁OTFS的少标注多帧自监督导频去噪与编码链路边界_学术论文.pdf
├── docs/                              # 全套 Markdown 论文与审计报告
│   ├── 01_ACADEMIC_PAPER_TVT_CN_EN.md # 完整中英文学术论文主稿
│   ├── REV4_TVT_REPORT.md             # 48 种子留出终审报告与裁决单
│   ├── REV4_NEGATIVE_RESULTS.md       # 负面结果、证伪假设与失配机理专册
│   ├── REV4_REPRODUCE.md              # 环境与分阶段复现命令手册
│   ├── REV4_FREEZE.md                 # 留出前二次冻结与事故归档记录
│   └── REVIEW_BRIEF_FOR_GEMINI.md     # 第三方零信任交叉审计索引
├── figures/                           # 8 套高分辨率矢量 PDF + 300-DPI PNG
├── src/                               # 冻结 OTFS 物理层、OpenCL MRC 与骨干
│   ├── matlab_phy/                    # 调制解调、非匀速信道、SI-NOMP 与工具
│   ├── kernels/                       # otfs_sparse_mrc_16qam_fused.cl
│   └── models/                        # 五帧二维残差卷积网络 (models.py)
├── rev4/                              # 预注册协议、训练/评测/复算与出图源码
│   ├── scripts/                       # 预训练、微调、基线、BG2、复算与绘图
│   ├── HOLDOUT_LOCK.json              # 48 种子 481 臂与 156 批留出锁定配置
│   ├── design.json & literature_matrix.csv
│   └── confirm.py / readout.py / inference.py / skew_guard.py / ...
├── results_summary/                   # 48 种子开封统计、复算汇总与哈希清单
└── weights_sample/                    # 代表性确认种子(s3702) 最佳权重样本
```

---

## 三、快速复现说明

1. **环境要求**：Python 3.11 + PyTorch 2.6（CUDA 12.4）+ NumPy / SciPy / Matplotlib；端到端编码链路需 MATLAB R2024a + 5G Toolbox 与支持 OpenCL 的 GPU。
2. **数据说明**：原始 320,000 行无标注导频二进制池（`unlabeled_hsr_320k_xnoisy.bin`，SHA-256 `8cabfc99...`）、标注数据集（`stage3_fullspeed_data.mat`，SHA-256 `e635b538...`）及全部 48 种子 622 万 TB 逐帧日志因体积超 GitHub 单文件限制未上传，全量哈希均登记于 `results_summary/REV4_ARTIFACT_SHA256_MANIFEST.json`。
3. **图表与统计只读复核**：在仓库根目录运行 `python -B rev4/scripts/make_rev4_tvt_figures.py` 即可基于 `results_summary/recompute_summary.json` 与 `results_summary/confirm.json` 在纯 CPU 环境下直接重绘全部 8 套图表；若本机保留原始留出日志目录，可运行 `python -B rev4/scripts/standalone_recompute_rev4.py --raw-root <原始实验目录>` 复算全部统计并往返核验 `confirm.json`（误差 `< 1e-12`）。详细分阶段复现命令请参阅 `docs/REV4_REPRODUCE.md`。
