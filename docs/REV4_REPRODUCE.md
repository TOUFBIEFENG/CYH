# V2 Rev4 完整复现与零信任审计命令手册

> **原始执行仓（封存只读）**：`D:\otfs_jepa_v2_rev4_tvt`（分支 `main`）  
> **干净开源发布仓**：`D:\otfs_hsr_selfsup_release`  
> **不可变标签历史**：
> - `rev4-tvt-pre-holdout` @ `760bae63d9285be68b5a6163e167f71a07f31783`（首次留出前冻结）
> - `rev4-tvt-pre-holdout-r2` @ `7511a17aa500ea7cc7895ac04e666a8cabca233e`（启动前 `r4_extended.m` 细胞数组修复冻结；156 批独立留出实际运行版本）
> - `rev4-tvt-complete`（开封复算、8 套学术矢量图与终审报告完结提交）

---

## 一、运行环境与冻结外部依赖

| 项目 | 锁定实测版本 / 路径 |
|---|---|
| 操作系统与内存 | Windows 11，16 GB RAM，电源方案 `野兽模式`（`52521609-efc9-4268-b9ba-67dea73f18b2`） |
| GPU 与驱动 | NVIDIA GeForce RTX 3070 Laptop GPU（8192 MiB），Driver `621.01` |
| Python 虚拟环境 | `D:\otfs_jepa_hsr_clean\.venv\Scripts\python.exe`（Python `3.11.4`，PyTorch `2.6.0+cu124`，CUDA `12.4`，NumPy `2.4.6`，SciPy `1.17.1`，Matplotlib `3.11.2`） |
| MATLAB 环境 | `C:\MATLAB\bin\matlab.exe`（MATLAB R2024a `24.1.0.2537033` + 5G Toolbox `24.1`） |
| 锁定数据 `stage3_fullspeed_data.mat` | SHA-256: `e635b538dc8dac5c1cae78ebb5dbf7c2c004cbfd478902ed9cf1413f304b7bef` |
| 锁定无标注池 `unlabeled_hsr_320k_xnoisy.bin` | SHA-256: `8cabfc99ab98d1b8fa79f26b6f701c57b7132d6fd9ec5bb966b85a36ce4e6f87`（80,000 窗 × 4 行） |
| 锁定 OpenCL MRC 内核 | `otfs_sparse_mrc_16qam_fused.cl`，SHA-256: `3801d7c85c64b16dc12c9bcae01d352c36c801dbc0eb949f76b38aef14a696b4` |
| 锁定历史参考权重 `ref_sup_fixed` | `stage15_5f_sup_best.pt`，SHA-256: `7f4649bcf71d4b63c7f6e6b06ce61014b099f42c38606b570406ed98c7338b06` |
| 留出总配置 `HOLDOUT_LOCK.json` | SHA-256: `406907b36b67c2a50c0843acc36f836564eff45cb5679f884ef9c75c06180d03` |

---

## 二、PowerShell 5.1 标准会话环境变量

```powershell
$rel = 'D:\otfs_hsr_selfsup_release'
Set-Location -LiteralPath $rel
$py = 'D:\otfs_jepa_hsr_clean\.venv\Scripts\python.exe'
$env:PYTHONUTF8 = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:OMP_NUM_THREADS = '2'
$env:OPENBLAS_NUM_THREADS = '1'
```

---

## 三、零信任第三方复核（纯 CPU 只读，耗时 < 60 秒）

无需重训模型或启动 MATLAB，即可在发布仓内基于已归档的 `results_summary/` 重绘全部 8 套高分辨率学术矢量图，或在挂载原始留出日志目录时从磁盘原始 CSV/NPZ 逐位复算全部 48 种子统计：

```powershell
# 1. 若本机挂载原始留出日志（只读），运行独立纯 CPU 复算器并输出至发布仓 results_summary/
#    （自动核验 off_600、off_800 与全部 8 组链路 SE_cp / CI，往返误差 < 1e-12）
& $py -B -u rev4\scripts\standalone_recompute_rev4.py --raw-root 'D:\otfs_jepa_v2_rev4_tvt'

# 2. 基于 results_summary/recompute_summary.json 与 confirm.json 重新生成全部 8 套学术矢量图
& $py -B -u rev4\scripts\make_rev4_tvt_figures.py
# 若仅重绘单张图（例如 fig3）：
& $py -B -u rev4\scripts\make_rev4_tvt_figures.py --only fig3
```

---

## 四、从零全流程复现顺序（如需完整重跑）

1. **阶段一（开发区 21 臂 × 5 种子，75 预训练 + 105 微调）**：`& $py -B -u dev.py` → 标志 `DEV_PRIMARY_COMPLETE`
2. **阶段二（开发选择、NAF、离线、40 臂 BG2 与 7 档标签效率）**：`& $py -B -u stage2.py` → 标志 `STAGE2_COMPLETE`
3. **阶段三（逐帧复核、194 项压力测试、池规模/增强敏感性、13 点 SNR、14 组噪声偏差、5 种子开发 OOD）**：`& $py -B -u stage3.py` → 标志 `STAGE3_COMPLETE`
4. **确认准备（48 种子功效规划、480 臂训练与预算标定、生成 `HOLDOUT_LOCK.json`）**：`& $py -B -u confirm.py prepare` → 标志 `PREPARED <sha>`
5. **冻结前校验与 156 批独立留出评估**（检出标签 `rev4-tvt-pre-holdout-r2` 后运行）：
   ```powershell
   & $py -B -c "from confirm import verify,read,lock; verify(read(lock)); print('VERIFY_OK')"
   & $py -B -u confirm.py evaluate
   ```
   → 标志 `ALL_CHECKED` 与 `results/complete.json`（`156` 批，`6,221,440` TB）。
6. **单次开封**：`& $py -B -u readout.py results/readout_new`

---

## 五、断点续跑与事故档案索引

全部中断与重启均按交接规范归档，完整保存原始日志且零跳轨：
- `archive/incidents/incident_20261230_1707_jsondecode/`：首启 `blind00part00` 前 `jsondecode` 细胞数组索引崩溃现场（零轨迹执行、零留出暴露）。
- `archive/incidents/pause_20261231_1817_gaming/`：`125/156` 批处用户主动暂停并归档半成品 `blind05part14`。
- `archive/incidents/resume_20261231_2347/`：`134/156` 批处归档中断批次 `blind06part08` 并无损续跑至 `156/156`。
