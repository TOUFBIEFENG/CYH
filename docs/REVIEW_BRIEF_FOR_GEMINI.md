# REVIEW BRIEF FOR INDEPENDENT ZERO-TRUST AUDIT (V2 Rev4)

> **Purpose**: Single-page audit index enabling an independent reviewer (e.g., Gemini / Codex / IEEE reviewer) to verify every claim, SHA-256 hash, statistical interval, and counterexample directly from disk artifacts without trusting report prose.

## 1. Repository & Immutable Tag Provenance
- **Execution repo**: `D:\otfs_jepa_v2_rev4_tvt` (branch `main`)
  - Initial pre-holdout freeze tag: `rev4-tvt-pre-holdout` @ `760bae63d9285be68b5a6163e167f71a07f31783` (untouched)
  - Pre-link startup bugfix tag (MATLAB `jsondecode` cell-array compatibility in `scripts/r4_extended.m` prior to 0 trajectories run; crash archived in `archive/incidents/incident_20261230_1707_jsondecode/`): `rev4-tvt-pre-holdout-r2` @ `7511a17aa500ea7cc7895ac04e666a8cabca233e` (untouched)
  - Completion tag: `rev4-tvt-complete` (audit reports, recomputation scripts, and 8 IEEE vector figures)
- **Frozen read-only historical repos (verified 0 changes before & after via `gate.py`)**:
  - `D:\otfs_jepa_hsr_clean` @ `49aa9b3f07e6ff85c737f8e1d64aad95c3be0f53`
  - `D:\otfs_jepa_v2_exp` @ `b62415240d3603136977510297e0710e12ddf88b`
  - `D:\otfs_jepa_v2_rev1` @ `5c9591bc473b1996052d574a7f6c604ffdbaa927`
  - `D:\otfs_jepa_v2_rev2` @ `09fdccd0fb53a6216a73d95137a6affd5fc6696b`
  - `D:\otfs_jepa_v2_rev3_dejepa` @ `f4778f37ba6bd2065e57f3d27130ee04e9c97e17` (1,161 manifest files including 905 untracked `.pt`/`.npz`)

## 2. Core Locked & Unsealed Artifact Absolute Paths
- `D:\otfs_jepa_v2_rev4_tvt\HOLDOUT_LOCK.json` (SHA-256: `406907b36b67c2a50c0843acc36f836564eff45cb5679f884ef9c75c06180d03`)
- `D:\otfs_jepa_v2_rev4_tvt\results\complete.json` (`156` jobs matching lock SHA-256)
- `D:\otfs_jepa_v2_rev4_tvt\results\readout_20270101_061849\confirm.json` (official single-shot unsealing, 48 seeds × 100k bootstrap)
- `D:\otfs_jepa_v2_rev4_tvt\results\standalone_recompute_20270101\recompute_summary.json` (disk-only CPU recomputation; `max_abs_diff = 0.000e+00`)
- `D:\otfs_jepa_v2_rev4_tvt\results\independent\*.npz` (480 blind offline window-energy files; 2,400 × 2 speeds)
- `D:\otfs_jepa_v2_rev4_tvt\results\link\blind00part00..blind07part14\` (156 blind BG2 batches: `r4_bg2_part4.json`, `_per_trajectory.csv`, `_per_tb.csv`, `_worker_audit.jsonl`, `frames.csv`, `verified.json`; total `6,221,440` TBs, `32` CRC false-ACKs detected and excluded)
- `D:\otfs_jepa_v2_rev4_tvt\results\rtx3070_timing_and_precision.json`
- `D:\otfs_jepa_v2_rev4_tvt\results\negative_controls_audit.json` (11/11 negative controls passed)
- `D:\otfs_jepa_v2_rev4_tvt\results\rev3_cpu_diff_audit.json` (pinpoints Rev3 `2.4191e-4` diff to `A_shared_frozen_probe_..._s1` TF32 vs IEEE FP32)
- `D:\otfs_jepa_v2_rev4_tvt\REV4_ARTIFACT_SHA256_MANIFEST.json`
- `D:\otfs_jepa_v2_rev4_tvt\figures\fig1..fig8.{pdf,png}`
- `D:\otfs_jepa_v2_rev4_tvt\REV4_TVT_REPORT.md`, `REV4_NEGATIVE_RESULTS.md`, `REV4_REPRODUCE.md`, `REV4_FREEZE.md`

## 3. Strongest Counterexamples & Preserved Negative Findings
1. **H2 falsified (`M_tf > B`)**: 48-seed blind holdout `B_fused = 1.36842` vs `M_tf_fused = 1.38258` (`-1.00%`, `15/47` wins, 1 tie, 95% CI `[-1.58%, -0.43%]`); OOD `-1.23%` (`13/48`).
2. **H3 non-inferiority falsified (`sparse > all 1% neural arms & edges out 100% A_shared`)**: 48-seed blind holdout `sparse_fused = 1.46701` vs `B_fused = 1.36842` (`-6.72%`, `0/48`), 500 dual-BS `-11.94%` (`0/48`), 4-delay OOD `-12.04%` (`0/48`), and `sparse_fused (1.46701) > A_shared_full_fused (1.45214)` despite `100% A_shared` beating `sparse` on 600 km/h offline pilot NMSE (`0.18597` vs `0.20050`) and main-link fused NMSE (`0.0559` vs `0.0678`). Root cause verified in `verified.json`: empty-delay-row false-path rate under greedy `SI-NOMP` is `64.2%–70.0%` for 1% MSE CNNs vs `23.5%` fused / `0.26%` pure-net for `sparse`.
3. **Cross-seed clean label union**: Individual seed strictly uses `110/11,000` (1%) or `550/11,000` (5%); across 48 confirmation seeds, union covers `4,206/11,000` (1%) and `10,085/11,000` (5%).
4. **Incident & interruption logs preserved (zero dropped trajectories)**:
   - `archive/incidents/incident_20261230_1707_jsondecode/`
   - `archive/incidents/pause_20261231_1817_gaming/`
   - `archive/incidents/resume_20261231_2347/`

## 4. Zero-Trust Verification Commands
```powershell
Set-Location 'D:\otfs_jepa_v2_rev4_tvt'
$py = 'D:\otfs_jepa_hsr_clean\.venv\Scripts\python.exe'
& $py -B gate.py
& $py -B -u scripts\standalone_recompute_rev4.py
& $py -B -u scripts\make_rev4_tvt_figures.py
```
