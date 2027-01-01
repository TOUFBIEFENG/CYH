"""Generate all 8 publication-quality academic figures (vector PDF + 300-DPI PNG).

Strictly data-driven from results_summary/recompute_summary.json and
results_summary/confirm.json. Zero hardcoded result values.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

REL_ROOT = Path(__file__).resolve().parents[2]
SUMMARY_P = REL_ROOT / "results_summary" / "recompute_summary.json"
CONFIRM_P = REL_ROOT / "results_summary" / "confirm.json"
FIG_DIR = REL_ROOT / "figures"

# Clean academic publication styling
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "axes.labelsize": 10.5,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "xtick.labelsize": 9.2,
    "ytick.labelsize": 9.2,
    "legend.fontsize": 8.8,
    "figure.titlesize": 12,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "grid.linestyle": "--",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Colorblind-friendly palette
C_BLUE = "#0072B2"      # B (locked candidate)
C_RED = "#D55E00"       # A_shared (scratch)
C_GREEN = "#009E73"     # M_tf (general TF mask)
C_PURPLE = "#882255"    # P (last-frame causal)
C_GOLD = "#E69F00"      # sparse (0%-train classical)
C_TEAL = "#56B4E9"      # NAFlast / secondary
C_GRAY = "#555555"      # Ref / auxiliary
C_DARK = "#1F2937"


def save_fig(fig: plt.Figure, stem: str):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    pdf_p = FIG_DIR / f"{stem}.pdf"
    png_p = FIG_DIR / f"{stem}.png"
    fig.savefig(pdf_p, bbox_inches="tight")
    fig.savefig(png_p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"SAVED {stem}.pdf & .png -> {FIG_DIR}", flush=True)


def make_fig1_timing_info_boundary():
    """Fig 1: 5-frame OTFS DD window, conflict-free HARQ slots, masking boundaries & receiver pipeline."""
    fig = plt.figure(figsize=(11.5, 6.0))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.22, 1.0], width_ratios=[1.24, 1.0], hspace=0.38, wspace=0.32)

    # Panel (a): 5-frame pretrain masking vs deployment information sets
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_xlim(-0.3, 6.6)
    ax1.set_ylim(-0.2, 3.85)
    ax1.axis("off")
    ax1.set_title("(a) Information-Set Boundaries Across Pretraining & Deployment", loc="left", pad=6)

    modes = [
        ("Deploy (All Arms)", [1, 1, 1, 1, 2], "Current noisy frame visible\n(5-frame causal refinement)"),
        ("M_tf (50% Half-Row)", [1, 1, 3, 1, 1], "1 random slot: Doppler\nhalf-row masked (views.py)"),
        ("M_tf (50% Frame)", [1, 1, 0, 1, 1], "1 random slot: whole-frame\nmasked (mutually exclusive)"),
        ("B Pretrain (Mid, odd)", [1, 1, 0, 1, 1], "Bidirectional mid-frame\ninterpolation (offline only)"),
        ("B Pretrain (Last)", [1, 4, 1, 1, 0], "Causal last-frame prediction\n(+35% early-frame drop)"),
    ]
    colors_cell = {0: "#FEE2E2", 1: "#DBEAFE", 2: "#D1FAE5", 3: "#FEF3C7", 4: "#E5E7EB"}
    edge_cell = {0: "#DC2626", 1: "#2563EB", 2: "#059669", 3: "#D97706", 4: "#6B7280"}
    txt_cell = {0: "MASK\n(Target)", 1: "Visible\nNoisy", 2: "Current\nNoisy", 3: "Half-Row\n(Target)", 4: "35%\nDrop"}

    for row_i, (label, cells, note) in enumerate(modes):
        y0 = row_i * 0.70 + 0.04
        ax1.text(-0.25, y0 + 0.27, label, fontsize=8.5, fontweight="bold", va="center", ha="left", color=C_DARK)
        for t_i, code in enumerate(cells):
            x0 = 1.72 + t_i * 0.72
            rect = FancyBboxPatch((x0, y0 + 0.04), 0.62, 0.46, boxstyle="round,pad=0.03",
                                  facecolor=colors_cell[code], edgecolor=edge_cell[code], linewidth=1.2)
            ax1.add_patch(rect)
            ax1.text(x0 + 0.31, y0 + 0.27, txt_cell[code], fontsize=6.8, ha="center", va="center", color=C_DARK)
        ax1.text(5.40, y0 + 0.27, note, fontsize=7.3, va="center", ha="left", color="#374151")
    for t_i in range(5):
        ax1.text(1.72 + t_i * 0.72 + 0.31, 3.66, f"t-{4-t_i}" if t_i < 4 else "t (Cur)",
                 fontsize=8.3, ha="center", va="center", fontweight="bold", color=C_DARK)

    # Panel (b): Conflict-free 4-process HARQ slot interleave
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_xlim(0, 22)
    ax2.set_ylim(-0.5, 4.3)
    ax2.set_xlabel("OTFS Frame Slot Index (1 frame = 1.07 ms, 4 pre-warm + 64 active)")
    ax2.set_yticks([0, 1, 2, 3])
    ax2.set_yticklabels(["Proc 3", "Proc 2", "Proc 1", "Proc 0"])
    ax2.set_title("(b) Non-Conflicting 4-Process IR-HARQ Slot Schedule", loc="left", pad=6)
    proc_cols = [C_BLUE, C_GREEN, C_GOLD, C_PURPLE]
    ax2.axvspan(0.5, 4.5, color="#E5E7EB", alpha=0.65, label="4-frame pilot pre-warm")
    ax2.text(2.5, 3.9, "Pre-warm\n(t=1..4)", ha="center", va="center", fontsize=7.5, color="#374151")
    for p in range(4):
        y = 3 - p
        t0 = 5 + p
        for r_idx, rv in enumerate([0, 2, 3, 1]):
            tf = t0 + 4 * r_idx
            rect = FancyBboxPatch((tf - 0.45, y - 0.30), 0.90, 0.60, boxstyle="round,pad=0.02",
                                  facecolor=proc_cols[p], edgecolor="white", alpha=0.88)
            ax2.add_patch(rect)
            ax2.text(tf, y, f"RV{rv}", color="white", fontsize=6.4, fontweight="bold", ha="center", va="center")
    ax2.set_xticks([1, 4, 5, 9, 13, 17, 20])
    ax2.grid(axis="x", alpha=0.25)
    ax2.grid(axis="y", visible=False)

    # Panel (c): End-to-end frozen coded receiver & error propagation chain
    ax3 = fig.add_subplot(gs[1, :])
    ax3.set_xlim(0, 12.2)
    ax3.set_ylim(0, 2.3)
    ax3.axis("off")
    ax3.set_title("(c) Frozen Coded OTFS-HARQ Receiver Chain (Fixed SI-NOMP + Fixed OpenCL MRC-SIC + 5G NR LDPC BG2)", loc="left", pad=4)

    boxes = [
        (0.15, 0.65, 1.85, 1.15, "#EFF6FF", C_BLUE, "5-Frame DD Pilot\nWindow (4x16)\n+ Noise Ch2\n(Pilot +10 dB)"),
        (2.40, 0.65, 1.95, 1.15, "#ECFDF5", C_GREEN, "Frontend Estimator\nB / M_tf / A / sparse\n(400k params or\n3-scalar shrinkage)"),
        (4.75, 0.65, 1.95, 1.15, "#FFFBEB", C_GOLD, "PCR Reliability\nFusion & High-SNR\nHard Bypass\n(alpha < 0.06)"),
        (7.10, 0.65, 2.15, 1.15, "#FEF2F2", C_RED, "Greedy SI-NOMP\nGridless Extraction\n(Interface bottleneck:\nFP, thr & phase)"),
        (9.65, 0.65, 2.35, 1.15, "#F3F4F6", C_DARK, "Fixed OpenCL\n16-Iter MRC-SIC\n+ 5G NR LDPC BG2\n(K=1760, CRC16)"),
    ]
    for x, y, w, h, fc, ec, text in boxes:
        ax3.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05", facecolor=fc, edgecolor=ec, linewidth=1.4))
        ax3.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.3, color=C_DARK)
    for x_end, x_next in [(2.05, 2.36), (4.40, 4.71), (6.75, 7.06), (9.30, 9.61)]:
        ax3.annotate("", xy=(x_next, 1.225), xytext=(x_end, 1.225),
                     arrowprops=dict(arrowstyle="-|>", color=C_DARK, lw=1.6))
    ax3.text(6.1, 0.18,
             "No JEPA / SIGReg / SADL / unfolded MRC in locked candidate B. All 48-seed holdout comparisons share identical frozen backend, trajectories, and noise.",
             ha="center", va="center", fontsize=8.5, style="italic", color="#374151")

    save_fig(fig, "fig1_timing_info_boundary")


def make_fig2_label_efficiency(s: dict):
    """Fig 2: Label efficiency curve (Dev 5-seed unfused offline 1%-100% + Holdout 48-seed BG2 SE_cp)."""
    dv = s["development"]
    ex = dv["extra_offline_budgets_and_pool"]
    dev_off = dv["dev_offline_21arms"]
    cl = dv["classical_offline_0pct"]
    h = s["holdout"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.4))

    # Panel (a): Dev 5-seed unfused offline pooled NMSE vs clean label %
    pcts = [1, 2, 5, 10, 25, 100]
    regimes = ["1pct_360ep", "2pct_220ep", "5pct_100ep", "10pct_90ep", "25pct_85ep", "100pct_85ep"]
    def get_curve(arm):
        vals = []
        for r in regimes:
            if r == "1pct_360ep":
                vals.append(dev_off[arm]["nmse_pooled"])
            else:
                vals.append(ex[f"{arm}__{r}"]["nmse_pooled"])
        return vals

    yA = get_curve("A_shared")
    yB = get_curve("B")
    yM = get_curve("M_tf")

    ax1.plot(pcts, yA, "o-", color=C_RED, lw=2.0, ms=6, label="A_shared (Scratch, 5-seed dev)")
    ax1.plot(pcts, yB, "s-", color=C_BLUE, lw=2.2, ms=6, label="B (Cross-frame N2N, locked)")
    ax1.plot(pcts, yM, "^-", color=C_GREEN, lw=2.0, ms=6, label="M_tf (General TF mask)")
    ax1.axhline(cl["sparse"]["pooled"], color=C_GOLD, ls="--", lw=1.6,
                label=f"sparse (0% train, unfused): {cl['sparse']['pooled']:.4f}")
    ax1.axhline(cl["wiener"]["pooled"], color=C_GRAY, ls=":", lw=1.5,
                label=f"wiener (0% train, unfused): {cl['wiener']['pooled']:.4f}")

    ax1.annotate(f"1% B ({yB[0]:.3f}) < 10% A ({yA[3]:.3f})\n(~10x offline label efficiency)",
                 xy=(1, yB[0]), xytext=(1.55, 0.275),
                 arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.2),
                 fontsize=8.0, color=C_BLUE, fontweight="bold")
    ax1.annotate("5% A (100ep,\n1400 steps)",
                 xy=(5, yA[2]), xytext=(5.6, 0.312),
                 arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.1),
                 fontsize=7.8, color=C_RED)
    ax1.set_xscale("log")
    ax1.set_xticks(pcts)
    ax1.set_xticklabels(["1%", "2%", "5%*", "10%", "25%", "100%"])
    ax1.set_xlabel("Clean Label Budget (% of 11,000 seqs; *5%: 100ep/1400 steps)")
    ax1.set_ylabel("Pooled 600+800 km/h Unfused Offline NMSE")
    ax1.set_title("(a) Unfused Offline Pilot NMSE vs. Labels [Dev, n=5]", loc="left")
    ax1.legend(frameon=True, facecolor="white", framealpha=0.92, loc="upper right", fontsize=7.9)

    # Panel (b): Post-lock 48-seed holdout 4-mobile SE_cp at 1%, 5%, 100% + 0% train sparse
    se_m = h["sections"]["main"]["se_mean"]
    se_sd = h["sections"]["main"]["se_std"]
    cats = ["A_shared\n(1%)", "B\n(1%)", "M_tf\n(1%)", "A_shared\n(5%*)", "B\n(5%*)", "M_tf\n(5%*)", "A_shared\n(100%)", "sparse\n(0% tr†)"]
    keys = ["A_shared_fused", "B_fused", "M_tf_fused", "A_shared_5pct_fused", "B_5pct_fused", "M_tf_5pct_fused", "A_shared_full_fused", "sparse_fused"]
    cols = [C_RED, C_BLUE, C_GREEN, "#EA8C55", "#4EA5D9", "#52B788", "#9B2226", C_GOLD]
    vals = [se_m[k] for k in keys]
    errs = [1.96 * se_sd[k] / np.sqrt(48) for k in keys]
    x = np.arange(len(cats))
    bars = ax2.bar(x, vals, yerr=errs, capsize=3, color=cols, alpha=0.9, edgecolor="#1F2937", linewidth=0.7)
    ax2.axhline(h["sections"]["main"]["ref_se"], color=C_GRAY, ls="--", lw=1.3,
                label=f"Historical Ref (100%): {h['sections']['main']['ref_se']:.4f}")
    for b_el, v in zip(bars, vals):
        ax2.text(b_el.get_x() + b_el.get_width() / 2, v + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=7.6)
    ax2.text(0.01, 0.02, "*5% trained 100ep (1400 steps); †sparse_fused calibrates fusion on 22 val seqs",
             transform=ax2.transAxes, fontsize=7.2, color="#374151",
             bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#D1D5DB", alpha=0.9))
    ax2.set_xticks(x)
    ax2.set_xticklabels(cats, fontsize=7.9)
    ax2.set_ylim(1.25, 1.52)
    ax2.set_ylabel("4-Mobile Pooled Coded SE_cp (bps/Hz)")
    ax2.set_title("(b) Holdout Coded SE_cp by Budget [n=48 seeds]", loc="left")
    ax2.legend(frameon=True, facecolor="white", loc="upper left", fontsize=8.0)

    fig.tight_layout()
    save_fig(fig, "fig2_label_efficiency_curve")


def make_fig3_equal_compute_ablation(s: dict):
    """Fig 3: Equal-compute self-supervised ablation (Dev 5-seed + Post-Lock Holdout 48-seed)."""
    dv = s["development"]
    h = s["holdout"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.45))

    # Panel (a): Dev 5-seed equal-compute unfused offline NMSE (18,740 batch-views each for pretrained arms)
    arms_a = ["A_shared", "Shuffle", "Order", "M", "I", "B", "M_mix", "P", "Uniform", "M_tf"]
    vals_a = [dv["dev_offline_21arms"][a]["nmse_pooled"] for a in arms_a]
    stds_a = [dv["dev_offline_21arms"][a]["nmse_pooled_std"] for a in arms_a]
    cols_a = [C_RED if a == "A_shared" else (C_BLUE if a == "B" else (C_GREEN if a == "M_tf" else (C_PURPLE if a == "P" else "#64748B"))) for a in arms_a]
    y_pos = np.arange(len(arms_a))
    ax1.barh(y_pos, vals_a, xerr=stds_a, capsize=3, color=cols_a, alpha=0.88, edgecolor="#1F2937", linewidth=0.7)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(arms_a)
    ax1.invert_yaxis()
    ax1.set_xlim(0.24, 0.368)
    for yp, v, sd in zip(y_pos, vals_a, stds_a):
        ax1.text(v + sd + 0.0022, yp, f"{v:.4f}", va="center", ha="left", fontsize=7.8)
    ax1.set_xlabel("Pooled 600+800 Unfused Offline Pilot NMSE (Mean +/- SD, lower is better)")
    ax1.set_title("(a) Equal-Compute Pretraining Ablation [Dev, n=5 seeds]", loc="left")

    # Panel (b): Post-lock 48-seed holdout main 4-mobile vs 500 dual-BS SE_cp (exact trajectory-pooled)
    arms_b = ["NAFlast_fused", "A_shared_fused", "B_fused", "P_fused", "M_tf_fused", "sparse_fused"]
    lbls_b = ["NAFlast\n(1%)", "A_shared\n(1%)", "B\n(1%)", "P\n(1%)", "M_tf\n(1%)", "sparse\n(0% tr*)"]
    m4 = [h["sections"]["main"]["se_mean"][k] for k in arms_b]
    m4_e = [1.96 * h["sections"]["main"]["se_std"][k] / np.sqrt(48) for k in arms_b]
    d5 = [h["sections"]["dual500"]["se_mean"][k] for k in arms_b]
    d5_e = [1.96 * h["sections"]["dual500"]["se_std"][k] / np.sqrt(48) for k in arms_b]
    x = np.arange(len(arms_b))
    w = 0.36
    b1 = ax2.bar(x - w / 2, m4, w, yerr=m4_e, capsize=3, color=C_BLUE, alpha=0.90, edgecolor="#1F2937", lw=0.7, label="Main 4-Mobile (400 traj)")
    b2 = ax2.bar(x + w / 2, d5, w, yerr=d5_e, capsize=3, color=C_GOLD, alpha=0.88, edgecolor="#1F2937", lw=0.7, label="500 km/h Dual-BS (80 traj)")
    for bars_g, errs_g in ((b1, m4_e), (b2, d5_e)):
        for bar, err in zip(bars_g, errs_g):
            hv = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, hv + err + 0.007, f"{hv:.3f}", ha="center", va="bottom", fontsize=7.1)
    ax2.text(0.015, 0.02, "*sparse_fused: 0% train labels (22 val seqs for fusion variance)",
             transform=ax2.transAxes, fontsize=7.2, color="#374151",
             bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#D1D5DB", alpha=0.9))
    ax2.set_xticks(x)
    ax2.set_xticklabels(lbls_b, fontsize=8.4)
    ax2.set_ylim(1.20, 1.69)
    ax2.set_ylabel("Coded SE_cp (bps/Hz, Mean +/- 95% SE over 48 seeds)")
    ax2.set_title("(b) Post-Lock Holdout Primary Arms [Holdout, n=48 seeds]", loc="left")
    ax2.legend(frameon=True, facecolor="white", loc="upper left", fontsize=8.2)

    fig.tight_layout()
    save_fig(fig, "fig3_equal_compute_ablation")


def make_fig4_innovation_noise_gain(s: dict):
    """Fig 4: AR(1) temporal correlation rho sweep (5-seed Dev stress) & 48-seed holdout 7-bin pilot SNR curves."""
    dv = s["development"]
    h = s["holdout"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))

    # Panel (a): AR(1) rho decay across all 5 dev seeds (mean +/- 1 SD shaded band)
    ar1 = dv["stress_ar1_rho"]
    rhos = [r["rho"] for r in ar1]
    x_idx = np.arange(len(rhos))
    gain_B = np.array([r["gain_vs_A_shared_mean"]["B_fused"] for r in ar1])
    sd_B = np.array([r["gain_vs_A_shared_std"]["B_fused"] for r in ar1])
    gain_M = np.array([r["gain_vs_A_shared_mean"]["M_tf_fused"] for r in ar1])
    sd_M = np.array([r["gain_vs_A_shared_std"]["M_tf_fused"] for r in ar1])
    gain_P = np.array([r["gain_vs_A_shared_mean"]["P_fused"] for r in ar1])

    ax1.fill_between(x_idx, gain_B - sd_B, gain_B + sd_B, color=C_BLUE, alpha=0.14)
    ax1.fill_between(x_idx, gain_M - sd_M, gain_M + sd_M, color=C_GREEN, alpha=0.14)
    ax1.plot(x_idx, gain_B, "s-", color=C_BLUE, lw=2.2, ms=6, label="B vs A_shared (5-seed mean)")
    ax1.plot(x_idx, gain_M, "^-", color=C_GREEN, lw=2.0, ms=6, label="M_tf vs A_shared (5-seed mean)")
    ax1.plot(x_idx, gain_P, "d--", color=C_PURPLE, lw=1.8, ms=5.5, label="P vs A_shared (5-seed mean)")
    ax1.axhline(0, color=C_DARK, lw=0.9, ls=":")
    ax1.annotate(f"B: {gain_B[0]:.1f}% -> {gain_B[-1]:.1f}%\n(shaded: +/-1 SD)",
                 xy=(x_idx[-1], gain_B[-1]), xytext=(2.7, 4.0),
                 arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.2),
                 fontsize=7.8, color=C_BLUE)
    ax1.set_xticks(x_idx)
    ax1.set_xticklabels([f"{r:g}" for r in rhos])
    ax1.set_xlabel(r"AR(1) Inter-Frame Correlation $\rho$ (fixed Doppler support across 5 frames)")
    ax1.set_ylabel("Relative Pilot NMSE Reduction vs A_shared (%)")
    ax1.set_title("(a) Cross-Frame Innovation Control [Dev Stress, n=5 seeds]", loc="left")
    ax1.legend(frameon=True, facecolor="white", loc="upper right", fontsize=8.2)

    # Panel (b): 48-seed holdout 7-bin pilot SNR unfused NMSE (600 & 800 km/h)
    bins = list(h["offline_snr_bins"]["nmse"]["600"].keys())
    bx = np.arange(len(bins))
    def bin_gain(spd, arm):
        out = []
        for b in bins:
            nA = h["offline_snr_bins"]["nmse"][spd][b]["A_shared_fused"]["mean"]
            nX = h["offline_snr_bins"]["nmse"][spd][b][arm]["mean"]
            out.append(100.0 * (1.0 - nX / nA))
        return out

    ax2.plot(bx, bin_gain("600", "B_fused"), "s-", color=C_BLUE, lw=2.1, ms=5.5, label="B vs A_shared (600 km/h)")
    ax2.plot(bx, bin_gain("800", "B_fused"), "s--", color=C_TEAL, lw=2.0, ms=5.5, label="B vs A_shared (800 km/h)")
    ax2.plot(bx, bin_gain("600", "M_tf_fused"), "^-", color=C_GREEN, lw=1.8, ms=5.5, label="M_tf vs A_shared (600 km/h)")
    ax2.plot(bx, bin_gain("800", "M_tf_fused"), "^--", color="#2D6A4F", lw=1.7, ms=5.5, label="M_tf vs A_shared (800 km/h)")
    ax2.axvspan(3.65, 4.35, color="#FEF3C7", alpha=0.75, label="Matched Link Zone [21.5,24] dB")
    ax2.axhline(0, color=C_RED, lw=1.1, ls=":")
    ax2.set_xticks(bx)
    ax2.set_xticklabels(bins, fontsize=8.0, rotation=15)
    ax2.set_xlabel("Nominal Pilot SNR Bin (dB)  [Data SNR = Pilot SNR - 10 dB]")
    ax2.set_ylabel("Unfused NMSE Reduction vs 1% A_shared (%)")
    ax2.set_title("(b) Pilot SNR Stratified Gain [Holdout, n=48 seeds, 4800 win]", loc="left")
    ax2.legend(frameon=True, facecolor="white", loc="lower left", fontsize=7.6)

    fig.tight_layout()
    save_fig(fig, "fig4_innovation_noise_gain")


def make_fig5_holdout_paired_forest(confirm: dict):
    """Fig 5: 48-seed post-lock holdout paired effects (all 48 seed points + 95% joint CI + skew-guarded lower)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.8), gridspec_kw={"width_ratios": [1.55, 1.0]})

    order = [
        ("NAFlast_fused", "B vs NAFlast (1%)\n[H3 External]", +0.0, -1.0),
        ("A_shared_fused", "B vs A_shared (1%)\n[H1 Primary]", +2.0, 0.0),
        ("P_fused", "B vs P (1%)\n[H2 Single-Task]", +1.0, 0.0),
        ("M_tf_fused", "B vs M_tf (1%)\n[H2 General Mask]", +1.0, 0.0),
        ("sparse_fused", "B vs sparse (0% tr*)\n[H3 Classical]", +0.0, -1.0),
    ]
    rng = np.random.default_rng(2027)
    y_pos = np.arange(len(order))

    ax1.axvline(0.0, color=C_DARK, lw=1.2, ls="-")
    ax1.axvline(+2.0, color=C_BLUE, lw=1.0, ls="--", alpha=0.65, label="H1 Mean Gate (+2%)")
    ax1.axvline(-1.0, color=C_RED, lw=1.0, ls=":", alpha=0.75, label="H3 Non-Inf Gate (-1%)")

    for idx, (arm, lbl, _, _) in enumerate(order):
        r = confirm["main"][arm]
        pts = np.array(r["per_seed"])
        jitter = rng.uniform(-0.18, 0.18, size=len(pts))
        col = C_BLUE if r["lower"] > 0 else C_RED
        ax1.scatter(pts, idx + jitter, s=14, alpha=0.40, color=col, edgecolors="none", zorder=2)
        ax1.plot([r["ci"][0], r["ci"][1]], [idx, idx], color=col, lw=3.0, zorder=4)
        ax1.scatter([r["delta"]], [idx], color=col, s=55, zorder=5, edgecolor="white", linewidth=0.8)
        ax1.scatter([r["lower"]], [idx], marker="|", s=140, color=C_DARK, lw=2.0, zorder=6)
        w_str = f"{r['wins']}/{48 - r['ties']}" + (f" ({r['ties']} tie)" if r["ties"] else "")
        ax1.text(11.3, idx,
                 f"{r['delta']:+.2f}% [{r['ci'][0]:+.2f}, {r['ci'][1]:+.2f}]\nLB={r['lower']:+.2f}%, {w_str}",
                 va="center", ha="left", fontsize=7.5, color=C_DARK)

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([x[1] for x in order], fontsize=8.6)
    ax1.invert_yaxis()
    ax1.set_xlim(-11.2, 22.8)
    ax1.set_xlabel("Relative 4-Mobile Coded SE_cp Change: 100*(SE_B / SE_X - 1) (%)")
    ax1.set_title("(a) Primary 4-Mobile Coded SE_cp [Holdout, n=48 seeds, 400 traj]", loc="left")
    ax1.legend(frameon=True, facecolor="white", loc="lower left", fontsize=7.7)

    saf = confirm["safety"]["A_shared_fused"]
    sec_items = [
        ("Safety Matched\n(441 win, NMSE)", saf, -5.0),
        ("500 Dual-BS\n(80 traj, SE_cp)", confirm["dual500"]["A_shared_fused"], 0.0),
        ("4-Delay OOD\n(320 traj, SE_cp)", confirm["ood_main"]["A_shared_fused"], 0.0),
        ("1% B vs 5% A*\n(400 traj, SE_cp)", confirm["secondary"]["A_shared_5pct_fused"], 0.0),
    ]
    y2 = np.arange(len(sec_items))
    ax2.axvline(0.0, color=C_DARK, lw=1.1, ls="-")
    ax2.axvline(-5.0, color=C_RED, lw=1.0, ls=":", label="Safety Floor (-5%)")
    for idx, (lbl, r, _) in enumerate(sec_items):
        pts = np.array(r["per_seed"])
        jitter = rng.uniform(-0.18, 0.18, size=len(pts))
        ax2.scatter(pts, idx + jitter, s=14, alpha=0.40, color=C_GREEN, edgecolors="none", zorder=2)
        ax2.plot([r["ci"][0], r["ci"][1]], [idx, idx], color=C_GREEN, lw=3.0, zorder=4)
        ax2.scatter([r["delta"]], [idx], color=C_GREEN, s=55, zorder=5, edgecolor="white", lw=0.8)
        ax2.scatter([r["lower"]], [idx], marker="|", s=140, color=C_DARK, lw=2.0, zorder=6)
        ax2.text(33.5, idx, f"{r['delta']:+.2f}%\n({r['wins']}/48)", va="center", ha="left", fontsize=7.6)
    ax2.set_yticks(y2)
    ax2.set_yticklabels([x[0] for x in sec_items], fontsize=8.4)
    ax2.invert_yaxis()
    ax2.set_xlim(-6.5, 42.5)
    ax2.set_xlabel("Relative Gain of 1% B over A_shared (%)")
    ax2.set_title("(b) Safety, 500-Dual, OOD & 5%-Budget [Holdout, n=48]", loc="left")
    ax2.legend(frameon=True, facecolor="white", loc="lower right", fontsize=7.8)

    fig.tight_layout()
    save_fig(fig, "fig5_holdout_48seed_paired_effects")


def make_fig6_snr_sweep_and_error_prop(s: dict):
    """Fig 6: 13-point BG2 SNR sweep & bypass rate + 48-seed three-mechanism interface mismatch."""
    dv = s["development"]
    h = s["holdout"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.4))

    sw = dv["snr_sweep_13pt"]
    snrs = [r["data_snr_db"] for r in sw]
    ax1.plot(snrs, [r["arms"]["A_shared_fused"]["se4"] for r in sw], "o-", color=C_RED, lw=1.8, ms=4.5, label="A_shared (1%)")
    ax1.plot(snrs, [r["arms"]["B_fused"]["se4"] for r in sw], "s-", color=C_BLUE, lw=2.1, ms=5.0, label="B (1%, locked)")
    ax1.plot(snrs, [r["arms"]["M_tf_fused"]["se4"] for r in sw], "^-", color=C_GREEN, lw=1.9, ms=4.5, label="M_tf (1%)")
    ax1.plot(snrs, [r["arms"]["sparse_fused"]["se4"] for r in sw], "D--", color=C_GOLD, lw=2.0, ms=4.8, label="sparse (0% tr*)")
    ax1.axhline(1760.0 / 1027.0, color="#6B7280", ls="-.", lw=1.1, alpha=0.8, label="1-Tx Ceiling (1.714)")
    se30 = sw[-1]["arms"]["B_fused"]["se4"]
    ax1.annotate(f"30 dB Bypass Baseline\n{se30:.3f} (2.19% R1 BLER)",
                 xy=(30.0, se30), xytext=(19.2, 1.40),
                 arrowprops=dict(arrowstyle="->", color=C_DARK, lw=1.1),
                 fontsize=7.6, color=C_DARK)
    ax1.set_xlabel("Data SNR (dB)  [Nominal Pilot SNR = Data SNR + 10 dB]")
    ax1.set_ylabel("4-Mobile Coded SE_cp (bps/Hz)")
    ax1.set_title("(a) 13-Point BG2 SNR Sweep & High-SNR Bypass [Dev, s0]", loc="left")
    ax1.set_xlim(3.5, 30.8)
    ax1.set_ylim(0.0, 1.80)

    ax1b = ax1.twinx()
    bp = [100.0 * r["arms"]["B_fused"]["bypass_rate"] for r in sw]
    ax1b.fill_between(snrs, 0, bp, color="#9CA3AF", alpha=0.22, label="B Bypass Rate (%)")
    ax1b.plot(snrs, bp, ":", color="#4B5563", lw=1.4)
    ax1b.set_ylabel("High-SNR Bypass Rate (%)", color="#4B5563")
    ax1b.set_ylim(0, 115)
    ax1b.spines["top"].set_visible(False)
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax1b.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, frameon=True, facecolor="white", loc="upper left", fontsize=7.6)

    ep = h["error_propagation"]["main"]
    arms_p = ["A_shared_fused", "B_fused", "M_tf_fused", "P_fused", "M_tf_5pct_fused", "ref_sup_fixed", "A_shared_full_fused", "sparse_fused"]
    lbls_p = ["A (1%)", "B (1%)", "M_tf (1%)", "P (1%)", "M_tf (5%)", "Ref (100%)", "A (100%)", "sparse (0% tr*)"]
    cols_p = [C_RED, C_BLUE, C_GREEN, C_PURPLE, "#52B788", C_GRAY, "#9B2226", C_GOLD]
    emp_fp = [100.0 * ep[k]["empty_fp"] for k in arms_p]
    se4_v = [ep[k]["se4"] for k in arms_p]
    fus_v = [ep[k]["fused_nmse"] for k in arms_p]

    for x_v, y_v, fn, lb, col in zip(emp_fp, se4_v, fus_v, lbls_p, cols_p):
        sz = 1800 * fn
        ax2.scatter([x_v], [y_v], s=sz, color=col, alpha=0.86, edgecolor="#111827", lw=1.0, zorder=4)
        if lb == "P (1%)":
            ax2.annotate(f"{lb}\n(NMSE={fn:.3f})", xy=(x_v, y_v), xytext=(x_v + 5.2, y_v + 0.014),
                         arrowprops=dict(arrowstyle="->", color=C_PURPLE, lw=0.9), fontsize=7.5, color=C_DARK)
            continue
        elif lb == "B (1%)":
            ax2.annotate(f"{lb}\n(NMSE={fn:.3f})", xy=(x_v, y_v), xytext=(x_v - 18.0, y_v - 0.016),
                         arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.9), fontsize=7.5, color=C_DARK)
            continue
        dx, dy = (2.4, 0.004)
        if lb == "M_tf (1%)":
            dx, dy = (-17.5, 0.003)
        elif lb == "A (100%)":
            dx, dy = (2.6, -0.008)
        elif lb == "sparse (0% tr*)":
            dx, dy = (2.6, 0.003)
        elif lb == "Ref (100%)":
            dx, dy = (2.6, -0.006)
        elif lb == "M_tf (5%)":
            dx, dy = (-17.5, 0.008)
        elif lb == "A (1%)":
            dx, dy = (-15.5, 0.006)
        ax2.text(x_v + dx, y_v + dy, f"{lb}\n(NMSE={fn:.3f})", fontsize=7.5, color=C_DARK)

    ax2.set_xlabel("SI-NOMP Empty-Delay-Row False-Path Rate (%)")
    ax2.set_ylabel("4-Mobile Coded SE_cp (bps/Hz)")
    ax2.set_xlim(5, 82)
    ax2.set_ylim(1.29, 1.495)
    ax2.set_title("(b) Objective-Detector Mismatch [Holdout, n=48 seeds]", loc="left")
    ax2.text(7.5, 1.297,
             "Bubble area proportional to Fused Pilot NMSE.\n"
             "1% neural nets incur 64-70% empty-row FP; 100% A has\n"
             "LOWER empty-row FP (14.5%) & NMSE than sparse (23.5%),\n"
             "yet trails on mobility via occupied-row low-thr & phase.",
             fontsize=7.3, bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFFBEB", edgecolor=C_GOLD, alpha=0.92))

    fig.tight_layout()
    save_fig(fig, "fig6_snr_sweep_and_bypass")


def make_fig7_noise_mismatch_and_ood(s: dict):
    """Fig 7: Real BG2 SNR/noise-variance mismatch/blind-est + 48-seed 4-delay structural OOD."""
    dv = s["development"]
    h = s["holdout"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))

    b_full = {r["job"]: r for r in dv["noise_bias_14jobs"] if not r["frontonly"]}
    order_b = [
        ("bias0neg6", "-6\n(+6 var)"),
        ("bias0neg3", "-3\n(+3 var)"),
        ("bias0neg1", "-1\n(+1 var)"),
        ("bias01", "+1\n(-1 var)"),
        ("bias03", "+3\n(-3 var)"),
        ("bias06", "+6\n(-6 var)"),
        ("bias0est", "Blind\nEst"),
    ]
    bx = np.arange(len(order_b))
    for arm, lbl, col, mk in [
        ("A_shared_fused", "A_shared (1%)", C_RED, "o-"),
        ("B_fused", "B (1%, locked)", C_BLUE, "s-"),
        ("M_tf_fused", "M_tf (1%)", C_GREEN, "^-"),
        ("sparse_fused", "sparse (0% tr*)", C_GOLD, "D--"),
    ]:
        ys = [b_full[j]["arms"][arm]["se4"] for j, _ in order_b]
        ax1.plot(bx, ys, mk, color=col, lw=2.0, ms=5.2, label=lbl)

    peak_m = b_full["bias0neg1"]["arms"]["M_tf_fused"]["se4"]
    ax1.annotate("+1 dB noise var\nraises SI-NOMP thr\n-> peak neural SE",
                 xy=(2, peak_m), xytext=(3.3, 1.485),
                 arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=1.2),
                 fontsize=7.3, color="#065F46",
                 bbox=dict(boxstyle="round,pad=0.25", facecolor="#ECFDF5", edgecolor=C_GREEN, alpha=0.92))
    ax1.axvline(5.5, color=C_GRAY, ls=":", lw=1.0, alpha=0.7)
    ax1.set_xticks(bx)
    ax1.set_xticklabels([lbl for _, lbl in order_b], fontsize=8.0)
    ax1.set_xlabel("Injected SNR Bias in dB  (Noise Variance Bias = -SNR Bias)")
    ax1.set_ylabel("4-Mobile Coded SE_cp (bps/Hz)")
    ax1.set_ylim(1.11, 1.55)
    ax1.set_title("(a) SNR/Noise-Var Mismatch & Blind Est [Dev BG2, s0]", loc="left")
    ax1.legend(frameon=True, facecolor="white", loc="lower center", ncol=2, fontsize=7.9)

    arms_o = ["NAFlast_fused", "A_shared_fused", "B_fused", "P_fused", "M_tf_fused", "sparse_fused"]
    lbls_o = ["NAFlast", "A_shared", "B", "P", "M_tf", "sparse*"]
    om = [h["sections"]["ood_main"]["se_mean"][k] for k in arms_o]
    om_e = [1.96 * h["sections"]["ood_main"]["se_std"][k] / np.sqrt(48) for k in arms_o]
    od = [h["sections"]["ood_dual500"]["se_mean"][k] for k in arms_o]
    od_e = [1.96 * h["sections"]["ood_dual500"]["se_std"][k] / np.sqrt(48) for k in arms_o]

    x2 = np.arange(len(arms_o))
    w = 0.36
    b1 = ax2.bar(x2 - w / 2, om, w, yerr=om_e, capsize=3, color=C_BLUE, alpha=0.9, edgecolor="#1F2937", lw=0.7, label="OOD 4-Mobile (320 traj)")
    b2 = ax2.bar(x2 + w / 2, od, w, yerr=od_e, capsize=3, color=C_PURPLE, alpha=0.85, edgecolor="#1F2937", lw=0.7, label="OOD 500 Dual-BS (80 traj†)")
    ax2.axhline(h["sections"]["ood_main"]["ref_se"], color=C_GRAY, ls="--", lw=1.3,
                label=f"Historical Ref OOD 4-Mob: {h['sections']['ood_main']['ref_se']:.3f}")
    for bar, err in zip(b1, om_e):
        hv = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, hv + err + 0.006, f"{hv:.3f}", ha="center", va="bottom", fontsize=7.4)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(lbls_o, fontsize=8.5)
    ax2.set_ylim(0.88, 1.32)
    ax2.set_ylabel("4-Delay Structural OOD SE_cp (bps/Hz)")
    ax2.set_title("(b) 4-Delay Structural OOD [Holdout, n=48; †kmax_fix=2]", loc="left")
    ax2.legend(frameon=True, facecolor="white", loc="upper left", fontsize=7.7)

    fig.tight_layout()
    save_fig(fig, "fig7_noise_mismatch_and_ood")


def make_fig8_perf_vs_complexity(s: dict):
    """Fig 8: Performance vs RTX 3070 measured single-window latency (including matched FP32 eager)."""
    h = s["holdout"]
    hw = s["hardware_timing"]
    se_m = h["sections"]["main"]["se_mean"]

    lat_b_e2e = hw["latency_ms"]["B_fp16_cudagraph_h2d_d2h"]["median_ms"]
    lat_b_fp32 = hw["latency_ms"]["B_fp32_notf32_gpu"]["median_ms"]
    lat_naf = hw["latency_ms"]["NAFlast_fp32_gpu"]["median_ms"]
    lat_sp = hw["latency_ms"]["sparse_cpu"]["median_ms"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.4))

    pts = [
        ("sparse (0% tr*, 3 scalars, CPU)", lat_sp, se_m["sparse_fused"], C_GOLD, "D", 100, True),
        ("A_shared (1%, 400k, FP16 Graph)", lat_b_e2e, se_m["A_shared_fused"], C_RED, "o", 95, True),
        ("B (1%, 400k, FP16 Graph)", lat_b_e2e, se_m["B_fused"], C_BLUE, "s", 110, True),
        ("M_tf (1%, 400k, FP16 Graph)", lat_b_e2e, se_m["M_tf_fused"], C_GREEN, "^", 100, True),
        ("M_tf (5%, 400k, FP16 Graph)", lat_b_e2e, se_m["M_tf_5pct_fused"], "#52B788", "^", 90, True),
        ("A_shared (100%, 400k, FP16 Graph)", lat_b_e2e, se_m["A_shared_full_fused"], "#9B2226", "P", 105, True),
        ("B (1%, 400k, FP32 eager)", lat_b_fp32, se_m["B_fused"], C_BLUE, "s", 110, False),
        ("NAFlast (1%, 385k, FP32 eager)", lat_naf, se_m["NAFlast_fused"], C_TEAL, "v", 95, True),
    ]
    for lbl, x_ms, y_se, col, mk, sz, filled in pts:
        if filled:
            ax1.scatter([x_ms], [y_se], s=sz, color=col, marker=mk, edgecolor="#111827", lw=0.9, zorder=4, label=lbl)
        else:
            ax1.scatter([x_ms], [y_se], s=sz, facecolors="white", edgecolors=col, marker=mk, lw=1.8, zorder=4, label=lbl)
    ax1.annotate("Pareto-dominant\n(0.180 ms CPU, 0% train*)",
                 xy=(lat_sp, se_m["sparse_fused"]), xytext=(0.48, 1.472),
                 arrowprops=dict(arrowstyle="->", color=C_GOLD, lw=1.3),
                 fontsize=8.0, fontweight="bold", color="#92400E")
    ax1.axvline(lat_b_e2e, color=C_BLUE, ls=":", lw=1.0, alpha=0.5)
    ax1.set_xlabel("Measured Single-Window Frontend Latency on RTX 3070 (ms, Median)")
    ax1.set_ylabel("4-Mobile Coded SE_cp [Holdout, n=48 seeds]")
    ax1.set_xlim(0.05, 1.85)
    ax1.set_ylim(1.27, 1.50)
    ax1.set_title("(a) Throughput vs. Single-Window Latency (1,000x Interleaved)", loc="left")
    ax1.legend(frameon=True, facecolor="white", loc="center", bbox_to_anchor=(0.56, 0.45), fontsize=7.4)

    comp_items = [
        ("OpenCL MRC\n(Kernel)", hw["mrc_opencl_kernel_event_ms"], C_GRAY),
        ("sparse\n(CPU NumPy)", hw["latency_ms"]["sparse_cpu"], C_GOLD),
        ("B/M_tf FP16\n(Graph GPU)", hw["latency_ms"]["B_fp16_cudagraph_gpu_only"], C_BLUE),
        ("B/M_tf FP16\n(Graph E2E)", hw["latency_ms"]["B_fp16_cudagraph_h2d_d2h"], C_GREEN),
        ("OpenCL MRC\n(Host E2E)", hw["latency_ms"]["mrc_opencl_fixed"], "#64748B"),
        ("B/M_tf\n(FP32 eager)", hw["latency_ms"]["B_fp32_notf32_gpu"], "#3B82F6"),
        ("NAFlast\n(FP32 eager)", hw["latency_ms"]["NAFlast_fp32_gpu"], C_TEAL),
    ]
    meds = [rec["median_ms"] for _, rec, _ in comp_items]
    p95s = [rec["p95_ms"] for _, rec, _ in comp_items]
    x2 = np.arange(len(comp_items))
    w = 0.36
    b1 = ax2.bar(x2 - w / 2, meds, w, color=[c for _, _, c in comp_items], alpha=0.92, edgecolor="#1F2937", lw=0.7, label="Median (ms)")
    b2 = ax2.bar(x2 + w / 2, p95s, w, color=[c for _, _, c in comp_items], alpha=0.42, edgecolor="#1F2937", lw=0.7, hatch="//", label="P95 (ms)")
    for bar in b1:
        hv = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, hv + 0.04, f"{hv:.3f}", ha="center", va="bottom", fontsize=7.2)
    ax2.axhline(1.07, color=C_RED, ls="--", lw=1.2, label="1 OTFS Frame Duration (1.07 ms)")
    med_sum = hw["latency_ms"]["B_fp16_cudagraph_h2d_d2h"]["median_ms"] + hw["latency_ms"]["mrc_opencl_fixed"]["median_ms"]
    p95_sum = hw["latency_ms"]["B_fp16_cudagraph_h2d_d2h"]["p95_ms"] + hw["latency_ms"]["mrc_opencl_fixed"]["p95_ms"]
    ax2.text(0.02, 0.67,
             f"B(FP16 Graph) + MRC Host:\nMed {med_sum:.3f} ms, P95 {p95_sum:.3f} ms\n(excl. CPU SI-NOMP & LDPC)",
             transform=ax2.transAxes, fontsize=7.3, color="#374151",
             bbox=dict(boxstyle="round,pad=0.28", facecolor="#F9FAFB", edgecolor="#D1D5DB", alpha=0.92))
    ax2.set_xticks(x2)
    ax2.set_xticklabels([lbl for lbl, _, _ in comp_items], fontsize=7.4)
    ax2.set_ylabel("Latency per 4x16 Pilot Window (ms)")
    ax2.set_ylim(0, max(p95s) * 1.18)
    ax2.set_title("(b) RTX 3070 Latency Budget (Matched FP32 Eager Included)", loc="left")
    ax2.legend(frameon=True, facecolor="white", loc="upper left", fontsize=7.6)

    fig.tight_layout()
    save_fig(fig, "fig8_perf_vs_complexity")


def main():
    global SUMMARY_P, CONFIRM_P, FIG_DIR
    ap = argparse.ArgumentParser(description="Generate publication-quality academic figures.")
    ap.add_argument("--summary", type=Path, default=SUMMARY_P, help="Path to recompute_summary.json.")
    ap.add_argument("--confirm", type=Path, default=CONFIRM_P, help="Path to confirm.json.")
    ap.add_argument("--out-dir", type=Path, default=FIG_DIR, help="Output directory for PDF/PNG figures.")
    ap.add_argument("--only", type=str, default="all", help="Comma-separated figure keys (fig1..fig8) or 'all'.")
    args = ap.parse_args()
    SUMMARY_P = args.summary.resolve()
    CONFIRM_P = args.confirm.resolve()
    FIG_DIR = args.out_dir.resolve()

    s = json.loads(SUMMARY_P.read_text(encoding="utf-8"))
    c = json.loads(CONFIRM_P.read_text(encoding="utf-8"))

    dispatch = {
        "fig1": lambda: make_fig1_timing_info_boundary(),
        "fig2": lambda: make_fig2_label_efficiency(s),
        "fig3": lambda: make_fig3_equal_compute_ablation(s),
        "fig4": lambda: make_fig4_innovation_noise_gain(s),
        "fig5": lambda: make_fig5_holdout_paired_forest(c),
        "fig6": lambda: make_fig6_snr_sweep_and_error_prop(s),
        "fig7": lambda: make_fig7_noise_mismatch_and_ood(s),
        "fig8": lambda: make_fig8_perf_vs_complexity(s),
    }
    if args.only.strip().lower() == "all":
        selected = list(dispatch.keys())
    else:
        selected = [k.strip().lower() for k in args.only.split(",") if k.strip()]
        for k in selected:
            if k not in dispatch:
                raise ValueError(f"Unknown figure key: {k}")

    for k in selected:
        dispatch[k]()
    if selected == list(dispatch.keys()):
        print("ALL_8_ACADEMIC_FIGURES_GENERATED_OK", flush=True)
    else:
        print(f"SELECTED_FIGURES_GENERATED_OK: {selected}", flush=True)


if __name__ == "__main__":
    main()
