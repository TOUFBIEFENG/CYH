"""少标注预训练与微调实验的方法参考。输入来自仿真，交付包不含训练数据。"""

import os
import copy
import json
import math
import time
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

from models import SIGRegLoss, SADLLoss, VICRegLoss
from models import (
    EVADenoiseJEPAModel,
    load_stage2_data,
    evaluate_denoise,
    random_phase_augment,
    set_seed,
)


def random_phase_augment_noisy_only(x_n: torch.Tensor) -> torch.Tensor:
    B = x_n.shape[0]
    alpha = (torch.rand(B, device=x_n.device) * 2.0 - 1.0) * math.pi
    ca = torch.cos(alpha).view(B, 1, 1)
    sa = torch.sin(alpha).view(B, 1, 1)
    xn = x_n.clone()
    rn, in_ = x_n[:, 0], x_n[:, 1]
    xn[:, 0] = rn * ca - in_ * sa
    xn[:, 1] = rn * sa + in_ * ca
    return xn


def self_supervised_pretrain(mode: str, seed: int, x_unlabeled: np.ndarray, device: torch.device, epochs: int = 30):
    """
    100% 纯无标注自监督预训练（严禁接触任何 X_clean 真值！）：
      利用相邻帧 AWGN 噪声统计独立、而物理多径复平面波跨帧相干的物理定律，
      掩码屏蔽第 5 帧（或随机 1 帧），由其余带噪历史帧在潜空间预测目标帧带噪观测的抽象嵌入，
      叠加 SIGReg + 孙同学 SADL（或旧版 EMA+VICReg）防编码器隐性坍缩。
    """
    set_seed(seed)
    model = EVADenoiseJEPAModel(mode=mode).to(device)
    ds = TensorDataset(torch.from_numpy(x_unlabeled))
    loader = DataLoader(ds, batch_size=256, shuffle=True, drop_last=True)

    sigreg = SIGRegLoss(n_slices=512, n_knots=17, t_max=4.0).to(device)
    sadl = SADLLoss(cca_reg=1e-2, margin=0.90).to(device)
    vicreg = VICRegLoss().to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)

    for ep in range(1, epochs + 1):
        model.train()
        for (xn,) in loader:
            xn = random_phase_augment_noisy_only(xn.to(device))

            # 视图 A（Context）：屏蔽第 5 帧（预测未来帧），且以 50% 概率再随机屏蔽 1 个早期帧
            x_ctx = xn.clone()
            x_ctx[:, 0:2, -1, :] = 0.0
            x_ctx[:, 3, -1, :] = 0.0
            if random.random() < 0.5:
                m_idx = random.randint(0, 3)
                x_ctx[:, 0:2, m_idx, :] = 0.0
                x_ctx[:, 3, m_idx, :] = 0.0

            # 视图 B（Target）：完整带噪 5 帧（不含任何 X_clean！）
            _, h_ctx, z_ctx = model.encode_backbone(x_ctx)
            z_pred = model.jepa_pred(z_ctx)

            if mode == "ema_jepa_2d":
                z_tgt = model.encode_ema(xn)
                loss = F.mse_loss(z_pred, z_tgt) + 0.15 * vicreg(z_ctx)
            else:
                _, h_tgt, z_tgt = model.encode_backbone(xn)
                loss_pred = F.mse_loss(z_pred, z_tgt.detach())
                z_all = torch.cat([z_ctx, z_tgt], dim=0)
                h_all = torch.cat([h_ctx, h_tgt], dim=0)
                loss_reg = 0.15 * sigreg(z_all)
                if mode == "lejepa_sadl_2d":
                    loss_sadl, _ = sadl(h_all, z_all)
                else:
                    loss_sadl = z_ctx.sum() * 0.0
                loss = loss_pred + loss_reg + 0.25 * loss_sadl

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            if mode == "ema_jepa_2d":
                model.update_ema(0.99)
        sched.step()
    return model


def finetune_fewshot(model: EVADenoiseJEPAModel, seed: int, x_lab: np.ndarray, y_lab: np.ndarray,
                     val_split: dict, device: torch.device, epochs: int = 50, is_pretrained: bool = True):
    set_seed(seed + 1000)
    ds = TensorDataset(torch.from_numpy(x_lab), torch.from_numpy(y_lab))
    bs = min(128, max(32, len(x_lab) // 8))
    loader = DataLoader(ds, batch_size=bs, shuffle=True, drop_last=False)

    # 预训练模型采用分层学习率（保护学到的通用动力学特征，快速适配解码头）
    if is_pretrained:
        head_params = list(model.h_to_local.parameters()) + list(model.dec1.parameters()) + \
                      list(model.dec2.parameters()) + list(model.gate_lin.parameters())
        head_ids = {id(p) for p in head_params}
        bb_params = [p for p in model.parameters() if p.requires_grad and id(p) not in head_ids]
        opt = torch.optim.AdamW([
            {"params": bb_params, "lr": 6e-4},
            {"params": head_params, "lr": 2.5e-3},
        ], weight_decay=2e-4)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=2e-4)

    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=3e-5)
    best_val = float("inf")
    best_state = None

    for ep in range(1, epochs + 1):
        model.train()
        for xn, xc in loader:
            xn, xc = random_phase_augment(xn.to(device), xc.to(device))
            u_clean = xc[:, :, -1, :]
            u_hat, _, _ = model(xn)
            row_pow = u_clean.pow(2).mean(dim=(1, 2), keepdim=True)
            w_row = 1.0 / (row_pow + 0.015)
            w_row = w_row / w_row.mean()
            loss = (w_row * (u_hat - u_clean).pow(2)).mean() + 0.5 * F.mse_loss(u_hat, u_clean)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
        if ep % 5 == 0 or ep == epochs:
            mv = evaluate_denoise(model, val_split, device)
            sc = mv["nmse_all"] + 0.5 * mv["nmse_weak_taps"]
            if sc < best_val:
                best_val = sc
                best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    return model


def main():
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "work", "research"))
    mat_path = os.path.join(root, "data", "stage2_eva_denoise_data.mat")
    out_dir = os.path.join(root, "results", "stage2_eva")
    os.makedirs(out_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits = load_stage2_data(mat_path)

    x_all = splits["train"]["X_noisy"]
    y_all = splits["train"]["X_clean"]
    n_tot = len(x_all)

    log_lines = []
    def logp(msg):
        print(msg, flush=True)
        log_lines.append(msg)

    logp(f"===== 外场少标注 (2% / 5% 真值) 纯无标注自监督预训练对比实验 ({device}) =====")
    t0 = time.time()

    # 1) 在 100% 无标注带噪观测上预训练 3 种 JEPA 骨干（0 接触 X_clean！）
    pretrained_states = {}
    for mode in ["ema_jepa_2d", "lejepa_sigreg_2d", "lejepa_sadl_2d"]:
        tp = time.time()
        pm = self_supervised_pretrain(mode, 2026, x_all, device, epochs=25)
        pretrained_states[mode] = copy.deepcopy(pm.state_dict())
        m0 = evaluate_denoise(pm, splits["test_500"], device)
        logp(f"  [纯无标注预训练完成: {mode:16s}] 耗时 {time.time()-tp:.1f}s | 编码器 rankH={m0['rank_h']:.1f}, varRatio={m0['var_ratio_h']:.3f}")

    # 2) 在 1% (320行)、2% (640行)、5% (1600行) 极少标注下做 3 随机子集微调对比
    ratios = [0.01, 0.02, 0.05]
    seeds = [2026, 2027, 2028]
    summary = {}

    for frac in ratios:
        n_lab = int(n_tot * frac)
        logp(f"\n--- 标定真值占比 = {100*frac:.0f}%（仅 {n_lab} 行有标注 / 32,000 行） ---")
        summary[f"{int(100*frac)}pct"] = {}

        for mode in ["supervised_2d", "ema_jepa_2d", "lejepa_sigreg_2d", "lejepa_sadl_2d"]:
            r500, r800, rwk = [], [], []
            for sd in seeds:
                rng = np.random.RandomState(sd + int(frac * 1000))
                idx = rng.choice(n_tot, size=n_lab, replace=False)
                xl, yl = x_all[idx], y_all[idx]

                m = EVADenoiseJEPAModel(mode=mode).to(device)
                is_pt = mode != "supervised_2d"
                if is_pt:
                    m.load_state_dict(pretrained_states[mode])
                m = finetune_fewshot(m, sd, xl, yl, splits["val"], device, epochs=50, is_pretrained=is_pt)
                e5 = evaluate_denoise(m, splits["test_500"], device)
                e8 = evaluate_denoise(m, splits["ood_800"], device)
                r500.append(e5["nmse_all"])
                r800.append(e8["nmse_all"])
                rwk.append(e5["nmse_weak_taps"])

            m5, m8, mw = float(np.mean(r500)), float(np.mean(r800)), float(np.mean(rwk))
            g5 = 10.0 * math.log10(2.9135 / m5)
            g8 = 10.0 * math.log10(2.7481 / m8)
            summary[f"{int(100*frac)}pct"][mode] = {"nmse_500": m5, "gain_500_dB": g5, "nmse_800": m8, "gain_800_dB": g8, "weak_taps": mw}
            logp(f"  [{mode:16s}] 500 EVA NMSE={m5:.4f} (+{g5:.2f} dB) | 弱行l1/2={mw:.4f} | 800 OOD NMSE={m8:.4f} (+{g8:.2f} dB)")

    logp(f"\n少标注纯自监督预训练实验总耗时 {time.time()-t0:.1f} s")
    with open(os.path.join(out_dir, "stage2_fewshot_results.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    with open(os.path.join(out_dir, "stage2_fewshot_log.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines) + "\n")



if __name__ == "__main__":
    raise SystemExit("仅用于审阅训练方法。交付包不开展训练，也不附训练数据。")
