"""
train_stage15_unified_ablation.py —— Stage 15 (R2 审稿 P1-2 配对归因训练器)
彻底消除“纯监督 AMP vs 联合正则 FP32”与“随机投影干扰相位增强随机流”的混杂因素，并补齐等容量 1 帧单帧网络：
  - 完全相同的 stage3_fullspeed_data.mat（记录完整 SHA-256 哈希）
  - 相同的 FP32 张量（关闭 AMP，记录 cuDNN/矩阵乘的 TF32 设置）、相同的骨干结构（441,908 训练参 / 400,180 部署参）
  - 完全相同的预生成数据打乱顺序与相位旋转角随机流（独立于 SIGReg 投影生成器！）
  - 完全相同的优化器、55 epochs、仅验证集选模（零测试集泄漏）
训练产出三套配对配平模型：
  1) stage15_1f_sup_best.pt  : 等容量 1 帧纯监督 2D（前 4 帧恒置零 + vmask[0:4]=0，剥离单帧非线性网络增益）
  2) stage15_5f_sup_best.pt  : 5 帧纯监督 2D（同精度同随机流，剥离过去 4 帧历史增益）
  3) stage15_5f_reg_best.pt  : 5 帧联合正则 2D（同精度同随机流，剥离潜空间正则边际影响）
同时输出：同权重 4 帧历史遮挡 Bootstrap 95% CI、高导频 SNR 交叉矩 c 诊断、与无损 MATLAB .mat 权重导出。
"""
import argparse
import os
import copy
import json
import math
import time
import hashlib
import numpy as np
import scipy.io as sio
import torch
import torch.nn.functional as F

from models import SIGRegLoss, SADLLoss
from models import EVADenoiseJEPAModel, evaluate_denoise, export_eva_model_dict, set_seed
from models import load_stage3_data


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def mask_to_single_frame(x: torch.Tensor) -> torch.Tensor:
    """将 5 帧窗口的前 4 帧严格置零并设 vmask[0:4]=0，构造等容量 1 帧输入"""
    out = x.clone()
    out[:, 0:2, :4, :] = 0.0
    out[:, 3, :4, :] = 0.0
    return out


def apply_phase_angles(x_n: torch.Tensor, x_c: torch.Tensor, alpha: torch.Tensor):
    ca = torch.cos(alpha).view(-1, 1, 1)
    sa = torch.sin(alpha).view(-1, 1, 1)
    xn = x_n.clone()
    xc = x_c.clone()
    rn, in_ = x_n[:, 0], x_n[:, 1]
    xn[:, 0] = rn * ca - in_ * sa
    xn[:, 1] = rn * sa + in_ * ca
    rc, ic = x_c[:, 0], x_c[:, 1]
    xc[:, 0] = rc * ca - ic * sa
    xc[:, 1] = rc * sa + ic * ca
    return xn, xc


@torch.no_grad()
def eval_split_mode(model, split: dict, device: torch.device, force_1f: bool = False):
    if not force_1f:
        return evaluate_denoise(model, split, device)
    sp1 = {
        "X_noisy": mask_to_single_frame(torch.from_numpy(split["X_noisy"])).numpy(),
        "X_clean": split["X_clean"],
        "meta": split["meta"],
    }
    return evaluate_denoise(model, sp1, device)


@torch.no_grad()
def calibrate_var_and_cross(model, val_split: dict, device: torch.device, force_1f: bool = False):
    model.eval()
    meta = val_split["meta"]
    hi = meta[:, 1] >= 22.0
    xn_t = torch.from_numpy(val_split["X_noisy"][hi])
    if force_1f:
        xn_t = mask_to_single_frame(xn_t)
    xn_t = xn_t.to(device)
    xc = val_split["X_clean"][hi, :, -1, :]
    xcur = val_split["X_noisy"][hi, 0:2, -1, :]
    preds = []
    for i in range(0, len(xn_t), 512):
        uh, _, _ = model(xn_t[i : i + 512])
        preds.append(uh.cpu().numpy())
    p = np.concatenate(preds, axis=0)
    e0_r, e0_i = xcur[:, 0, :] - xc[:, 0, :], xcur[:, 1, :] - xc[:, 1, :]
    e1_r, e1_i = p[:, 0, :] - xc[:, 0, :], p[:, 1, :] - xc[:, 1, :]
    v0 = float(np.mean(e0_r ** 2 + e0_i ** 2))
    v1 = float(np.mean(e1_r ** 2 + e1_i ** 2))
    c_re = float(np.mean(e0_r * e1_r + e0_i * e1_i))
    return v1, c_re, v0


@torch.no_grad()
def paired_history_occlusion_ci(model, split: dict, device: torch.device, n_boot: int = 10000):
    """在满 5 帧测试序列上执行同权重历史遮挡配对 Bootstrap 95% CI"""
    model.eval()
    meta = split["meta"]
    n_seq = len(meta) // 4
    full_seq = np.all(meta[:, 3].reshape(n_seq, 4) >= 4.5, axis=1)
    idx_seq = np.flatnonzero(full_seq)
    row_idx = np.concatenate([np.arange(s * 4, s * 4 + 4) for s in idx_seq])

    xn = torch.from_numpy(split["X_noisy"][row_idx])
    xn_1f = mask_to_single_frame(xn)
    xc = split["X_clean"][row_idx, :, -1, :]

    def run_pred(x_t):
        out = []
        for i in range(0, len(x_t), 512):
            uh, _, _ = model(x_t[i : i + 512].to(device))
            out.append(uh.cpu().numpy())
        return np.concatenate(out, axis=0)

    p5 = run_pred(xn)
    p1 = run_pred(xn_1f)
    e5_seq = np.sum((p5 - xc) ** 2, axis=(1, 2)).reshape(-1, 4).sum(axis=1)
    e1_seq = np.sum((p1 - xc) ** 2, axis=(1, 2)).reshape(-1, 4).sum(axis=1)
    pw_seq = np.sum(xc ** 2, axis=(1, 2)).reshape(-1, 4).sum(axis=1)

    nm5 = float(e5_seq.sum() / pw_seq.sum())
    nm1 = float(e1_seq.sum() / pw_seq.sum())
    red_pct = 100.0 * (1.0 - nm5 / nm1)

    rng = np.random.default_rng(202615)
    K = len(idx_seq)
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        s_i = rng.integers(0, K, size=K)
        boots[b] = 100.0 * (1.0 - e5_seq[s_i].sum() / e1_seq[s_i].sum())
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "n_full_seq": int(K), "nmse_1f_occluded": nm1, "nmse_5f_full": nm5,
        "rel_reduction_pct": red_pct, "ci95_lo_pct": float(lo), "ci95_hi_pct": float(hi),
    }


def train_variant(
    variant_key: str,
    init_state: dict,
    splits: dict,
    batch_perms: list,
    batch_angles: list,
    device: torch.device,
    epochs: int = 55,
    bs: int = 256,
):
    """严格 FP32、同初始权重、同批量顺序与同相位旋转角流的统一训练入口"""
    force_1f = (variant_key == "1f_sup")
    use_reg = (variant_key == "5f_reg")
    print(f"\n===== Stage 15 统一 FP32 训练: {variant_key} (force_1f={force_1f}, use_reg={use_reg}) =====", flush=True)

    model = EVADenoiseJEPAModel(mode="lejepa_sadl_2d").to(device)
    model.load_state_dict(copy.deepcopy(init_state))

    sigreg = SIGRegLoss(n_slices=512, n_knots=17, t_max=4.0).to(device) if use_reg else None
    sadl = SADLLoss(cca_reg=1e-2, margin=0.90).to(device) if use_reg else None

    opt = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=3e-5)

    X_tr_n = torch.from_numpy(splits["train"]["X_noisy"]).to(device)
    X_tr_c = torch.from_numpy(splits["train"]["X_clean"]).to(device)
    if force_1f:
        X_tr_n = mask_to_single_frame(X_tr_n)

    n_tr = X_tr_n.shape[0]
    n_batches = n_tr // bs
    best_val = float("inf")
    best_ep = 0
    best_state = None
    t0 = time.time()

    # 相位和打乱序列预先生成，SIGReg 使用的全局 RNG 不再影响数据增强。
    for ep in range(1, epochs + 1):
        model.train()
        perm = batch_perms[ep - 1].to(device)
        angs = batch_angles[ep - 1].to(device)
        reg_scale = 1.0 if ep <= int(0.7 * epochs) else max(0.25, 1.0 - 0.75 * (ep - 0.7 * epochs) / (0.3 * epochs))

        for bi in range(n_batches):
            idx = perm[bi * bs : (bi + 1) * bs]
            ang = angs[bi * bs : (bi + 1) * bs]
            xn, xc = apply_phase_angles(X_tr_n[idx], X_tr_c[idx], ang)
            u_clean_cur = xc[:, :, -1, :]

            u_hat, h_cur, z_cur = model(xn)
            row_pow = u_clean_cur.pow(2).mean(dim=(1, 2), keepdim=True)
            w_row = 1.0 / (row_pow + 0.015)
            w_row = w_row / w_row.mean()
            loss_den = (w_row * (u_hat - u_clean_cur).pow(2)).mean() + 0.5 * F.mse_loss(u_hat, u_clean_cur)

            if use_reg:
                x_clean_in = xn.clone()
                x_clean_in[:, 0:2, :, :] = xc
                x_clean_in[:, 2, :, :] = -2.0
                x_clean_in[:, 3, :, :] = 1.0
                x_past = xn.clone()
                x_past[:, 0:2, -1, :] = 0.0
                x_past[:, 3, -1, :] = 0.0

                _, h_past, z_past = model.encode_backbone(x_past)
                z_pred = model.jepa_pred(z_past)
                with torch.no_grad():
                    _, _, z_tgt = model.encode_backbone(x_clean_in)
                loss_jepa = F.mse_loss(z_pred, z_tgt) + 0.5 * F.mse_loss(z_cur, z_tgt)
                z_both = torch.cat([z_cur, z_past], dim=0)
                h_both = torch.cat([h_cur, h_past], dim=0)
                loss_reg = 0.03 * sigreg(z_both)
                loss_sadl, _ = sadl(h_both, z_both)
                loss = loss_den + reg_scale * (0.06 * loss_jepa + loss_reg + 0.06 * loss_sadl)
            else:
                loss = loss_den

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

        sched.step()
        if ep % 5 == 0 or ep == epochs:
            mv = eval_split_mode(model, splits["val"], device, force_1f=force_1f)
            sc = mv["nmse_all"] + 0.4 * mv["nmse_weak_taps"]
            if sc < best_val:
                best_val = sc
                best_ep = ep
                best_state = copy.deepcopy(model.state_dict())
            if ep % 15 == 0 or ep == epochs:
                print(f"  Ep {ep:2d}/{epochs} | val NMSE={mv['nmse_all']:.4f} | weak={mv['nmse_weak_taps']:.4f}", flush=True)

    model.load_state_dict(best_state)
    elapsed = time.time() - t0
    return evaluate_variant(model, variant_key, splits, device, best_ep, round(elapsed, 1))


def evaluate_variant(model, variant_key, splits, device, best_ep=None, elapsed=None):
    force_1f = variant_key == "1f_sup"
    use_reg = variant_key == "5f_reg"
    m_val = eval_split_mode(model, splits["val"], device, force_1f=force_1f)
    m_600 = eval_split_mode(model, splits["test_600"], device, force_1f=force_1f)
    m_800 = eval_split_mode(model, splits["test_800"], device, force_1f=force_1f)
    s2_m, cross_c, v0_m = calibrate_var_and_cross(model, splits["val"], device, force_1f=force_1f)
    occ_600 = None if force_1f else paired_history_occlusion_ci(model, splits["test_600"], device)
    occ_800 = None if force_1f else paired_history_occlusion_ci(model, splits["test_800"], device)

    print(
        f"  [{variant_key}] 完成 (train_s={elapsed}, best_ep={best_ep}) | σ²={s2_m:.6f}, c={cross_c:.6f} | "
        f"val={m_val['nmse_all']:.4f}, 600={m_600['nmse_all']:.4f}, 800={m_800['nmse_all']:.4f}",
        flush=True,
    )
    return model, {
        "variant": variant_key, "force_1f": force_1f, "use_reg": use_reg, "precision": "FP32",
        "best_epoch": best_ep, "elapsed_s": elapsed,
        "sigma2_model": s2_m, "cross_moment_c": cross_c, "raw_obs_var_hi": v0_m,
        "val": m_val, "test_600": m_600, "test_800": m_800,
        "history_occlusion_600": occ_600, "history_occlusion_800": occ_800,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reuse-supervised", action="store_true",
                        help="Validate the original paired supervised checkpoints and train only 5f_reg")
    args = parser.parse_args()
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "work", "research"))
    mat_path = os.path.join(root, "data", "stage3_fullspeed_data.mat")
    ckpt_dir = os.path.join(root, "checkpoints")
    out_dir = os.path.join(root, "results", "stage15_r2")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_sha = sha256_file(mat_path)
    if args.reuse_supervised and data_sha != "e635b538dc8dac5c1cae78ebb5dbf7c2c004cbfd478902ed9cf1413f304b7bef":
        raise ValueError("Supervised checkpoints require the original training dataset")
    splits = load_stage3_data(mat_path)
    n_tr = splits["train"]["X_noisy"].shape[0]
    epochs = 55

    print(f"===== Stage 15 统一 FP32 配对三模型归因训练 ({device}) =====", flush=True)
    print(f"  数据集 SHA-256: {data_sha}", flush=True)

    # 锁定同一初始权重、同一每轮数据打乱顺序与相位增强角（与后续投影 RNG 100% 解耦）
    set_seed(2026)
    base_model = EVADenoiseJEPAModel(mode="lejepa_sadl_2d")
    init_state = copy.deepcopy(base_model.state_dict())
    g_data = torch.Generator(device="cpu").manual_seed(20261500)
    batch_perms = [torch.randperm(n_tr, generator=g_data) for _ in range(epochs)]
    batch_angles = [(torch.rand(n_tr, generator=g_data) * 2.0 - 1.0) * math.pi for _ in range(epochs)]

    all_res = {"dataset_sha256": data_sha, "seed": 2026, "precision": "FP32", "epochs": epochs, "models": {}}
    x_chk_5f = splits["test_800"]["X_noisy"][:32]
    x_chk_1f = mask_to_single_frame(torch.from_numpy(x_chk_5f)).numpy()

    all_res.update(data_seed=20261500, bootstrap_seed=202615, n_boot=10000,
                   torch_version=str(torch.__version__), cudnn_tf32=torch.backends.cudnn.allow_tf32,
                   matmul_tf32=torch.backends.cuda.matmul.allow_tf32, amp=False)
    for vk in ("1f_sup", "5f_sup", "5f_reg"):
        pt_p = os.path.join(ckpt_dir, f"stage15_{vk}_best.pt")
        mat_p = os.path.join(ckpt_dir, f"stage15_{vk}_weights.mat")
        reused = args.reuse_supervised and vk != "5f_reg"
        if reused:
            chk = torch.load(pt_p, map_location="cpu", weights_only=True)
            if chk["variant"] != vk:
                raise ValueError(f"Checkpoint variant mismatch: {vk}")
            m = EVADenoiseJEPAModel(mode="lejepa_sadl_2d").to(device)
            m.load_state_dict(chk["state_dict"], strict=True)
            m, info = evaluate_variant(m, vk, splits, device, chk.get("best_epoch"), chk.get("elapsed_s"))
            np.testing.assert_allclose(info["sigma2_model"], chk["sigma2_model"], rtol=1e-4)
        else:
            m, info = train_variant(vk, init_state, splits, batch_perms, batch_angles, device, epochs=epochs)
            torch.save({"state_dict": m.state_dict(), "sigma2_model": info["sigma2_model"], "variant": vk,
                        "best_epoch": info["best_epoch"], "elapsed_s": info["elapsed_s"]}, pt_p)
        x_use = x_chk_1f if vk == "1f_sup" else x_chk_5f
        exp_d = export_eva_model_dict(m, x_use)
        exp_d["sigma2_model"] = np.float32(info["sigma2_model"])
        if not reused:
            sio.savemat(mat_p, {"x_chk": x_use, f"m_{vk}": exp_d})
        saved = sio.loadmat(mat_p, simplify_cells=True)
        np.testing.assert_array_equal(saved["x_chk"], x_use)
        for k, value in exp_d.items():
            stored = saved[f"m_{vk}"][k]
            if k in ("ref_out", "sigma2_model"):
                np.testing.assert_allclose(stored, np.squeeze(value), atol=1e-6, rtol=1e-4)
            else:
                np.testing.assert_array_equal(stored, np.squeeze(value))
        info.update(reused=reused, checkpoint_sha256=sha256_file(pt_p), mat_sha256=sha256_file(mat_p))
        all_res["models"][vk] = info

    with open(os.path.join(out_dir, "stage15_unified_ablation_summary.json"), "w", encoding="utf-8") as f:
        json.dump(all_res, f, indent=2, allow_nan=False)

    m1, m5, mr = all_res["models"]["1f_sup"], all_res["models"]["5f_sup"], all_res["models"]["5f_reg"]
    print("\n===== Stage 15 同精度 FP32 + 同随机流严格三联归因结果 =====", flush=True)
    for k_sp in ("val", "test_600", "test_800"):
        v1 = m1[k_sp]["nmse_all"]
        v5 = m5[k_sp]["nmse_all"]
        vr = mr[k_sp]["nmse_all"]
        print(f"  [{k_sp:8s}] 1F-Sup={v1:.4f} -> 5F-Sup={v5:.4f} (历史输入对照降 {100*(1-v5/v1):.2f}%) | 5F-Reg={vr:.4f}", flush=True)
    print("STAGE15_UNIFIED_ABLATION_OK", flush=True)



if __name__ == "__main__":
    raise SystemExit("仅用于审阅训练方法。交付包不开展训练，也不附训练数据。")
