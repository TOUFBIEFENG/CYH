r"""
rev3_finetune.py —— V2 Rev3 下游严格配对微调与冻结骨干探针引擎
严格执行 Rev3 第 10、12.3、13 节全部规范：
  1) 严格嵌套整序列预算划分（1% = 88 训 + 22 验兼标定；5% = 440 训 + 110 验兼标定；1% ⊂ 5%），绝不接触外部 1,600 验或测试集！
  2) 两套微调学习率协议：
       - 协议 U（主归因）：全 6 组统一构造单一参数组，骨干 + 解码头均为 lr = 2.0e-3（首步前强制断言并打印全部参数组 lr 与参数量 = 400,180！）
       - 协议 R（负迁移敏感性）：A_std/A_shared 全网 2.0e-3；B/C/D/E/F 骨干 4.5e-4、解码头 2.5e-3
  3) 冻结骨干探针（frozen_probe_1pct_360ep）：严格冻结共享骨干（eval + requires_grad=False），全组从同一 init_seed{53000+i}.pt 初始解码头出发，仅训练解码头 10,468 参数！
  4) 完整记录 planned_batches / executed_batches / skipped_small_batches / optimizer_updates / amp_overflow_skips / effective_samples_seen / skipped_rows_sha256。
  5) 同一检查点轨迹同步保存 4 份权重：
       - best_composite (score = NMSE_all + 0.4*NMSE_weak on budget_val)
       - best_nmse_only (仅按 NMSE_all on budget_val 的离线选模敏感性)
       - last_raw & last_ema
  6) 预算内自有标定 sigma2_budget（记录完整 calib_seq_ids_used），并记录收敛速度里程碑与末 20% 验证曲线斜率！
"""
from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from rev3_common import (  # noqa: E402
    DECODER_ATTRS,
    PRED_ATTRS,
    PROJ_ATTRS,
    REV3_ROOT,
    TRUNK_ATTRS,
    V2_EXP_ROOT,
    EVADenoiseJEPAModel,
    ensure_shared_init_snapshot,
    freeze_attrs,
    get_module_params,
    phys_augment_gen,
    set_arm_train_modes,
    set_seed,
    sha256_file,
    sha256_state_subset,
)
from models import evaluate_denoise, load_stage3_data  # noqa: E402

DATA_MAT = V2_EXP_ROOT / "data" / "stage3_fullspeed_data.mat"
DATA_MAT_EXPECTED_SHA256 = "e635b538dc8dac5c1cae78ebb5dbf7c2c004cbfd478902ed9cf1413f304b7bef"

REGIME_SPECS = {
    "1pct_360ep": {"budget": "1pct_88_22", "epochs": 360, "frozen_probe": False},
    "1pct_120ep": {"budget": "1pct_88_22", "epochs": 120, "frozen_probe": False},
    "5pct_100ep": {"budget": "5pct_440_110", "epochs": 100, "frozen_probe": False},
    "5pct_200ep": {"budget": "5pct_440_110", "epochs": 200, "frozen_probe": False},
    "frozen_probe_1pct_120ep": {"budget": "1pct_88_22", "epochs": 120, "frozen_probe": True},
}

for pct,ep in [(2,220),(10,90),(25,85),(100,85),(1,720),(1,1200)]:
    REGIME_SPECS[f"{pct}pct_{ep}ep"]={"budget":f"{pct}pct_{88*pct}_{22*pct}","epochs":ep,"frozen_probe":False}
VAL_MILESTONES = [0.25, 0.20, 0.16, 0.14, 0.12]


def make_strict_nested_splits(train_split: dict, split_seed: int) -> dict:
    """Identical deterministic 4-train : 1-val nested sequence split as Rev1."""
    n_rows = train_split["X_noisy"].shape[0]
    assert n_rows == 44000
    n_seq = n_rows // 4
    rng = np.random.default_rng(split_seed)
    perm = rng.permutation(n_seq)

    b5 = perm[:550].reshape(110, 5)
    tr_1 = np.sort(b5[:22, :4].reshape(-1))
    va_1 = np.sort(b5[:22, 4].reshape(-1))
    tr_5 = np.sort(b5[:110, :4].reshape(-1))
    va_5 = np.sort(b5[:110, 4].reshape(-1))

    assert len(set(tr_1) & set(va_1)) == 0
    assert len(set(tr_5) & set(va_5)) == 0
    assert set(tr_1).issubset(set(tr_5)) and set(va_1).issubset(set(va_5))

    def slice_seq(seq_ids: np.ndarray) -> dict:
        row_idx = np.concatenate([np.arange(s * 4, s * 4 + 4) for s in seq_ids])
        return {
            "seq_ids": [int(s) for s in seq_ids.tolist()],
            "X_noisy": train_split["X_noisy"][row_idx],
            "X_clean": train_split["X_clean"][row_idx],
            "meta": train_split["meta"][row_idx],
        }

    pct=int(REGIME_SPECS[sys.argv[sys.argv.index("--regimes")+1]]["budget"].split("pct")[0])
    block=perm[:110*pct].reshape(-1,5)
    return {
        f"{pct}pct_{88*pct}_{22*pct}":{"train":slice_seq(np.sort(block[:,:4].reshape(-1))),"val":slice_seq(np.sort(block[:,4]))},
        "split_seed": split_seed,
        "1pct_88_22": {"train": slice_seq(tr_1), "val": slice_seq(va_1)},
        "5pct_440_110": {"train": slice_seq(tr_5), "val": slice_seq(va_5)},
    }


def forward_deploy_only(model: EVADenoiseJEPAModel, x: torch.Tensor) -> torch.Tensor:
    """Bit-identical to model(x)[0] while never touching unused projector BN layers."""
    f = F.gelu(model.stem(x))
    f = model.b0(f)
    f = model.b1(f)
    f = model.b2(f)
    c = F.gelu(model.comp(f)).flatten(1)
    h = model.fc_h(c)
    return model.decode(f, h, x)


@torch.no_grad()
def calibrate_budget_sigma2(model: EVADenoiseJEPAModel, budget_val: dict, device: torch.device) -> dict:
    model.eval()
    meta = budget_val["meta"]
    seq_ids_all = budget_val["seq_ids"]
    n_seq = len(meta) // 4
    seq_snr = meta[0::4, 1]
    hi_seq_mask = seq_snr >= 22.0
    n_hi_seq = int(hi_seq_mask.sum())

    if n_hi_seq >= 6:
        used_local_idx = np.flatnonzero(hi_seq_mask)
        rule_used = "snr_ge_22dB"
    else:
        k_top = max(4, int(round(0.35 * n_seq)))
        used_local_idx = np.argsort(seq_snr)[-k_top:]
        rule_used = "fallback_top35pct_snr"

    used_global_seq_ids = [int(seq_ids_all[int(k)]) for k in used_local_idx]
    row_idx = np.concatenate([np.arange(s * 4, s * 4 + 4) for s in used_local_idx])
    xn = torch.from_numpy(budget_val["X_noisy"][row_idx]).to(device)
    xc = budget_val["X_clean"][row_idx, :, -1, :]
    xcur = budget_val["X_noisy"][row_idx, 0:2, -1, :]

    uh = forward_deploy_only(model, xn)
    p = uh.cpu().numpy()
    e0_r, e0_i = xcur[:, 0] - xc[:, 0], xcur[:, 1] - xc[:, 1]
    e1_r, e1_i = p[:, 0] - xc[:, 0], p[:, 1] - xc[:, 1]
    v = float(np.mean(e0_r ** 2 + e0_i ** 2))
    q = float(np.mean(e1_r ** 2 + e1_i ** 2))
    c = float(np.mean(e0_r * e1_r + e0_i * e1_i))
    return {
        "sigma2_budget": q,
        "v_calib": v,
        "c_cross_calib": c,
        "n_val_seq_total": n_seq,
        "n_hi_seq_ge22": n_hi_seq,
        "n_calib_seq_used": int(len(used_local_idx)),
        "calib_seq_ids_used": used_global_seq_ids,
        "calib_snr_min": float(seq_snr[used_local_idx].min()),
        "calib_snr_max": float(seq_snr[used_local_idx].max()),
        "rule_used": rule_used,
    }


def load_arm_initial_model(arm: str, pretrain_seed: int, train_seed: int, device: torch.device) -> tuple[EVADenoiseJEPAModel, dict]:
    """Load exact initial state according to arm specification."""
    if arm == "A_std":
        set_seed(train_seed)
        model = EVADenoiseJEPAModel(mode="supervised_2d").to(device)
        src_info = {
            "init_source": f"scratch_set_seed({train_seed})",
            "pretrain_ckpt_path": None,
            "pretrain_ckpt_sha256": None,
        }
        return model, src_info

    snap_path, snap = ensure_shared_init_snapshot(pretrain_seed)
    model = EVADenoiseJEPAModel(mode="lejepa_sadl_2d").to(device)

    if arm in ("A_shared","Aphase","Anone","Aconj","Ashift"):
        model.load_state_dict(copy.deepcopy(snap["model_init_state"]), strict=True)
        src_info = {
            "init_source": f"shared_init_snapshot:{snap_path.name}",
            "init_snapshot_sha256": sha256_file(snap_path),
            "pretrain_ckpt_path": None,
            "pretrain_ckpt_sha256": None,
        }
        return model, src_info

    pre_path = REV3_ROOT / "checkpoints" / "pretrain" / f"pretrain_{arm}_seed{pretrain_seed}.pt"
    assert pre_path.is_file(), f"Missing pretrained checkpoint for Arm {arm} seed {pretrain_seed}: {pre_path}"
    pre_sha = sha256_file(pre_path)
    ckpt = torch.load(str(pre_path), map_location="cpu", weights_only=False)
    model.load_state_dict(copy.deepcopy(ckpt["state_dict"]), strict=True)

    # Assert deploy decoder head is BIT-EXACT identical to init_seed{pretrain_seed}.pt!
    dec_init_sha = snap["component_sha256"]["deploy_decoder_head"]
    dec_loaded_sha = sha256_state_subset(model.state_dict(), DECODER_ATTRS)
    assert dec_loaded_sha == dec_init_sha, f"Deploy decoder head mismatch in pretrained {arm} seed {pretrain_seed}!"

    src_info = {
        "init_source": f"pretrained_{arm}_seed{pretrain_seed}",
        "init_snapshot_sha256": sha256_file(snap_path),
        "pretrain_ckpt_path": str(pre_path),
        "pretrain_ckpt_sha256": pre_sha,
        "decoder_head_bit_exact_with_init": True,
    }
    return model, src_info


def train_single_finetune_run(
    arm: str,
    seed_idx: int,
    protocol: str,
    regime: str,
    tr_split: dict,
    va_split: dict,
    splits_all: dict,
    device: torch.device,
    out_ckpt_dir: Path,
    out_res_dir: Path,
    skip_existing: bool = True,
) -> dict:
    pretrain_seed = 53000 + seed_idx
    split_seed = 51000 + seed_idx
    train_seed = 52000 + seed_idx
    spec = REGIME_SPECS[regime]
    epochs = int(spec["epochs"])
    frozen_probe = bool(spec["frozen_probe"])
    proto_use = "U_frozen_probe" if frozen_probe else protocol

    run_tag = f"{arm}_{regime}_proto{proto_use}_s{seed_idx}"
    res_json_p = out_res_dir / f"{run_tag}.json"
    if skip_existing and res_json_p.is_file():
        print(f"  [SKIP existing] {run_tag}", flush=True)
        return json.loads(res_json_p.read_text(encoding="utf-8"))

    model, src_info = load_arm_initial_model(arm, pretrain_seed, train_seed, device)
    # Reset downstream train RNG identically for all arms AFTER model loading!
    set_seed(train_seed)

    # Freeze unused projector/predictor during finetuning so deploy params are strictly identical across all 6 arms
    freeze_attrs(model, PROJ_ATTRS + PRED_ATTRS)
    trunk_params = get_module_params(model, TRUNK_ATTRS)
    decoder_params = get_module_params(model, DECODER_ATTRS)
    trunk_names = [n for n, _ in model.named_parameters() if n.startswith(tuple(f"{a}." for a in TRUNK_ATTRS))]
    decoder_names = [n for n, _ in model.named_parameters() if n.startswith(tuple(f"{a}." for a in DECODER_ATTRS))]

    if frozen_probe:
        freeze_attrs(model, TRUNK_ATTRS)
        active_attrs = DECODER_ATTRS
        frozen_attrs_ft = TRUNK_ATTRS + PROJ_ATTRS + PRED_ATTRS
        param_groups = [{"name": "frozen_probe_decoder_only", "params": decoder_params, "lr": 2.0e-3}]
        group_name_map = [decoder_names]
        expected_trainable = 10468
    elif protocol == "U":
        active_attrs = TRUNK_ATTRS + DECODER_ATTRS
        frozen_attrs_ft = PROJ_ATTRS + PRED_ATTRS
        param_groups = [{"name": "uniform_all_deploy", "params": trunk_params + decoder_params, "lr": 2.0e-3}]
        group_name_map = [trunk_names + decoder_names]
        expected_trainable = 400180
    elif protocol == "R":
        active_attrs = TRUNK_ATTRS + DECODER_ATTRS
        frozen_attrs_ft = PROJ_ATTRS + PRED_ATTRS
        if arm in ("A_std", "A_shared"):
            param_groups = [{"name": "scratch_all_deploy", "params": trunk_params + decoder_params, "lr": 2.0e-3}]
            group_name_map = [trunk_names + decoder_names]
        else:
            param_groups = [
                {"name": "pretrained_backbone_trunk", "params": trunk_params, "lr": 4.5e-4},
                {"name": "deploy_decoder_head", "params": decoder_params, "lr": 2.5e-3},
            ]
            group_name_map = [trunk_names, decoder_names]
        expected_trainable = 400180
    else:
        raise ValueError(f"Unknown protocol: {protocol}")

    opt = torch.optim.AdamW(param_groups, weight_decay=2.0e-4)

    # STRICT Section 10.2 PRE-STEP-1 PARAMETER GROUP AUDIT & ASSERTION!
    param_group_audit = []
    total_opt_params = 0
    for gi, pg in enumerate(opt.param_groups):
        n_p = sum(p.numel() for p in pg["params"])
        total_opt_params += n_p
        param_group_audit.append({
            "group_idx": gi,
            "name": pg["name"],
            "initial_lr": float(pg["lr"]),
            "weight_decay": float(pg["weight_decay"]),
            "num_params": int(n_p),
            "num_tensors": len(pg["params"]),
            "param_names": group_name_map[gi],
        })
    assert total_opt_params == expected_trainable, f"Trainable param mismatch: {total_opt_params} != {expected_trainable}"
    if protocol == "U" and not frozen_probe:
        assert len(opt.param_groups) == 1 and abs(opt.param_groups[0]["lr"] - 2.0e-3) < 1e-12, "Protocol U LR assertion failed!"
    elif protocol == "R" and not frozen_probe and arm not in ("A_std", "A_shared"):
        assert len(opt.param_groups) == 2
        assert abs(opt.param_groups[0]["lr"] - 4.5e-4) < 1e-12 and abs(opt.param_groups[1]["lr"] - 2.5e-3) < 1e-12

    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1.0e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    ema_model = copy.deepcopy(model).to(device)
    for p in ema_model.parameters():
        p.requires_grad_(False)

    n_tr = tr_split["X_noisy"].shape[0]
    bs = 128 if n_tr >= 1600 else max(32, min(64, n_tr // 6))  # 1%: 352//6=58; 5%: 128
    steps_per_ep = max(1, (n_tr + bs - 1) // bs)

    X_tr = torch.from_numpy(tr_split["X_noisy"]).to(device)
    Y_tr = torch.from_numpy(tr_split["X_clean"]).to(device)
    g_aug = torch.Generator(device=device).manual_seed(train_seed + 777)
    g_perm = torch.Generator(device=device).manual_seed(train_seed + 888)

    # Snapshot frozen modules to verify zero drift
    frozen_before = {a: copy.deepcopy(getattr(model, a).state_dict()) for a in frozen_attrs_ft}
    all_opt_params = [p for pg in opt.param_groups for p in pg["params"]]

    # Selection trackers (BOTH primary composite AND sensitivity NMSE_all-only on exact same trajectory!)
    best_comp_score, best_comp_ep, best_comp_src, best_comp_val = float("inf"), epochs, "last_raw", None
    best_comp_state = None
    best_nmse_val, best_nmse_ep, best_nmse_src = float("inf"), epochs, "last_raw"
    best_nmse_state = None

    xc_v = va_split["X_clean"][:, :, -1, :]
    xr_v = va_split["X_noisy"][:, 0:2, -1, :]
    raw_val_nmse = float(np.sum((xr_v - xc_v) ** 2) / (np.sum(xc_v ** 2) + 1e-12))

    acc = {
        "planned_batches": 0,
        "executed_batches": 0,
        "skipped_small_batches": 0,
        "optimizer_updates": 0,
        "amp_overflow_skips": 0,
        "effective_samples_seen": 0,
    }
    skipped_hasher = hashlib.sha256()
    milestones_updates = {f"val_le_{m:.2f}": None for m in VAL_MILESTONES}
    curve = []
    t0 = time.time()

    for ep in range(1, epochs + 1):
        set_arm_train_modes(model, active_attrs, frozen_attrs_ft)
        perm = torch.randperm(n_tr, generator=g_perm, device=device)
        ep_loss = 0.0
        ep_exec = 0

        for bi in range(steps_per_ep):
            acc["planned_batches"] += 1
            idx = perm[bi * bs : min((bi + 1) * bs, n_tr)]
            if len(idx) < 8:
                acc["skipped_small_batches"] += 1
                skipped_hasher.update(idx.detach().cpu().numpy().astype(np.int32).tobytes())
                continue
            xn, xc = phys_augment_gen(X_tr[idx], g_aug, x_c=Y_tr[idx], use_phys_equiv=True,augstyle=arm[1:] if arm[1:] in ("none","phase","conj","shift") else "full")
            u_clean_cur = xc[:, :, -1, :]

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                u_hat = forward_deploy_only(model, xn)
                row_pow = u_clean_cur.pow(2).mean(dim=(1, 2), keepdim=True)
                w_row = 1.0 / (row_pow + 0.015)
                w_row = w_row / w_row.mean()
                loss = (w_row * (u_hat - u_clean_cur).pow(2)).mean() + 0.5 * F.mse_loss(u_hat, u_clean_cur)

            scale_before = scaler.get_scale()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(all_opt_params, 2.0)
            scaler.step(opt)
            scaler.update()
            scale_after = scaler.get_scale()

            acc["executed_batches"] += 1
            ep_exec += 1
            if scale_after < scale_before:
                acc["amp_overflow_skips"] += 1
            else:
                acc["optimizer_updates"] += 1
                acc["effective_samples_seen"] += int(len(idx))

            ema_d = 0.0 if ep <= 5 else 0.98
            with torch.no_grad():
                for pe, pc in zip(ema_model.parameters(), model.parameters()):
                    pe.data.mul_(ema_d).add_(pc.data, alpha=1.0 - ema_d)
                for be, bc in zip(ema_model.buffers(), model.buffers()):
                    be.data.copy_(bc.data)

            ep_loss += float(loss.item())

        sched.step()

        if ep % 5 == 0 or ep == epochs:
            mv = evaluate_denoise(model, va_split, device)
            raw_nmse = float(mv["nmse_all"])
            raw_weak = float(mv["nmse_weak_taps"])
            sc_raw = raw_nmse + 0.4 * raw_weak
            if sc_raw < best_comp_score:
                best_comp_score, best_comp_ep, best_comp_src, best_comp_val = sc_raw, ep, "raw", raw_nmse
                best_comp_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if raw_nmse < best_nmse_val:
                best_nmse_val, best_nmse_ep, best_nmse_src = raw_nmse, ep, "raw"
                best_nmse_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            ema_nmse, ema_weak = None, None
            cur_best_val = raw_nmse
            if ep > 10:
                me = evaluate_denoise(ema_model, va_split, device)
                ema_nmse = float(me["nmse_all"])
                ema_weak = float(me["nmse_weak_taps"])
                cur_best_val = min(raw_nmse, ema_nmse)
                sc_ema = ema_nmse + 0.4 * ema_weak
                if sc_ema < best_comp_score:
                    best_comp_score, best_comp_ep, best_comp_src, best_comp_val = sc_ema, ep, "ema", ema_nmse
                    best_comp_state = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}
                if ema_nmse < best_nmse_val:
                    best_nmse_val, best_nmse_ep, best_nmse_src = ema_nmse, ep, "ema"
                    best_nmse_state = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}

            for m_thr in VAL_MILESTONES:
                mk = f"val_le_{m_thr:.2f}"
                if milestones_updates[mk] is None and cur_best_val <= m_thr:
                    milestones_updates[mk] = int(acc["optimizer_updates"])

            curve.append({
                "ep": ep,
                "optimizer_updates": int(acc["optimizer_updates"]),
                "train_loss": round(ep_loss / max(ep_exec, 1), 6),
                "val_nmse_raw": round(raw_nmse, 6),
                "val_weak_raw": round(raw_weak, 6),
                "val_nmse_ema": round(ema_nmse, 6) if ema_nmse is not None else None,
                "val_weak_ema": round(ema_weak, 6) if ema_weak is not None else None,
            })

    # Verify frozen modules never drifted
    for a, sd_b in frozen_before.items():
        sd_a = getattr(model, a).state_dict()
        for k, v in sd_b.items():
            assert torch.equal(v.cpu(), sd_a[k].cpu()), f"Finetune mutated frozen {a}.{k}!"

    elapsed_s = round(time.time() - t0, 2)
    last_raw_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    last_ema_state = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}

    # Compute final-20% convergence slope on val NMSE (min(raw, ema) at 80% epoch vs 100% epoch)
    ep80 = int(round(0.8 * epochs))
    c80 = min(curve, key=lambda r: abs(r["ep"] - ep80))
    c100 = curve[-1]
    v80 = min(c80["val_nmse_raw"], c80["val_nmse_ema"]) if c80["val_nmse_ema"] is not None else c80["val_nmse_raw"]
    v100 = min(c100["val_nmse_raw"], c100["val_nmse_ema"]) if c100["val_nmse_ema"] is not None else c100["val_nmse_raw"]
    final_20pct_rel_drop_pct = 100.0 * (v80 - v100) / max(v80, 1e-12)
    # Learning curve area (mean val NMSE across sampled checkpoints)
    val_series = [min(r["val_nmse_raw"], r["val_nmse_ema"]) if r["val_nmse_ema"] is not None else r["val_nmse_raw"] for r in curve]
    val_auc_mean = float(np.mean(val_series))

    # Validation only. No test arrays are loaded in this process.
    def eval_state(sd_cpu: dict, do_calib: bool = False):
        m_ev = EVADenoiseJEPAModel(mode="lejepa_sadl_2d").to(device)
        m_ev.load_state_dict(sd_cpu, strict=True)
        m_ev.eval()
        e6 = evaluate_denoise(m_ev, va_split, device)
        e8 = e6
        cal = calibrate_budget_sigma2(m_ev, va_split, device) if do_calib else None
        del m_ev
        return e6, e8, cal

    e6_best, e8_best, cal_best = eval_state(best_comp_state, do_calib=True)
    e6_nmse_only, e8_nmse_only, cal_nmse_only = eval_state(best_nmse_state, do_calib=True)
    e6_last_raw, e8_last_raw, _ = eval_state(last_raw_state, do_calib=False)
    e6_last_ema, e8_last_ema, _ = eval_state(last_ema_state, do_calib=False)

    # Save ALL 4 checkpoints cleanly to disk!
    run_ckpt_dir = out_ckpt_dir / f"{regime}_proto{proto_use}" / f"s{seed_idx}"
    run_ckpt_dir.mkdir(parents=True, exist_ok=True)
    p_best = run_ckpt_dir / f"{run_tag}_best.pt"
    p_nmse = run_ckpt_dir / f"{run_tag}_best_nmse_only.pt"
    p_lraw = run_ckpt_dir / f"{run_tag}_last_raw.pt"
    p_lema = run_ckpt_dir / f"{run_tag}_last_ema.pt"

    torch.save({"state_dict": best_comp_state, "sigma2_budget": cal_best["sigma2_budget"], "arm": arm, "regime": regime, "protocol": proto_use, "seed_idx": seed_idx}, str(p_best))
    torch.save({"state_dict": best_nmse_state, "sigma2_budget": cal_nmse_only["sigma2_budget"], "arm": arm, "regime": regime, "protocol": proto_use, "seed_idx": seed_idx}, str(p_nmse))
    torch.save({"state_dict": last_raw_state, "arm": arm, "regime": regime, "protocol": proto_use, "seed_idx": seed_idx}, str(p_lraw))
    torch.save({"state_dict": last_ema_state, "arm": arm, "regime": regime, "protocol": proto_use, "seed_idx": seed_idx}, str(p_lema))

    payload = {
        "run_tag": run_tag,
        "arm": arm,
        "seed_idx": seed_idx,
        "pretrain_seed": pretrain_seed,
        "split_seed": split_seed,
        "train_seed": train_seed,
        "protocol": proto_use,
        "regime": regime,
        "budget": spec["budget"],
        "frozen_probe": frozen_probe,
        "epochs": epochs,
        "batch_size": bs,
        "init_info": src_info,
        "param_group_audit_pre_step1": param_group_audit,
        "batch_and_amp_accounting": {
            **acc,
            "skipped_rows_sha256": skipped_hasher.hexdigest(),
            "elapsed_s": elapsed_s,
        },
        "selection_summary": {
            "budget_val_raw_obs_nmse": raw_val_nmse,
            "best_composite": {"ep": best_comp_ep, "src": best_comp_src, "val_nmse": best_comp_val, "score": best_comp_score},
            "best_nmse_only": {"ep": best_nmse_ep, "src": best_nmse_src, "val_nmse": best_nmse_val},
            "final_20pct_val_nmse_at_80pct": v80,
            "final_20pct_val_nmse_at_100pct": v100,
            "final_20pct_rel_drop_pct": round(final_20pct_rel_drop_pct, 4),
            "val_curve_auc_mean": round(val_auc_mean, 6),
            "milestones_optimizer_updates": milestones_updates,
        },
        "budget_calib_best_composite": cal_best,
        "budget_calib_best_nmse_only": cal_nmse_only,
        "checkpoints": {
            "best_composite": {"path": str(p_best), "sha256": sha256_file(p_best)},
            "best_nmse_only": {"path": str(p_nmse), "sha256": sha256_file(p_nmse)},
            "last_raw": {"path": str(p_lraw), "sha256": sha256_file(p_lraw)},
            "last_ema": {"path": str(p_lema), "sha256": sha256_file(p_lema)},
        },
        "validation_summary": {
            "best_composite": e6_best,
            "best_nmse_only": e6_nmse_only,
            "last_raw": e6_last_raw,
            "last_ema": e6_last_ema,
        },
        "curve": curve,
    }
    payload["train_ids"]=tr_split["seq_ids"]
    payload["val_ids"]=va_split["seq_ids"]
    res_json_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    lr_str = "/".join(f"{pg['initial_lr']:.1e}" for pg in param_group_audit)
    print(
        f"  [{run_tag:36s}] lr={lr_str:13s} upd={acc['optimizer_updates']:4d}(amp={acc['amp_overflow_skips']}) "
        f"| val={e6_best['nmse_all']:.4f}(noW={e6_nmse_only['nmse_all']:.4f},lE={e6_last_ema['nmse_all']:.4f}) "
        f"  @{best_comp_ep:3d}/{best_comp_src:3s} s2={cal_best['sigma2_budget']:.5f} ({elapsed_s}s)",
        flush=True,
    )

    del model, ema_model, X_tr, Y_tr
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return payload


def main():
    import time
    while (REV3_ROOT/"work/reserve_link").exists():time.sleep(5)
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed_idx", required=True, type=int, choices=range(5000))
    ap.add_argument("--arms", nargs="+", default=["A_std", "A_shared", "B", "C", "D", "E"])
    ap.add_argument("--protocol", required=True, choices=["U", "R"])
    ap.add_argument("--regimes", nargs="+", required=True, choices=list(REGIME_SPECS.keys()))
    ap.add_argument("--no_skip", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mat_sha = sha256_file(DATA_MAT)
    assert mat_sha == DATA_MAT_EXPECTED_SHA256, f"DATA_MAT SHA mismatch: {mat_sha}"

    out_ckpt_dir = REV3_ROOT / "checkpoints" / "finetune"
    out_res_dir = REV3_ROOT / "results" / "finetune"
    out_ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_res_dir.mkdir(parents=True, exist_ok=True)

    import scipy.io as sio
    # Development: test sets only for separate scoring after all selections.
    raw=sio.loadmat(str(DATA_MAT),variable_names=["train"],squeeze_me=True,struct_as_record=False)["train"]
    splits_all={"train":{k:np.asarray(getattr(raw,k),dtype=np.float32) for k in ["X_noisy","X_clean","meta"]}}
    split_seed = 51000 + args.seed_idx
    sp = make_strict_nested_splits(splits_all["train"], split_seed)

    # Save split manifest per seed_idx
    sp_man_p = out_res_dir / f"splits_manifest_s{args.seed_idx}.json"
    if not sp_man_p.is_file():
        sp_man = {
            "seed_idx": args.seed_idx,
            "pretrain_seed": 53000 + args.seed_idx,
            "split_seed": split_seed,
            "train_seed": 52000 + args.seed_idx,
            "1pct_train_seq_ids": sp["1pct_88_22"]["train"]["seq_ids"],
            "1pct_val_seq_ids": sp["1pct_88_22"]["val"]["seq_ids"],
            "5pct_train_seq_ids": sp["5pct_440_110"]["train"]["seq_ids"],
            "5pct_val_seq_ids": sp["5pct_440_110"]["val"]["seq_ids"],
        }
        sp_man_p.write_text(json.dumps(sp_man, indent=2), encoding="utf-8")

    print(
        f"\n===== REV3 FINETUNE seed_idx={args.seed_idx} (pre={53000+args.seed_idx}, sp={split_seed}, tr={52000+args.seed_idx}) "
        f"proto={args.protocol} regimes={args.regimes} arms={args.arms} =====",
        flush=True,
    )
    for regime in args.regimes:
        bkey = REGIME_SPECS[regime]["budget"]
        tr_d = sp[bkey]["train"]
        va_d = sp[bkey]["val"]
        skipped_shas = {}
        for arm in args.arms:
            if REGIME_SPECS[regime]["frozen_probe"] and arm == "A_std":
                continue  # A_shared covers random frozen trunk with exact shared decoder init
            rec = train_single_finetune_run(
                arm=arm,
                seed_idx=args.seed_idx,
                protocol=args.protocol,
                regime=regime,
                tr_split=tr_d,
                va_split=va_d,
                splits_all=splits_all,
                device=device,
                out_ckpt_dir=out_ckpt_dir,
                out_res_dir=out_res_dir,
                skip_existing=(not args.no_skip),
            )
            skipped_shas[arm] = rec["batch_and_amp_accounting"]["skipped_rows_sha256"]
        # Assert identical skipped-row stream across all arms in this regime!
        uniq_shas = set(skipped_shas.values())
        assert len(uniq_shas) == 1, f"Skipped-row stream diverged across arms in {regime}: {skipped_shas}"
    print(f"REV3_FINETUNE_BATCH_DONE seed_idx={args.seed_idx} proto={args.protocol} regimes={args.regimes}", flush=True)


if __name__ == "__main__":
    main()
