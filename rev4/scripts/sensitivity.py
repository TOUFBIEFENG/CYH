r"""
rev3_pretrain.py —— V2 Rev3 独立无标注预训练进程（严格零标注隔离：绝不导入 scipy.io，绝不访问 stage3_fullspeed_data.mat！）
支持实验臂：
  - B : 1.50 L_N2N （纯跨帧 N2N，PureN2NBackboneWrapper 彻底跳过目标视角、投影器/BN、jepa_pred、SIGReg、SADL）
  - C : 0.25 L_pred + 0.08 L_SIGReg + 0.15 L_SADL （纯 JEPA 表征，完全去除 N2N 头优化）
  - D : 1.50 L_N2N + 0.25 L_pred + 0.08 L_SIGReg + 0.15 L_SADL （完整 V2，额外在 Ep 1/5/10/20 执行零扰动梯度冲突诊断）
  - E : 1.50 L_N2N + 0.08 L_SIGReg + 0.15 L_SADL （N2N + 正则，彻底跳过 jepa_pred 与 L_pred）
  - F : 1.50 L_N2N + 0.25 L_pred （Phase 4 诊断：N2N + 预测，去 SIGReg/SADL）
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
    UNLABELED_BIN,
    UNLABELED_BIN_EXPECTED_SHA256,
    CrossFrameN2NHead,
    EVADenoiseJEPAModel,
    PureN2NBackboneWrapper,
    SADLLoss,
    SIGRegLossSeeded,
    compute_param_breakdown,
    ensure_shared_init_snapshot,
    freeze_attrs,
    get_module_params,
    phys_augment_gen,
    set_arm_train_modes,
    sha256_array,
    sha256_file,
    sha256_full_state,
    sha256_state_subset,
)


def _flatten_trunk_grads(trunk_params: list[torch.nn.Parameter]) -> torch.Tensor:
    parts = []
    for p in trunk_params:
        if p.grad is None:
            parts.append(torch.zeros_like(p, dtype=torch.float32).reshape(-1))
        else:
            parts.append(p.grad.detach().float().reshape(-1))
    return torch.cat(parts, dim=0)


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    na = float(a.norm().item())
    nb = float(b.norm().item())
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(torch.dot(a, b).item() / (na * nb))


def run_gradient_conflict_diagnostic(
    model: EVADenoiseJEPAModel,
    n2n_head: CrossFrameN2NHead,
    sigreg: SIGRegLossSeeded,
    sadl: SADLLoss,
    diag_xn: torch.Tensor,
    diag_x_ctx: torch.Tensor,
    diag_x_mid: torch.Tensor,
    diag_m_slot: int,
    diag_sigma2_p: torch.Tensor,
    seed: int,
    device: torch.device,
) -> dict:
    """
    Section 12.4: Measure shared-backbone gradients (g_N2N, g_pred, g_SIGReg, g_SADL) on a fixed diagnostic batch
    with ZERO perturbation to training weights, BN running stats, or main RNG streams!
    """
    model_sd_bak = {k: v.detach().clone() for k, v in model.state_dict().items()}
    n2n_sd_bak = {k: v.detach().clone() for k, v in n2n_head.state_dict().items()}
    cpu_rng_bak = torch.get_rng_state()
    cuda_rng_bak = torch.cuda.get_rng_state(device) if device.type == "cuda" else None

    trunk_params = get_module_params(model, TRUNK_ATTRS)
    all_active = get_module_params(model, TRUNK_ATTRS + PROJ_ATTRS + PRED_ATTRS) + list(n2n_head.parameters())

    # Freeze BN running stats during diagnostic by evaluating each component cleanly from identical backup state
    def eval_single_grad(comp_name: str) -> tuple[torch.Tensor, float]:
        model.load_state_dict(model_sd_bak, strict=True)
        n2n_head.load_state_dict(n2n_sd_bak, strict=True)
        # Keep BN layers in eval so running_mean/var never drift, while trunk stays differentiable
        model.eval()
        n2n_head.eval()
        for p in all_active:
            p.grad = None

        g_sig_diag = torch.Generator(device=device).manual_seed(seed + 88888)
        f_ctx, h_ctx, z_ctx = model.encode_backbone(diag_x_ctx)
        _, h_tgt, z_tgt = model.encode_backbone(diag_xn)

        if comp_name == "n2n":
            valid_last = (diag_xn[:, 3, 4, 0] > 0.5).float() * (diag_xn[:, 3, 3, 0] > 0.5).float()
            w_c = valid_last / (diag_sigma2_p + 0.025)
            w_c = w_c / w_c.mean().clamp_min(1e-6)
            u4 = n2n_head(f_ctx[:, :, 4, :], h_ctx)
            loss_c = (w_c.view(-1, 1, 1) * (u4 - diag_xn[:, 0:2, 4, :]).pow(2)).mean()
            f_mid, h_mid, _ = model.encode_backbone(diag_x_mid)
            vm = (diag_xn[:, 3, diag_m_slot, 0] > 0.5).float() * (diag_xn[:, 3, diag_m_slot - 1, 0] > 0.5).float()
            w_m = vm / (diag_sigma2_p + 0.025)
            w_m = w_m / w_m.mean().clamp_min(1e-6)
            um = n2n_head(f_mid[:, :, diag_m_slot, :], h_mid)
            loss_c = loss_c + 0.6 * (w_m.view(-1, 1, 1) * (um - diag_xn[:, 0:2, diag_m_slot, :]).pow(2)).mean()
        elif comp_name == "pred":
            z_pred = model.jepa_pred(z_ctx)
            loss_c = F.mse_loss(z_pred, z_tgt.detach())
        elif comp_name == "sigreg":
            z_all = torch.cat([z_ctx.float(), z_tgt.float()], dim=0)
            loss_c = sigreg(z_all, g_sig_diag)
        elif comp_name == "sadl":
            z_all = torch.cat([z_ctx.float(), z_tgt.float()], dim=0)
            h_all = torch.cat([h_ctx.float(), h_tgt.float()], dim=0)
            loss_c, _ = sadl(h_all, z_all)
        else:
            raise ValueError(comp_name)

        loss_c.backward()
        g_vec = _flatten_trunk_grads(trunk_params)
        l_val = float(loss_c.item())
        for p in all_active:
            p.grad = None
        return g_vec, l_val

    g_n2n, v_n2n = eval_single_grad("n2n")
    g_pred, v_pred = eval_single_grad("pred")
    g_sig, v_sig = eval_single_grad("sigreg")
    g_sadl, v_sadl = eval_single_grad("sadl")

    wg_n2n = 1.50 * g_n2n
    wg_pred = 0.25 * g_pred
    wg_sig = 0.08 * g_sig
    wg_sadl = 0.15 * g_sadl
    wg_jepa_branch = wg_pred + wg_sig + wg_sadl
    wg_reg_total = wg_sig + wg_sadl
    wg_merged = wg_n2n + wg_jepa_branch

    merged_norm_pre = float(wg_merged.norm().item())
    merged_norm_post = min(merged_norm_pre, 2.0)

    # Restore exact training state & RNG
    model.load_state_dict(model_sd_bak, strict=True)
    n2n_head.load_state_dict(n2n_sd_bak, strict=True)
    for p in model.parameters():
        p.grad = None
    for p in n2n_head.parameters():
        p.grad = None
    torch.set_rng_state(cpu_rng_bak)
    if cuda_rng_bak is not None:
        torch.cuda.set_rng_state(cuda_rng_bak, device)

    # Verify bitwise identity of restoration
    for k, v in model_sd_bak.items():
        assert torch.equal(v, model.state_dict()[k]), f"Grad diag mutated model state {k}!"
    for k, v in n2n_sd_bak.items():
        assert torch.equal(v, n2n_head.state_dict()[k]), f"Grad diag mutated n2n state {k}!"

    return {
        "loss_values": {"n2n": v_n2n, "pred": v_pred, "sigreg": v_sig, "sadl": v_sadl},
        "raw_grad_norms": {
            "g_n2n": float(g_n2n.norm().item()),
            "g_pred": float(g_pred.norm().item()),
            "g_sigreg": float(g_sig.norm().item()),
            "g_sadl": float(g_sadl.norm().item()),
        },
        "weighted_grad_norms": {
            "1.50_n2n": float(wg_n2n.norm().item()),
            "0.25_pred": float(wg_pred.norm().item()),
            "0.08_sigreg": float(wg_sig.norm().item()),
            "0.15_sadl": float(wg_sadl.norm().item()),
            "jepa_branch_total": float(wg_jepa_branch.norm().item()),
            "reg_total": float(wg_reg_total.norm().item()),
            "merged_pre_clip": merged_norm_pre,
            "merged_post_clip": merged_norm_post,
        },
        "cosine_similarities": {
            "n2n_vs_pred": _cos_sim(g_n2n, g_pred),
            "n2n_vs_sigreg": _cos_sim(g_n2n, g_sig),
            "n2n_vs_sadl": _cos_sim(g_n2n, g_sadl),
            "pred_vs_sigreg": _cos_sim(g_pred, g_sig),
            "pred_vs_sadl": _cos_sim(g_pred, g_sadl),
            "sigreg_vs_sadl": _cos_sim(g_sig, g_sadl),
            "n2n_vs_jepa_branch_total": _cos_sim(wg_n2n, wg_jepa_branch),
            "n2n_vs_reg_total": _cos_sim(wg_n2n, wg_reg_total),
            "pred_vs_reg_total": _cos_sim(wg_pred, wg_reg_total),
        },
    }


def pretrain_arm(arm: str, pretrain_seed: int, epochs: int = 20, bs: int = 512, tag: str = "") -> dict:
    from views import Views
    name=arm
    arm="B"
    assert torch.cuda.is_available()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    # Verify unlabeled bin SHA-256 strictly before opening memmap
    unlab_sha = sha256_file(UNLABELED_BIN)
    assert unlab_sha == UNLABELED_BIN_EXPECTED_SHA256, f"Unlabeled bin SHA mismatch: {unlab_sha}"

    snap_path, snap = ensure_shared_init_snapshot(pretrain_seed)
    init_comp_sha = snap["component_sha256"]

    model = EVADenoiseJEPAModel(mode="lejepa_sadl_2d").to(device)
    model.load_state_dict(copy.deepcopy(snap["model_init_state"]), strict=True)
    n2n_head = CrossFrameN2NHead(ch=64, d_h=128).to(device)
    n2n_head.load_state_dict(copy.deepcopy(snap["n2n_head_init_state"]), strict=True)
    sigreg = SIGRegLossSeeded(n_slices=512, n_knots=17, t_max=4.0).to(device)
    sadl = SADLLoss(cca_reg=1e-2, margin=0.90).to(device)

    p_breakdown = compute_param_breakdown(model, n2n_head)

    # Strict arm-specific module isolation & optimizer setup
    wrap_b = None
    if arm == "B":
        wrap_b = PureN2NBackboneWrapper(model).to(device)
        opt_params = wrap_b.trunk_parameters() + list(n2n_head.parameters())
        active_attrs = TRUNK_ATTRS
        frozen_attrs = PROJ_ATTRS + PRED_ATTRS + DECODER_ATTRS
        use_n2n_head = True
        bb_fwds_avg = 1.5
    elif arm == "C":
        freeze_attrs(model, DECODER_ATTRS)
        n2n_head.eval()
        for p in n2n_head.parameters():
            p.requires_grad_(False)
        opt_params = get_module_params(model, TRUNK_ATTRS + PROJ_ATTRS + PRED_ATTRS)
        active_attrs = TRUNK_ATTRS + PROJ_ATTRS + PRED_ATTRS
        frozen_attrs = DECODER_ATTRS
        use_n2n_head = False
        bb_fwds_avg = 2.0
    elif arm == "D":
        freeze_attrs(model, DECODER_ATTRS)
        opt_params = get_module_params(model, TRUNK_ATTRS + PROJ_ATTRS + PRED_ATTRS) + list(n2n_head.parameters())
        active_attrs = TRUNK_ATTRS + PROJ_ATTRS + PRED_ATTRS
        frozen_attrs = DECODER_ATTRS
        use_n2n_head = True
        bb_fwds_avg = 2.5
    elif arm == "E":
        freeze_attrs(model, PRED_ATTRS + DECODER_ATTRS)
        opt_params = get_module_params(model, TRUNK_ATTRS + PROJ_ATTRS) + list(n2n_head.parameters())
        active_attrs = TRUNK_ATTRS + PROJ_ATTRS
        frozen_attrs = PRED_ATTRS + DECODER_ATTRS
        use_n2n_head = True
        bb_fwds_avg = 2.5
    else:  # F
        freeze_attrs(model, DECODER_ATTRS)
        opt_params = get_module_params(model, TRUNK_ATTRS + PROJ_ATTRS + PRED_ATTRS) + list(n2n_head.parameters())
        active_attrs = TRUNK_ATTRS + PROJ_ATTRS + PRED_ATTRS
        frozen_attrs = DECODER_ATTRS
        use_n2n_head = True
        bb_fwds_avg = 2.5

    # Snapshot frozen modules to assert zero drift at end of 20 epochs!
    frozen_before = {a: copy.deepcopy(getattr(model, a).state_dict()) for a in frozen_attrs}
    n2n_before = copy.deepcopy(n2n_head.state_dict()) if not use_n2n_head else None
    trunk_params = get_module_params(model, TRUNK_ATTRS)
    n_active_params = sum(p.numel() for p in opt_params)

    opt = torch.optim.AdamW(opt_params, lr=2.2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    unlab_mm = np.memmap(str(UNLABELED_BIN), dtype=np.float32, mode="r", shape=(320000, 4, 5, 16))
    # Independent sensitivity jobs only.
    use=name.split("X")[0]
    rows={"B8k":32000,"B40k":160000,"B8k20":32000,"B40k20":160000}.get(name,len(unlab_mm))
    views=Views(use,pretrain_seed,unlab_mm)
    indexes=np.arange(rows)
    if name.endswith("Xfull"):
        indexes=np.flatnonzero(unlab_mm[:,3,0,0]==1)
    if name in ("B8k20","B40k20"):
        epochs=20
    if name in ("B8k","B40k","B8k20","B40k20"):views.arm="B"
    augstyle={"Bphase":"phase","Bnone":"none","Bconj":"conj","Bshift":"shift"}.get(name,"full")
    n_tot = int(unlab_mm.shape[0])
    n_batches = (len(indexes) if name.endswith("20") else n_tot) // bs

    # Prepare fixed diagnostic batch for Arm D gradient conflict diagnostic (separate RNG seed+9999!)
    diag_pack = None
    if arm == "D":
        g_diag_cpu = torch.Generator(device="cpu").manual_seed(pretrain_seed + 9999)
        diag_idx = torch.randperm(n_tot, generator=g_diag_cpu)[:bs].numpy()
        diag_xn = torch.from_numpy(np.array(unlab_mm[diag_idx], dtype=np.float32, copy=True)).to(device)
        diag_x_ctx = diag_xn.clone()
        diag_x_ctx[:, 0:2, 4, :] = 0.0
        diag_x_ctx[:, 3, 4, :] = 0.0
        diag_m_slot = 2
        diag_x_mid = diag_xn.clone()
        diag_x_mid[:, 0:2, diag_m_slot, :] = 0.0
        diag_x_mid[:, 3, diag_m_slot, :] = 0.0
        diag_s2 = torch.pow(10.0, (3.0 * diag_xn[:, 2, -1, 0] - 3.0).clamp(-4.0, 0.5))
        diag_pack = (diag_xn, diag_x_ctx, diag_x_mid, diag_m_slot, diag_s2)

    # 4 strictly decoupled RNG streams (IDENTICAL consumption order across B/C/D/E/F!)
    g_perm = torch.Generator(device="cpu").manual_seed(pretrain_seed + 101)
    g_mask = torch.Generator(device="cpu").manual_seed(pretrain_seed + 202)
    g_aug = torch.Generator(device=device).manual_seed(pretrain_seed + 303)
    g_sig = torch.Generator(device=device).manual_seed(pretrain_seed + 404)

    first_batches_trace = []
    epoch_logs = []
    grad_conflict_logs = {}
    totals = {
        "planned_batches": 0,
        "executed_batches": 0,
        "skipped_small_batches": 0,
        "optimizer_updates": 0,
        "amp_overflow_skips": 0,
        "effective_samples_seen": 0,
    }

    sfx = f"_{tag}" if tag else ""
    print(f"\n===== [REV3 Pretrain Arm={arm} seed={pretrain_seed}{sfx}] active_params={n_active_params} fwds/b={bb_fwds_avg} =====", flush=True)
    t0 = time.time()

    for ep in range(1, epochs + 1):
        ep_t0 = time.time()
        if arm == "B":
            wrap_b.set_trunk_train(True)
            n2n_head.train(True)
        else:
            set_arm_train_modes(model, active_attrs, frozen_attrs)
            n2n_head.train(use_n2n_head)

        views.epoch(ep,n_batches,device)
        views.params=[]
        perm_np = np.concatenate([indexes[torch.randperm(len(indexes),generator=g_perm).numpy()] for _ in range((n_batches*bs+len(indexes)-1)//len(indexes))])[:n_batches*bs]
        perm_sha = sha256_array(perm_np)
        mask_hasher = hashlib.sha256()
        aug_hasher = hashlib.sha256()

        sum_n2n_t = torch.zeros((), device=device, dtype=torch.float64)
        sum_pred_t = torch.zeros((), device=device, dtype=torch.float64)
        sum_sig_t = torch.zeros((), device=device, dtype=torch.float64)
        sum_sadl_t = torch.zeros((), device=device, dtype=torch.float64)
        sum_tot_t = torch.zeros((), device=device, dtype=torch.float64)
        sum_bb_gnorm_t = torch.zeros((), device=device, dtype=torch.float64)
        clip_cnt_t = torch.zeros((), device=device, dtype=torch.int64)
        ep_planned, ep_exec, ep_opt_upd, ep_amp_skip = 0, 0, 0, 0

        for bi in range(n_batches):
            ep_planned += 1
            idx_np = perm_np[bi * bs : (bi + 1) * bs]
            xb_np = np.array(unlab_mm[idx_np], dtype=np.float32, copy=True)
            xn_raw = torch.from_numpy(xb_np).to(device, non_blocking=True)

            log_trace = (ep == 1 and bi < 5)
            log_aug_digest = (bi in (0, n_batches // 2, n_batches - 1))
            if log_trace or log_aug_digest:
                xn, aug_p = phys_augment_gen(xn_raw, g_aug, x_c=None, tracker=views,augstyle=augstyle,use_phys_equiv=True, return_params=True)
                if log_aug_digest:
                    aug_hasher.update(json.dumps(aug_p, sort_keys=True).encode("utf-8"))
            else:
                xn = phys_augment_gen(xn_raw, g_aug, x_c=None, tracker=views,augstyle=augstyle,use_phys_equiv=True, return_params=False)

            ch2 = xn[:, 2, -1, 0]
            sigma2_p = torch.pow(10.0, (3.0 * ch2 - 3.0).clamp(-4.0, 0.5))

            x_ctx = xn.clone()
            x_ctx[:, 0:2, 4, :] = 0.0
            x_ctx[:, 3, 4, :] = 0.0
            drop_early = float(torch.rand((1,), generator=g_mask).item()) < 0.35
            m_early = int(torch.randint(0, 3, (1,), generator=g_mask).item()) if drop_early else -1
            if drop_early:
                x_ctx[:, 0:2, m_early, :] = 0.0
                x_ctx[:, 3, m_early, :] = 0.0
            # ALL arms (even C) draw m_slot on odd batches so g_mask NEVER shifts across arms!
            m_slot = int(torch.randint(1, 4, (1,), generator=g_mask).item()) if (bi % 2 == 1) else -1
            mask_hasher.update(f"{int(drop_early)},{m_early},{m_slot};".encode("ascii"))

            if log_trace:
                first_batches_trace.append({
                    "epoch": ep,
                    "batch": bi,
                    "first8_row_ids": [int(v) for v in idx_np[:8].tolist()],
                    "first8_seq_ids": [int(v // 4) for v in idx_np[:8].tolist()],
                    "raw_batch_sha256": sha256_array(xb_np),
                    "aug_batch_sha256": sha256_array(xn.detach().cpu().numpy()),
                    "drop_early": drop_early,
                    "m_early": m_early,
                    "m_slot_odd": m_slot,
                    "aug_params": aug_p,
                })

            opt.zero_grad(set_to_none=True)
            loss_n2n = None
            loss_pred = None
            loss_sig = None
            loss_sadl = None

            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                if arm == "B":
                    loss_n2n=views.compute(xn,xn_raw,idx_np,bi,m_early,m_slot,sigma2_p,wrap_b,n2n_head)
                    loss = 1.50 * loss_n2n.float()

                elif arm == "C":
                    _, h_ctx, z_ctx = model.encode_backbone(x_ctx)
                    z_pred = model.jepa_pred(z_ctx)
                    _, h_tgt, z_tgt = model.encode_backbone(xn)
                    loss_pred = F.mse_loss(z_pred, z_tgt.detach())
                else:
                    # Arms D, E, F all compute N2N + two-view encode_backbone
                    f_ctx, h_ctx, z_ctx = model.encode_backbone(x_ctx)
                    _, h_tgt, z_tgt = model.encode_backbone(xn)
                    if arm in ("D", "F"):
                        z_pred = model.jepa_pred(z_ctx)
                        loss_pred = F.mse_loss(z_pred, z_tgt.detach())

                    valid_last = (xn[:, 3, 4, 0] > 0.5).float() * (xn[:, 3, 3, 0] > 0.5).float()
                    w_c = valid_last / (sigma2_p + 0.025)
                    w_c = w_c / w_c.mean().clamp_min(1e-6)
                    u_pred4 = n2n_head(f_ctx[:, :, 4, :], h_ctx)
                    loss_n2n = (w_c.view(-1, 1, 1) * (u_pred4 - xn[:, 0:2, 4, :]).pow(2)).mean()
                    if m_slot >= 1:
                        x_mid = xn.clone()
                        x_mid[:, 0:2, m_slot, :] = 0.0
                        x_mid[:, 3, m_slot, :] = 0.0
                        f_mid, h_mid, _ = model.encode_backbone(x_mid)
                        valid_m = (xn[:, 3, m_slot, 0] > 0.5).float() * (xn[:, 3, m_slot - 1, 0] > 0.5).float()
                        w_m = valid_m / (sigma2_p + 0.025)
                        w_m = w_m / w_m.mean().clamp_min(1e-6)
                        u_pred_m = n2n_head(f_mid[:, :, m_slot, :], h_mid)
                        loss_n2n = loss_n2n + 0.6 * (w_m.view(-1, 1, 1) * (u_pred_m - xn[:, 0:2, m_slot, :]).pow(2)).mean()

            # FP32 regularization & total loss composition (outside autocast, identical to Rev1!)
            if arm in ("C", "D", "E"):
                z_all = torch.cat([z_ctx.float(), z_tgt.float()], dim=0)
                h_all = torch.cat([h_ctx.float(), h_tgt.float()], dim=0)
                loss_sig = sigreg(z_all, g_sig)
                if bi % 4 == 0:
                    loss_sadl, _ = sadl(h_all, z_all)
                else:
                    loss_sadl = h_all.sum() * 0.0

                if arm == "C":
                    loss = 0.25 * loss_pred.float() + 0.08 * loss_sig + 0.15 * loss_sadl
                elif arm == "D":
                    loss = 1.50 * loss_n2n.float() + 0.25 * loss_pred.float() + 0.08 * loss_sig + 0.15 * loss_sadl
                else:  # E
                    loss = 1.50 * loss_n2n.float() + 0.08 * loss_sig + 0.15 * loss_sadl
            elif arm == "F":
                loss = 1.50 * loss_n2n.float() + 0.25 * loss_pred.float()

            scale_before = scaler.get_scale()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)

            # Single fused GPU norm without per-tensor .item() stalls (zero math change!)
            bb_grads = [p.grad.detach() for p in trunk_params if p.grad is not None]
            bb_gnorm_t = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(bb_grads))) if bb_grads else torch.zeros((), device=device)
            total_gnorm_t = torch.nn.utils.clip_grad_norm_(opt_params, 2.0)

            scaler.step(opt)
            scaler.update()
            scale_after = scaler.get_scale()

            ep_exec += 1
            if scale_after < scale_before:
                ep_amp_skip += 1
            else:
                ep_opt_upd += 1
                totals["effective_samples_seen"] += bs
                sum_bb_gnorm_t += torch.where(torch.isfinite(bb_gnorm_t), bb_gnorm_t.double(), torch.zeros((), device=device, dtype=torch.float64))
                clip_cnt_t += (torch.isfinite(total_gnorm_t) & (total_gnorm_t > 2.0)).long()

            if loss_n2n is not None:
                sum_n2n_t += loss_n2n.detach().double()
            if loss_pred is not None:
                sum_pred_t += loss_pred.detach().double()
            if loss_sig is not None:
                sum_sig_t += loss_sig.detach().double()
            if loss_sadl is not None:
                sum_sadl_t += loss_sadl.detach().double()
            sum_tot_t += loss.detach().double()

        sum_n2n = float(sum_n2n_t.item())
        sum_pred = float(sum_pred_t.item())
        sum_sig = float(sum_sig_t.item())
        sum_sadl = float(sum_sadl_t.item())
        sum_tot = float(sum_tot_t.item())
        sum_bb_gnorm = float(sum_bb_gnorm_t.item())
        clip_cnt = int(clip_cnt_t.item())

        sched.step()
        totals["planned_batches"] += ep_planned
        totals["executed_batches"] += ep_exec
        totals["optimizer_updates"] += ep_opt_upd
        totals["amp_overflow_skips"] += ep_amp_skip

        ep_rec = {
            "epoch": ep,
            "lr": float(opt.param_groups[0]["lr"]),
            "loss_total": sum_tot / n_batches,
            "loss_n2n": sum_n2n / n_batches,
            "loss_pred": sum_pred / n_batches,
            "loss_sigreg": sum_sig / n_batches,
            "loss_sadl": sum_sadl / n_batches,
            "mean_backbone_grad_norm": sum_bb_gnorm / max(ep_opt_upd, 1),
            "grad_clip_rate": clip_cnt / max(ep_opt_upd, 1),
            "planned_batches": ep_planned,
            "executed_batches": ep_exec,
            "optimizer_updates": ep_opt_upd,
            "amp_overflow_skips": ep_amp_skip,
            "perm_sha256": perm_sha,
            "mask_trace_sha256": mask_hasher.hexdigest(),
            "aug_trace_sha256": aug_hasher.hexdigest(),
            "epoch_time_s": round(time.time() - ep_t0, 2),
        }
        ep_rec.update(view_stats=views.stats.tolist(),view_sha=views.digest.hexdigest(),full_aug_sha=sha256_array(torch.cat(views.params).cpu().numpy()))
        assert np.isfinite(ep_rec["loss_total"]) and ep_amp_skip<=n_batches*.05
        epoch_logs.append(ep_rec)

        if arm == "D" and ep in (1, 5, 10, 20):
            gc_diag = run_gradient_conflict_diagnostic(
                model, n2n_head, sigreg, sadl, *diag_pack, seed=pretrain_seed, device=device
            )
            grad_conflict_logs[f"ep_{ep}"] = gc_diag

        if ep in (1, 5, 10, 15, epochs):
            print(
                f"  [Arm={arm} s={pretrain_seed} Ep {ep:2d}/{epochs}] tot={ep_rec['loss_total']:.4f} "
                f"n2n={ep_rec['loss_n2n']:.4f} pred={ep_rec['loss_pred']:.4f} sig={ep_rec['loss_sigreg']:.4f} "
                f"sadl={ep_rec['loss_sadl']:.4f} | bbg={ep_rec['mean_backbone_grad_norm']:.2f} "
                f"clip={ep_rec['grad_clip_rate']*100:.1f}% amp_skip={ep_amp_skip} ({time.time()-t0:.1f}s)",
                flush=True,
            )

    # Post-training strict frozen-module assertion!
    for a, sd_b in frozen_before.items():
        sd_a = getattr(model, a).state_dict()
        for k, v in sd_b.items():
            assert torch.equal(v.cpu(), sd_a[k].cpu()), f"POST-TRAIN ISOLATION FAIL: Arm {arm} mutated frozen {a}.{k}!"
    if n2n_before is not None:
        for k, v in n2n_before.items():
            assert torch.equal(v.cpu(), n2n_head.state_dict()[k].cpu()), f"POST-TRAIN ISOLATION FAIL: Arm {arm} mutated frozen n2n_head.{k}!"

    elapsed_s = round(time.time() - t0, 2)
    peak_vram_mb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2) if device.type == "cuda" else 0.0

    # Save checkpoints & results
    arm=name
    ckpt_dir = REV3_ROOT / "checkpoints" / "pretrain"
    res_dir = REV3_ROOT / "results" / "pretrain"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    model_sd_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    n2n_sd_cpu = {k: v.detach().cpu().clone() for k, v in n2n_head.state_dict().items()} if use_n2n_head else None
    final_comp_sha = {
        "shared_backbone_trunk": sha256_state_subset(model_sd_cpu, TRUNK_ATTRS),
        "jepa_projector": sha256_state_subset(model_sd_cpu, PROJ_ATTRS),
        "jepa_predictor": sha256_state_subset(model_sd_cpu, PRED_ATTRS),
        "deploy_decoder_head": sha256_state_subset(model_sd_cpu, DECODER_ATTRS),
        "n2n_head": sha256_full_state(n2n_sd_cpu) if n2n_sd_cpu is not None else "N/A_not_trained",
    }

    ckpt_path = ckpt_dir / f"pretrain_{arm}_seed{pretrain_seed}{sfx}.pt"
    torch.save(
        {
            "arm": arm,
            "pretrain_seed": pretrain_seed,
            "tag": tag,
            "state_dict": model_sd_cpu,
            "n2n_head_state_dict": n2n_sd_cpu,
            "init_snapshot_path": str(snap_path),
            "init_component_sha256": init_comp_sha,
            "final_component_sha256": final_comp_sha,
        },
        str(ckpt_path),
    )
    ckpt_sha = sha256_file(ckpt_path)

    log_payload = {
        "arm": arm,
        "pretrain_seed": pretrain_seed,
        "tag": tag,
        "zero_mat_access_process_isolated": True,
        "unlabeled_bin_path": str(UNLABELED_BIN),
        "unlabeled_bin_sha256": unlab_sha,
        "init_snapshot_path": str(snap_path),
        "init_snapshot_sha256": sha256_file(snap_path),
        "init_component_sha256": init_comp_sha,
        "final_component_sha256": final_comp_sha,
        "checkpoint_path": str(ckpt_path),
        "checkpoint_sha256": ckpt_sha,
        "rng_seeds": {
            "g_perm": pretrain_seed + 101,
            "g_mask": pretrain_seed + 202,
            "g_aug": pretrain_seed + 303,
            "g_sigreg": pretrain_seed + 404,
        },
        "hyperparams": {
            "epochs": epochs,
            "batch_size": bs,
            "lr": 2.2e-3,
            "weight_decay": 1e-4,
            "cosine_eta_min": 5e-5,
            "grad_clip_norm": 2.0,
            "amp_fp16": True,
        },
        "compute_accounting": {
            **totals,
            "elapsed_gpu_time_s": elapsed_s,
            "peak_vram_mb": peak_vram_mb,
            "active_trainable_params": n_active_params,
            "backbone_forwards_per_batch_avg": bb_fwds_avg,
            "parameter_breakdown": p_breakdown,
            "frozen_modules_zero_drift_verified": True,
        },
        "first_batches_trace": first_batches_trace,
        "epoch_logs": epoch_logs,
        "gradient_conflict_diagnostics": grad_conflict_logs if arm == "D" else None,
    }
    log_path = res_dir / f"pretrain_{arm}_seed{pretrain_seed}{sfx}.json"
    log_path.write_text(json.dumps(log_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    del unlab_mm, model, n2n_head
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print(
        f"REV3_PRETRAIN_DONE arm={arm} seed={pretrain_seed}{sfx} upd={totals['optimizer_updates']}/{totals['planned_batches']} "
        f"amp_skip={totals['amp_overflow_skips']} time={elapsed_s}s vram={peak_vram_mb:.1f}MB sha={ckpt_sha[:12]}",
        flush=True,
    )
    return log_payload


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices="BXfull PXfull IXfull MXfull B8k B40k B8k20 B40k20".split())
    ap.add_argument("--seed", required=True, type=int)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--tag", type=str, default="")
    args = ap.parse_args()
    pretrain_arm(args.arm, args.seed, epochs=args.epochs, bs=args.bs, tag=args.tag)


if __name__ == "__main__":
    main()
