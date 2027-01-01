r"""
rev3_common.py —— V2 Rev3 共享纯 PyTorch 核心模块（严禁导入 scipy.io 或接触任何标注 MAT 文件！）
保证预训练进程与标注数据集在进程与导入层面彻底物理隔离。
"""
from __future__ import annotations

import copy
import hashlib
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REV3_ROOT = Path(__file__).resolve().parent.parent
CLEAN_ROOT = Path(r"D:\otfs_jepa_hsr_clean")
V2_EXP_ROOT = Path(r"D:\otfs_jepa_v2_exp")
REV1_ROOT = Path(r"D:\otfs_jepa_v2_rev1")
REV2_ROOT = Path(r"D:\otfs_jepa_v2_rev2")

sys.path.insert(0, str(CLEAN_ROOT / "src" / "models"))
from models import EVADenoiseJEPAModel, SADLLoss, set_seed  # noqa: E402

TRUNK_ATTRS = ("stem", "b0", "b1", "b2", "comp", "fc_h")
PROJ_ATTRS = ("p1", "bn1", "p2", "bn2")
PRED_ATTRS = ("jepa_pred",)
DECODER_ATTRS = ("h_to_local", "dec1", "dec2", "gate_lin")

UNLABELED_BIN = V2_EXP_ROOT / "data" / "unlabeled_hsr_320k_xnoisy.bin"
UNLABELED_BIN_EXPECTED_SHA256 = "8cabfc99ab98d1b8fa79f26b6f701c57b7132d6fd9ec5bb966b85a36ce4e6f87"

REV1_IFACE_DIR = REV1_ROOT / "checkpoints" / "de_jepa_interface"
REV1_IFACE_EXPECTED_SHA256 = {
    "pretrain_stream_manifest_seed53000.json": "d9391b8fb3f268459ae77994514c0985c97d733065c5d96d337f17a89e42667e",
    "init_backbone_and_n2n_seed53000.pt": "0d8d44c34120feeeb97fad33e808f33c59b9b39d73bc366d34bbaf4f9cc8e851",
    "pretrained_full_v2_seed53000.pt": "fa2becfe8392c1ec6aa379d6b3b851dc6a8eb8a7bee42e4ff3543b8a10c7a7fc",
    "pretrained_n2n_head_seed53000.pt": "1dd9bff1ab4d8961111182db816a115e10dfbc630e72de4cfdc198153aabe5d5",
    "pre_finetune_decoder_head_seed53000.pt": "115853dcb11a17c1139eec2067a3e315a960b14d9a88f2dee0966960f1993644",
}

FROZEN_REPOS_EXPECTED = {
    "hsr_clean": (CLEAN_ROOT, "49aa9b3f07e6ff85c737f8e1d64aad95c3be0f53"),
    "v2_exp": (V2_EXP_ROOT, "b62415240d3603136977510297e0710e12ddf88b"),
    "v2_rev1": (REV1_ROOT, "5c9591bc473b1996052d574a7f6c604ffdbaa927"),
    "v2_rev2": (REV2_ROOT, "09fdccd0fb53a6216a73d95137a6affd5fc6696b"),
}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_array(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def sha256_state_subset(sd: dict[str, torch.Tensor], prefixes: tuple[str, ...]) -> str:
    h = hashlib.sha256()
    keys = sorted(k for k in sd.keys() if k.startswith(tuple(f"{p}." for p in prefixes)))
    for k in keys:
        t = sd[k].detach().cpu().contiguous()
        h.update(k.encode("utf-8"))
        h.update(str(tuple(t.shape)).encode("utf-8"))
        h.update(str(t.dtype).encode("utf-8"))
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def sha256_full_state(sd: dict[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for k in sorted(sd.keys()):
        t = sd[k].detach().cpu().contiguous()
        h.update(k.encode("utf-8"))
        h.update(str(tuple(t.shape)).encode("utf-8"))
        h.update(str(t.dtype).encode("utf-8"))
        h.update(t.numpy().tobytes())
    return h.hexdigest()


class SIGRegLossSeeded(nn.Module):
    """Exact mirror of Rev1 SIGRegLossSeeded driven by dedicated Generator g_sigreg."""

    def __init__(self, n_slices: int = 512, n_knots: int = 17, t_max: float = 4.0):
        super().__init__()
        self.n_slices = n_slices
        t_grid = torch.linspace(-t_max, t_max, n_knots)
        dt = (2.0 * t_max) / (n_knots - 1)
        w = torch.ones(n_knots) * dt
        w[0] *= 0.5
        w[-1] *= 0.5
        phi_star = torch.exp(-0.5 * t_grid * t_grid)
        self.register_buffer("t_grid", t_grid)
        self.register_buffer("phi_star", phi_star)
        self.register_buffer("w_ep", w * phi_star)

    def forward(self, z: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
        _, D = z.shape
        zf = z.float()
        dirs = torch.randn((D, self.n_slices), generator=gen, device=z.device, dtype=torch.float32)
        dirs = F.normalize(dirs, dim=0)
        proj = zf @ dirs
        ang = proj.unsqueeze(-1) * self.t_grid.view(1, 1, -1)
        ecf_re = torch.cos(ang).mean(dim=0)
        ecf_im = torch.sin(ang).mean(dim=0)
        diff2 = (ecf_re - self.phi_star.view(1, -1)).pow(2) + ecf_im.pow(2)
        return (diff2 * self.w_ep.view(1, -1)).sum(dim=-1).mean()


class CrossFrameN2NHead(nn.Module):
    def __init__(self, ch: int = 64, d_h: int = 128):
        super().__init__()
        self.h_proj = nn.Linear(d_h, 32)
        self.c1 = nn.Conv1d(ch + 32, 64, kernel_size=1)
        self.c2 = nn.Conv1d(64, 2, kernel_size=1)

    def forward(self, f_slot: torch.Tensor, h_ctx: torch.Tensor) -> torch.Tensor:
        h_loc = F.gelu(self.h_proj(h_ctx)).unsqueeze(-1).expand(-1, -1, f_slot.shape[-1])
        return self.c2(F.gelu(self.c1(torch.cat([f_slot, h_loc], dim=1))))


def phys_augment_gen(
    x_n: torch.Tensor,
    gen: torch.Generator,
    x_c: torch.Tensor | None = None,
    use_phys_equiv: bool = True,
    dk_max: float = 0.20,
    return_params: bool = False, tracker=None, augstyle="full",
):
    """Exact mirror of Rev1 unitary physical augmentation driven exclusively by `gen`."""
    B = x_n.shape[0]
    dev = x_n.device
    xn = x_n.clone()
    xc = x_c.clone() if x_c is not None else None

    conj_mask = None
    if use_phys_equiv:
        conj_mask = (torch.rand((B,), generator=gen, device=dev) < 0.5).view(B, 1, 1)
        if augstyle in ("shift","phase","none"):conj_mask.zero_()
        xn[:, 1] = torch.where(conj_mask, -xn[:, 1], xn[:, 1])
        if xc is not None:
            xc[:, 1] = torch.where(conj_mask, -xc[:, 1], xc[:, 1])

    alpha = (torch.rand((B,), generator=gen, device=dev) * 2.0 - 1.0) * math.pi
    dk = None
    if use_phys_equiv:
        dk = (torch.rand((B,), generator=gen, device=dev) * 2.0 - 1.0) * dk_max
        if augstyle in ("phase","conj","none"):dk.zero_()
        if augstyle=="none":alpha.zero_()
        tau = torch.arange(5, device=dev, dtype=torch.float32).view(1, 5, 1)
        ns = torch.arange(16, device=dev, dtype=torch.float32).view(1, 1, 16)
        phase = alpha.view(B, 1, 1) + (2.0 * math.pi) * dk.view(B, 1, 1) * (ns / 16.0 + tau * (1027.0 / 1024.0))
    else:
        phase = alpha.view(B, 1, 1)

    ca, sa = torch.cos(phase), torch.sin(phase)
    if tracker is not None:
        tracker.transform=(ca,sa,conj_mask)
        tracker.params.append(torch.stack((alpha,dk,conj_mask.flatten().float()),1))
    rn, in_ = xn[:, 0].clone(), xn[:, 1].clone()
    xn[:, 0] = rn * ca - in_ * sa
    xn[:, 1] = rn * sa + in_ * ca

    if xc is not None:
        rc, ic = xc[:, 0].clone(), xc[:, 1].clone()
        xc[:, 0] = rc * ca - ic * sa
        xc[:, 1] = rc * sa + ic * ca

    if return_params:
        pdict = {
            "conj_first8": [int(v) for v in conj_mask[:8, 0, 0].cpu().tolist()] if conj_mask is not None else [],
            "alpha_first8": [round(float(v), 6) for v in alpha[:8].cpu().tolist()],
            "dk_first8": [round(float(v), 6) for v in dk[:8].cpu().tolist()] if dk is not None else [],
        }
        return (xn, xc, pdict) if x_c is not None else (xn, pdict)
    return (xn, xc) if x_c is not None else xn


class PureN2NBackboneWrapper(nn.Module):
    """
    Arm B strictly isolated trunk forward:
      - Runs ONLY (stem, b0, b1, b2, comp, fc_h) -> (f, h).
      - COMPLETELY BYPASSES projector (p1/bn1/p2/bn2), jepa_pred, target view, SIGReg, SADL, and BN updates!
    """

    def __init__(self, base_model: EVADenoiseJEPAModel):
        super().__init__()
        self.base = base_model
        for attr in PROJ_ATTRS + PRED_ATTRS + DECODER_ATTRS:
            if hasattr(self.base, attr):
                mod = getattr(self.base, attr)
                mod.eval()
                for p in mod.parameters():
                    p.requires_grad_(False)

    def set_trunk_train(self, mode: bool = True):
        for attr in TRUNK_ATTRS:
            getattr(self.base, attr).train(mode)
        for attr in PROJ_ATTRS + PRED_ATTRS + DECODER_ATTRS:
            if hasattr(self.base, attr):
                getattr(self.base, attr).eval()

    def trunk_parameters(self) -> list[nn.Parameter]:
        params: list[nn.Parameter] = []
        for attr in TRUNK_ATTRS:
            params.extend(list(getattr(self.base, attr).parameters()))
        return params

    def forward_fh(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        f = F.gelu(self.base.stem(x))
        f = self.base.b0(f)
        f = self.base.b1(f)
        f = self.base.b2(f)
        c = F.gelu(self.base.comp(f)).flatten(1)
        h = self.base.fc_h(c)
        return f, h


def get_module_params(model: EVADenoiseJEPAModel, attrs: tuple[str, ...]) -> list[nn.Parameter]:
    params: list[nn.Parameter] = []
    for a in attrs:
        if hasattr(model, a):
            params.extend(list(getattr(model, a).parameters()))
    return params


def freeze_attrs(model: EVADenoiseJEPAModel, attrs: tuple[str, ...]):
    for a in attrs:
        if hasattr(model, a):
            mod = getattr(model, a)
            mod.eval()
            for p in mod.parameters():
                p.requires_grad_(False)


def set_arm_train_modes(model: EVADenoiseJEPAModel, active_attrs: tuple[str, ...], frozen_attrs: tuple[str, ...]):
    for a in active_attrs:
        if hasattr(model, a):
            getattr(model, a).train(True)
    for a in frozen_attrs:
        if hasattr(model, a):
            getattr(model, a).eval()


def compute_param_breakdown(model: EVADenoiseJEPAModel, n2n_head: CrossFrameN2NHead) -> dict[str, int]:
    n_trunk = sum(p.numel() for p in get_module_params(model, TRUNK_ATTRS))
    n_proj = sum(p.numel() for p in get_module_params(model, PROJ_ATTRS))
    n_pred = sum(p.numel() for p in get_module_params(model, PRED_ATTRS))
    n_dec = sum(p.numel() for p in get_module_params(model, DECODER_ATTRS))
    n_n2n = sum(p.numel() for p in n2n_head.parameters())
    n_full_ckpt = sum(p.numel() for p in model.parameters())
    return {
        "shared_backbone_trunk": n_trunk,
        "jepa_projector": n_proj,
        "jepa_predictor": n_pred,
        "jepa_projector_plus_predictor": n_proj + n_pred,
        "n2n_pretrain_head": n_n2n,
        "deploy_decoder_head": n_dec,
        "full_evadenoisejepa_checkpoint_params": n_full_ckpt,
        "deploy_online_active_params_all_arms": n_trunk + n_dec,
        "pretrain_active_params_B": n_trunk + n_n2n,
        "pretrain_active_params_C": n_trunk + n_proj + n_pred,
        "pretrain_active_params_D": n_trunk + n_proj + n_pred + n_n2n,
        "pretrain_active_params_E": n_trunk + n_proj + n_n2n,
        "pretrain_active_params_F": n_trunk + n_proj + n_pred + n_n2n,
    }


def ensure_shared_init_snapshot(pretrain_seed: int) -> tuple[Path, dict]:
    """
    Guarantees ONE canonical initialization snapshot per pretrain_seed:
      - seed == 53000: verifies SHA-256 of frozen Rev1 init_backbone_and_n2n_seed53000.pt and mirrors it bit-for-bit!
      - seed != 53000: creates once via set_seed(pretrain_seed), saves to checkpoints/init_snaps/init_seed{seed}.pt.
    """
    snap_dir = REV3_ROOT / "checkpoints" / "init_snaps"
    snap_dir.mkdir(parents=True, exist_ok=True)
    snap_path = snap_dir / f"init_seed{pretrain_seed}.pt"

    if snap_path.is_file():
        snap = torch.load(str(snap_path), map_location="cpu", weights_only=False)
        return snap_path, snap

    if pretrain_seed == 53000:
        rev1_p = REV1_IFACE_DIR / "init_backbone_and_n2n_seed53000.pt"
        act_sha = sha256_file(rev1_p)
        exp_sha = REV1_IFACE_EXPECTED_SHA256["init_backbone_and_n2n_seed53000.pt"]
        if act_sha != exp_sha:
            raise RuntimeError(f"Rev1 init snapshot SHA mismatch! expected={exp_sha} actual={act_sha}")
        src = torch.load(str(rev1_p), map_location="cpu", weights_only=False)
        model_sd = {k: v.detach().cpu().clone() for k, v in src["model_init_state"].items()}
        n2n_sd = {k: v.detach().cpu().clone() for k, v in src["n2n_head_init_state"].items()}
        source_desc = f"mirrored_from_rev1_verified:{act_sha}"
    else:
        set_seed(pretrain_seed)
        m = EVADenoiseJEPAModel(mode="lejepa_sadl_2d")
        h = CrossFrameN2NHead(ch=64, d_h=128)
        model_sd = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
        n2n_sd = {k: v.detach().cpu().clone() for k, v in h.state_dict().items()}
        source_desc = f"fresh_canonical_seed_{pretrain_seed}"

    component_sha256 = {
        "shared_backbone_trunk": sha256_state_subset(model_sd, TRUNK_ATTRS),
        "jepa_projector": sha256_state_subset(model_sd, PROJ_ATTRS),
        "jepa_predictor": sha256_state_subset(model_sd, PRED_ATTRS),
        "deploy_decoder_head": sha256_state_subset(model_sd, DECODER_ATTRS),
        "n2n_head": sha256_full_state(n2n_sd),
    }
    snap = {
        "pretrain_seed": pretrain_seed,
        "source": source_desc,
        "model_init_state": model_sd,
        "n2n_head_init_state": n2n_sd,
        "component_sha256": component_sha256,
    }
    torch.save(snap, str(snap_path))
    return snap_path, snap


def effective_rank_and_spectrum(H_np: np.ndarray) -> dict:
    """
    Unified Section 12.2 representation collapse diagnostics on shared h (N x D):
      p_i = s_i^2 / sum(s_i^2), rank_eff = exp(-sum(p_i * log(p_i)))
      plus per-dim std, top-1/5/10/20 eigenvalue energy shares, singular values, mean pairwise cosine.
    """
    H = np.asarray(H_np, dtype=np.float64)
    H_c = H - H.mean(axis=0, keepdims=True)
    _, s, _ = np.linalg.svd(H_c, full_matrices=False)
    eig = s ** 2
    tot = float(np.sum(eig)) + 1e-18
    p = eig / tot
    p_pos = p[p > 1e-18]
    rank_eff = float(np.exp(-np.sum(p_pos * np.log(p_pos))))
    dim_std = H.std(axis=0)

    # Pairwise cosine on deterministic subsample of up to 1024 samples
    rng = np.random.default_rng(20263001)
    n_sub = min(1024, len(H))
    idx = rng.choice(len(H), size=n_sub, replace=False) if len(H) > n_sub else np.arange(len(H))
    Hs = H[idx]
    norms = np.linalg.norm(Hs, axis=1, keepdims=True) + 1e-12
    Hn = Hs / norms
    C = Hn @ Hn.T
    iu = np.triu_indices(n_sub, k=1)
    mean_cos = float(np.mean(C[iu])) if len(iu[0]) > 0 else 0.0
    mean_abs_cos = float(np.mean(np.abs(C[iu]))) if len(iu[0]) > 0 else 0.0

    return {
        "n_samples": int(len(H)),
        "dim": int(H.shape[1]),
        "rank_eff": rank_eff,
        "dim_std_mean": float(dim_std.mean()),
        "dim_std_min": float(dim_std.min()),
        "dim_std_max": float(dim_std.max()),
        "dim_std_lt_1e3_cnt": int(np.sum(dim_std < 1e-3)),
        "top1_eig_share": float(p[0]),
        "top5_eig_share": float(p[:5].sum()),
        "top10_eig_share": float(p[:10].sum()),
        "top20_eig_share": float(p[:20].sum()),
        "mean_pairwise_cosine": mean_cos,
        "mean_abs_pairwise_cosine": mean_abs_cos,
        "top32_singular_values": [round(float(v), 6) for v in s[:32].tolist()],
    }
