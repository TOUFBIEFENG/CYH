"""五帧精修骨干、损失函数与离线研究所用的辅助函数。"""
import os
import copy
import json
import math
import time
import random
import numpy as np
import scipy.io as sio
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

def compute_effective_rank(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """计算批量表征 x [B, D] 中心化后的香农熵有效秩 exp(H(p_i)) ∈ [1, min(B, D)]"""
    xc = x.float() - x.float().mean(dim=0, keepdim=True)
    # 使用奇异值平方（协方差特征值）计算谱熵，稳定且可微
    s = torch.linalg.svdvals(xc)
    p = (s * s)
    p_sum = p.sum()
    if p_sum <= eps:
        return torch.tensor(1.0, device=x.device)
    p = p / p_sum
    ent = -(p * torch.log(p.clamp_min(1e-12))).sum()
    return torch.exp(ent)


class SIGRegLoss(nn.Module):
    """
    LeJEPA (2025.11) Sketched Isotropic Gaussian Regularization:
    基于 Cramér-Wold 定理在 M 个随机 1D 单位球面投影上用 Epps-Pulley 统计量对齐 N(0, I)。
    """
    def __init__(self, n_slices: int = 512, n_knots: int = 17, t_max: float = 4.0):
        super().__init__()
        self.n_slices = n_slices
        t_grid = torch.linspace(-t_max, t_max, n_knots)
        # 梯形积分权重 * 高斯衰减核
        dt = (2.0 * t_max) / (n_knots - 1)
        w = torch.ones(n_knots) * dt
        w[0] *= 0.5
        w[-1] *= 0.5
        phi_star = torch.exp(-0.5 * t_grid * t_grid)
        w_ep = w * phi_star  # Epps-Pulley 经典高斯权函数
        self.register_buffer("t_grid", t_grid)
        self.register_buffer("phi_star", phi_star)
        self.register_buffer("w_ep", w_ep)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        # z: [B, D]
        B, D = z.shape
        zf = z.float()
        # 采样 M 条随机单位投影方向 a_m ∈ S^{D-1}
        dirs = torch.randn(D, self.n_slices, device=z.device, dtype=torch.float32)
        dirs = F.normalize(dirs, dim=0)
        proj = zf @ dirs  # [B, M]
        # 计算经验特征函数 E[exp(i * t * proj)]，形状 [M, K]
        ang = proj.unsqueeze(-1) * self.t_grid.view(1, 1, -1)  # [B, M, K]
        ecf_re = torch.cos(ang).mean(dim=0)  # [M, K]
        ecf_im = torch.sin(ang).mean(dim=0)  # [M, K]
        diff2 = (ecf_re - self.phi_star.view(1, -1)).pow(2) + ecf_im.pow(2)
        return (diff2 * self.w_ep.view(1, -1)).sum(dim=-1).mean()


# =============================================================================
# 3. 孙俊涵 SADL（供需几何单侧反坍缩损失，arXiv:2611.21596, 2026）
# =============================================================================
class SADLLoss(nn.Module):
    """
    Supply And Demand Loss (SADL):
      诊断并消除“带归一化 Projector 掩盖 Encoder 内部公共成分坍缩”的几何盲区。
      - Demand q = q(sg(Z)): 出口特征有效秩需求；
      - Supply k = min(k_exc, k_tr):
          * k_exc: Encoder 特征 H 的样本差异激励能力 = var_ratio(H) * eff_rank(H)
          * k_tr : H 到 sg(Z) 的正则化典型相关 (Regularized CCA) 线性传输有效维数
      - 条件激活: 仅当 k < margin * q 时激活编码器单侧供给惩罚，零额外可训练参数。
    """
    def __init__(self, cca_reg: float = 1e-2, margin: float = 0.90):
        super().__init__()
        self.cca_reg = cca_reg
        self.margin = margin

    @staticmethod
    def _reg_cca_transmission(h_c: torch.Tensor, z_c: torch.Tensor, reg: float) -> torch.Tensor:
        """计算中心化 H 与 sg(Z) 之间的正则化典型相关系数平方和（线性传输有效维度 k_tr）"""
        B = h_c.shape[0]
        denom = max(B - 1, 1)
        S_hh = (h_c.T @ h_c) / denom + reg * torch.eye(h_c.shape[1], device=h_c.device)
        S_zz = (z_c.T @ z_c) / denom + reg * torch.eye(z_c.shape[1], device=z_c.device)
        S_hz = (h_c.T @ z_c) / denom
        # 对称白化 S_hh^{-1/2} S_hz S_zz^{-1/2}
        eh, uh = torch.linalg.eigh(S_hh)
        ez, uz = torch.linalg.eigh(S_zz)
        inv_sh = uh @ torch.diag(eh.clamp_min(1e-6).rsqrt()) @ uh.T
        inv_sz = uz @ torch.diag(ez.clamp_min(1e-6).rsqrt()) @ uz.T
        M_cca = inv_sh @ S_hz @ inv_sz
        svals = torch.linalg.svdvals(M_cca).clamp(0.0, 1.0)
        return (svals * svals).sum()

    def forward(self, h: torch.Tensor, z: torch.Tensor):
        hf = h.float()
        zf_det = z.detach().float()
        B, Dh = hf.shape

        h_mean = hf.mean(dim=0, keepdim=True)
        h_c = hf - h_mean
        z_c = zf_det - zf_det.mean(dim=0, keepdim=True)

        with torch.no_grad():
            q_dem = compute_effective_rank(zf_det)
            # 样本差异占编码器总能量的比例（论文核心发现：初始化/坍缩期共同均值可占 99%+）
            var_e = (h_c * h_c).sum()
            tot_e = (hf * hf).sum().clamp_min(1e-8)
            var_ratio = var_e / tot_e
            rank_h = compute_effective_rank(hf)
            k_exc = var_ratio * rank_h
            k_tr = self._reg_cca_transmission(h_c.detach(), z_c, self.cca_reg)
            k_sup = torch.minimum(k_exc, k_tr)
            active = (k_sup < self.margin * q_dem)

        if active:
            # 单侧供给惩罚：强制拉开编码器样本差异能量比 + 防各维方差坍缩 + 去冗余协方差
            var_e_grad = (h_c * h_c).sum()
            tot_e_grad = (hf * hf).sum().clamp_min(1e-8)
            mean_dom_pen = F.relu(0.75 - var_e_grad / tot_e_grad)

            std_h = torch.sqrt(h_c.var(dim=0, unbiased=False) + 1e-4)
            std_pen = F.relu(1.0 - std_h).mean()

            cov_h = (h_c.T @ h_c) / max(B - 1, 1)
            diag_mask = ~torch.eye(Dh, device=hf.device, dtype=torch.bool)
            cov_pen = cov_h[diag_mask].pow(2).mean()

            # 按供需缺口比例自适应缩放（无需手工调多个敏感权重）
            gap = ((self.margin * q_dem - k_sup) / q_dem.clamp_min(1.0)).clamp(0.1, 1.0)
            loss_s = gap * (2.0 * mean_dom_pen + std_pen + 0.25 * cov_pen)
        else:
            loss_s = hf.sum() * 0.0

        metrics = {
            "q_dem": float(q_dem.item()),
            "k_exc": float(k_exc.item()),
            "k_tr": float(k_tr.item()),
            "k_sup": float(k_sup.item()),
            "var_ratio": float(var_ratio.item()),
            "rank_h": float(rank_h.item()),
            "sadl_active": 1.0 if bool(active.item()) else 0.0,
        }
        return loss_s, metrics


class VICRegLoss(nn.Module):
    """用于旧版 EMA-JEPA 消融对照的经典 VICReg 损失"""
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        zf = z.float()
        B, D = zf.shape
        zc = zf - zf.mean(dim=0, keepdim=True)
        std = torch.sqrt(zc.var(dim=0, unbiased=False) + 1e-4)
        var_loss = F.relu(1.0 - std).mean()
        cov = (zc.T @ zc) / max(B - 1, 1)
        off = ~torch.eye(D, device=z.device, dtype=torch.bool)
        cov_loss = cov[off].pow(2).mean()
        return var_loss + 0.04 * cov_loss


# =============================================================================
# 4. 轻量无线编码器 E_θ + 含归一化投影器 P_φ + 因果 INTACT 四槽分布动作律
# =============================================================================
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class ResConv2DBlock(nn.Module):
    def __init__(self, ch: int = 64):
        super().__init__()
        self.c1 = nn.Conv2d(ch, ch, kernel_size=3, padding=1)
        self.g1 = nn.GroupNorm(8, ch)
        self.c2 = nn.Conv2d(ch, ch, kernel_size=3, padding=1)
        self.g2 = nn.GroupNorm(8, ch)

    def forward(self, x):
        h = F.gelu(self.g1(self.c1(x)))
        h = self.g2(self.c2(h))
        return F.gelu(x + h)


class EVADenoiseJEPAModel(nn.Module):
    """
    2D 时空慢时间相干抗噪引擎（帧维 W=5 × 慢时间维 N=16）：
      mode ∈ {'supervised_2d', 'ema_jepa_2d', 'lejepa_sigreg_2d', 'lejepa_sadl_2d'}
    """
    def __init__(self, mode: str, ch: int = 64, d_h: int = 128, d_z: int = 64):
        super().__init__()
        self.mode = mode
        self.stem = nn.Conv2d(4, ch, kernel_size=3, padding=1)
        self.b0 = ResConv2DBlock(ch)
        self.b1 = ResConv2DBlock(ch)
        self.b2 = ResConv2DBlock(ch)

        # 全局动力学潜表征编码 H [B, d_h]
        self.comp = nn.Conv2d(ch, 16, kernel_size=1)
        self.fc_h = nn.Linear(16 * 5 * 16, d_h)

        # 带 BN 投影器 P_φ: H -> Z（真实检验 SADL 防 l=0 强能量行掩盖弱行坍缩！）
        self.p1 = nn.Linear(d_h, d_h)
        self.bn1 = nn.BatchNorm1d(d_h)
        self.p2 = nn.Linear(d_h, d_z)
        self.bn2 = nn.BatchNorm1d(d_z)

        # 跨帧掩码 JEPA 潜空间预测器：由过去 4 帧 Z_past 预测完整无噪目标 Z_clean
        self.jepa_pred = nn.Sequential(
            nn.Linear(d_z, 128),
            nn.GELU(),
            nn.Linear(128, d_z),
        )

        # 物理门控残差解码头（局部第 5 帧 64×16 特征 + 全局动力学 H 映射 32×16）
        self.h_to_local = nn.Linear(d_h, 32)
        self.dec1 = nn.Conv1d(ch + 32, 64, kernel_size=1)
        self.dec2 = nn.Conv1d(64, 2, kernel_size=1)
        self.gate_lin = nn.Linear(1, 1)  # 噪声自适应门控：低噪自动保真，高噪深度融合

        if mode == "ema_jepa_2d":
            self.ema_copy = copy.deepcopy(nn.ModuleDict({
                "stem": self.stem, "b0": self.b0, "b1": self.b1, "b2": self.b2,
                "comp": self.comp, "fc_h": self.fc_h,
                "p1": self.p1, "bn1": self.bn1, "p2": self.p2, "bn2": self.bn2,
            }))
            for p in self.ema_copy.parameters():
                p.requires_grad = False
        else:
            self.ema_copy = None

    @torch.no_grad()
    def update_ema(self, m: float = 0.99):
        if self.ema_copy is None:
            return
        src = [self.stem, self.b0, self.b1, self.b2, self.comp, self.fc_h, self.p1, self.bn1, self.p2, self.bn2]
        dst = [self.ema_copy[k] for k in ["stem", "b0", "b1", "b2", "comp", "fc_h", "p1", "bn1", "p2", "bn2"]]
        for ms, md in zip(src, dst):
            for ps, pd in zip(ms.parameters(), md.parameters()):
                pd.data.mul_(m).add_(ps.data, alpha=1.0 - m)

    def encode_backbone(self, x: torch.Tensor):
        f = F.gelu(self.stem(x))
        f = self.b0(f)
        f = self.b1(f)
        f = self.b2(f)
        c = F.gelu(self.comp(f)).flatten(1)
        h = self.fc_h(c)
        z = F.gelu(self.bn1(self.p1(h)))
        z = self.bn2(self.p2(z))
        return f, h, z

    @torch.no_grad()
    def encode_ema(self, x: torch.Tensor):
        e = self.ema_copy
        f = F.gelu(e["stem"](x))
        f = e["b0"](f)
        f = e["b1"](f)
        f = e["b2"](f)
        c = F.gelu(e["comp"](f)).flatten(1)
        h = e["fc_h"](c)
        z = F.gelu(e["bn1"](e["p1"](h)))
        z = e["bn2"](e["p2"](z))
        return z

    def decode(self, f: torch.Tensor, h: torch.Tensor, x_in: torch.Tensor) -> torch.Tensor:
        # f: [B, 64, 5, 16] -> 取当前第 5 帧特征 [B, 64, 16]
        f_cur = f[:, :, -1, :]
        h_loc = F.gelu(self.h_to_local(h)).unsqueeze(-1).expand(-1, -1, f_cur.shape[-1])
        cat = torch.cat([f_cur, h_loc], dim=1)               # [B, 96, 16]
        delta = self.dec2(F.gelu(self.dec1(cat)))            # [B, 2, 16]
        lsig = x_in[:, 2:3, -1, 0]                           # [B, 1]
        gate = torch.sigmoid(self.gate_lin(lsig)).unsqueeze(-1)  # [B, 1, 1]
        u_cur = x_in[:, 0:2, -1, :]                          # [B, 2, 16]
        return u_cur + gate * delta

    def forward(self, x: torch.Tensor):
        f, h, z = self.encode_backbone(x)
        u_hat = self.decode(f, h, x)
        return u_hat, h, z


def random_phase_augment(x_n: torch.Tensor, x_c: torch.Tensor):
    """物理精确复相位旋转等变增强：对 5 帧整体乘以随机单位复数 exp(j α)"""
    B = x_n.shape[0]
    alpha = (torch.rand(B, device=x_n.device) * 2.0 - 1.0) * math.pi
    ca = torch.cos(alpha).view(B, 1, 1)
    sa = torch.sin(alpha).view(B, 1, 1)

    xn = x_n.clone()
    xc = x_c.clone()
    rn, in_ = x_n[:, 0], x_n[:, 1]
    xn[:, 0] = rn * ca - in_ * sa
    xn[:, 1] = rn * sa + in_ * ca

    rc, ic = x_c[:, 0], x_c[:, 1]
    xc[:, 0] = rc * ca - ic * sa
    xc[:, 1] = rc * sa + ic * ca
    return xn, xc


def load_stage2_data(mat_path: str):
    raw = sio.loadmat(mat_path, squeeze_me=True, struct_as_record=False)
    splits = {}
    for name in ["train", "val", "test_500", "ood_800"]:
        s = raw[name]
        splits[name] = {
            "X_noisy": np.asarray(s.X_noisy, dtype=np.float32),
            "X_clean": np.asarray(s.X_clean, dtype=np.float32),
            "meta": np.asarray(s.meta, dtype=np.float32),
        }
    return splits


@torch.no_grad()
def evaluate_denoise(model: EVADenoiseJEPAModel, split: dict, device: torch.device, batch_size: int = 512):
    model.eval()
    xn_t = torch.from_numpy(split["X_noisy"])
    xc_np = split["X_clean"][:, :, -1, :]  # [N, 2, 16] 当前帧无噪真值
    meta = split["meta"]

    preds, h_list = [], []
    for i in range(0, len(xn_t), batch_size):
        xb = xn_t[i : i + batch_size].to(device)
        uh, h, _ = model(xb)
        preds.append(uh.cpu().numpy())
        h_list.append(h.cpu())

    pred_np = np.concatenate(preds, axis=0)
    H_all = torch.cat(h_list, dim=0)
    raw_np = split["X_noisy"][:, 0:2, -1, :]

    def calc_nmse(mask):
        e2 = np.sum((pred_np[mask] - xc_np[mask]) ** 2)
        s2 = np.sum(xc_np[mask] ** 2) + 1e-12
        return float(e2 / s2)

    def calc_raw_nmse(mask):
        e2 = np.sum((raw_np[mask] - xc_np[mask]) ** 2)
        s2 = np.sum(xc_np[mask] ** 2) + 1e-12
        return float(e2 / s2)

    all_m = np.ones(len(meta), dtype=bool)
    low_m = meta[:, 1] <= 18.0   # 弱导频/低SNR区 (相当于 +0 dB @ <=18 dB 或 +10 dB @ <=8 dB)
    mid_m = (meta[:, 1] > 18.0) & (meta[:, 1] <= 26.0)
    l0_m = meta[:, 2] < 0.5
    weak_tap_m = (meta[:, 2] >= 0.5) & (meta[:, 2] <= 2.5)   # l=1,2 弱能量多径行（最检验 SADL！）
    empty_m = meta[:, 2] > 2.5                               # l=3 纯噪声空行能量残留

    rank_h = float(compute_effective_rank(H_all).item())
    hc = H_all - H_all.mean(dim=0, keepdim=True)
    var_r = float(((hc * hc).sum() / (H_all * H_all).sum().clamp_min(1e-8)).item())

    return {
        "nmse_all": calc_nmse(all_m),
        "raw_all": calc_raw_nmse(all_m),
        "nmse_low": calc_nmse(low_m),
        "raw_low": calc_raw_nmse(low_m),
        "nmse_mid": calc_nmse(mid_m),
        "nmse_l0": calc_nmse(l0_m),
        "nmse_weak_taps": calc_nmse(weak_tap_m),
        "empty_leak_pow": float(np.mean(pred_np[empty_m] ** 2)),
        "raw_empty_pow": float(np.mean(raw_np[empty_m] ** 2)),
        "rank_h": rank_h,
        "var_ratio_h": var_r,
    }


def export_eva_model_dict(model: EVADenoiseJEPAModel, x_chk: np.ndarray):
    model.eval().cpu()
    with torch.no_grad():
        ref_out, _, _ = model(torch.from_numpy(x_chk))
        ref_np = ref_out.numpy().astype(np.float32)

    def w2d(conv: nn.Conv2d):
        # 统一按 PyTorch 行优先展平为 [C_out, C_in*Kh*Kw] 方便 MATLAB 严格按 (c,kh,kw) 单次 BLAS 矩阵乘
        return conv.weight.detach().numpy().reshape(conv.out_channels, -1).astype(np.float32), conv.bias.detach().numpy().astype(np.float32)

    d = {"mode": model.mode, "ref_out": ref_np}
    d["stem_w"], d["stem_b"] = w2d(model.stem)
    for idx, blk in enumerate([model.b0, model.b1, model.b2]):
        p = f"b{idx}_"
        d[p + "c1_w"], d[p + "c1_b"] = w2d(blk.c1)
        d[p + "g1_w"] = blk.g1.weight.detach().numpy().astype(np.float32)
        d[p + "g1_b"] = blk.g1.bias.detach().numpy().astype(np.float32)
        d[p + "c2_w"], d[p + "c2_b"] = w2d(blk.c2)
        d[p + "g2_w"] = blk.g2.weight.detach().numpy().astype(np.float32)
        d[p + "g2_b"] = blk.g2.bias.detach().numpy().astype(np.float32)

    d["comp_w"], d["comp_b"] = w2d(model.comp)
    d["fch_w"] = model.fc_h.weight.detach().numpy().astype(np.float32)
    d["fch_b"] = model.fc_h.bias.detach().numpy().astype(np.float32)
    d["hloc_w"] = model.h_to_local.weight.detach().numpy().astype(np.float32)
    d["hloc_b"] = model.h_to_local.bias.detach().numpy().astype(np.float32)
    d["dec1_w"] = model.dec1.weight.detach().numpy().squeeze(-1).astype(np.float32)
    d["dec1_b"] = model.dec1.bias.detach().numpy().astype(np.float32)
    d["dec2_w"] = model.dec2.weight.detach().numpy().squeeze(-1).astype(np.float32)
    d["dec2_b"] = model.dec2.bias.detach().numpy().astype(np.float32)
    d["gate_w"] = model.gate_lin.weight.detach().numpy().astype(np.float32)
    d["gate_b"] = model.gate_lin.bias.detach().numpy().astype(np.float32)
    return d


def load_stage3_data(mat_path: str):
    raw = sio.loadmat(mat_path, squeeze_me=True, struct_as_record=False)
    splits = {}
    for name in ["train", "val", "test_600", "test_800"]:
        s = raw[name]
        splits[name] = {
            "X_noisy": np.asarray(s.X_noisy, dtype=np.float32),
            "X_clean": np.asarray(s.X_clean, dtype=np.float32),
            "meta": np.asarray(s.meta, dtype=np.float32),
        }
    return splits


class DeployNewJEPAInfer(torch.nn.Module):
    """精简部署版 2D 新 JEPA 推理引擎（剔除训练期投影器与预测器，与 MATLAB 原生推理 100% 数学等价）"""

    def __init__(self, m: EVADenoiseJEPAModel):
        super().__init__()
        self.stem = m.stem
        self.b0 = m.b0
        self.b1 = m.b1
        self.b2 = m.b2
        self.comp = m.comp
        self.fc_h = m.fc_h
        self.h_to_local = m.h_to_local
        self.dec1 = m.dec1
        self.dec2 = m.dec2
        self.gate_lin = m.gate_lin

    def forward(self, x: torch.Tensor):
        f = F.gelu(self.stem(x))
        f = self.b0(f)
        f = self.b1(f)
        f = self.b2(f)
        c = F.gelu(self.comp(f)).flatten(1)
        h = self.fc_h(c)
        f_cur = f[:, :, -1, :]
        h_loc = F.gelu(self.h_to_local(h)).unsqueeze(-1).expand(-1, -1, f_cur.shape[-1])
        d = F.gelu(self.dec1(torch.cat([f_cur, h_loc], dim=1)))
        delta = self.dec2(d)
        lsig = x[:, 2:3, -1, 0]
        gate = torch.sigmoid(self.gate_lin(lsig)).unsqueeze(-1)
        return x[:, 0:2, -1, :] + gate * delta
