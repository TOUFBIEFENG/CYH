r"""
rev3_gpu_worker.py —— V2 Rev3 严格零通配符、零 TOCTOU、缓存命中再验身份 GPU Worker
严格继承 Rev2 修复并落实 Rev3 第 16 节全部硬要求：
  1) 正式实验严禁使用 'ANY' 通配符绕过任何关键资产（权重 checkpoint、OpenCL 内核）校验！
  2) 每次加载权重或 OpenCL 内核：一次性读取完整磁盘字节 raw = path.read_bytes()，计算 sha256(raw)，
     与调用方传入的 64 位十六进制预期哈希逐字比对，不符立刻抛出异常并非零退出。
  3) PyTorch 权重直接经 io.BytesIO(raw) 反序列化（零 TOCTOU）。
  4) 缓存命中（JEPA_CACHE / OCL_CACHE）后仍执行身份一致性校验：
       - 校验缓存记录的 verified_sha 与传入 expected_sha 一致；
       - 再次核验磁盘文件当前字节哈希未发生篡改（彻底杜绝热缓存掩盖文件变更！）；
       - 将 cache_hit=true/false 及完整路径、字节数、哈希记录至 <workDir>/worker_load_audit.jsonl。
  5) 仅支持 Stage 15 原版固定 MRC（otfs_sparse_mrc_16qam_fused.cl），彻底屏蔽 Rev2 优化检测器。
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import scipy.io as sio
import torch

CLEAN_SRC = Path(r"D:\otfs_jepa_hsr_clean\src")
sys.path.insert(0, str(CLEAN_SRC / "models"))
sys.path.insert(0, str(CLEAN_SRC / "kernels"))

from models import DeployNewJEPAInfer, EVADenoiseJEPAModel  # noqa: E402
from ocl_runtime import CL_MEM_READ_ONLY, CL_MEM_WRITE_ONLY, OCLDeviceContext, list_gpu_devices  # noqa: E402

SHA64_RE = re.compile(r"^[0-9a-fA-F]{64}$")
JEPA_CACHE: dict[str, dict] = {}
MRC_LAST_CL_SHA: dict[str, str] = {}


def sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def validate_strict_sha(expected_sha: str, kind: str) -> str:
    exp = expected_sha.strip().lower()
    if exp == "any" or not SHA64_RE.match(exp):
        raise ValueError(
            f"[REV3 STRICT SHA ABORT] Wildcard/invalid expected_sha rejected for kind={kind}: '{expected_sha}'"
        )
    return exp


def append_audit_jsonl(work_dir: Path, rec: dict):
    with open(work_dir / "worker_load_audit.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def read_and_verify_bytes(path_str: str, expected_sha: str, work_dir: Path, kind: str, cache_hit: bool) -> tuple[bytes, Path, str]:
    exp = validate_strict_sha(expected_sha, kind)
    p = Path(path_str)
    if not p.is_absolute():
        raise ValueError(f"[REV3 STRICT PATH ABORT] Relative path rejected: {path_str}")
    if not p.is_file():
        raise FileNotFoundError(f"[REV3 STRICT PATH ABORT] File not found: {p}")
    raw = p.read_bytes()
    actual = sha256_bytes(raw)
    if actual != exp:
        append_audit_jsonl(work_dir, {
            "utc_epoch": time.time(),
            "kind": kind,
            "abs_path": str(p.resolve()),
            "bytes": len(raw),
            "sha256": actual,
            "expected_sha256": exp,
            "cache_hit": cache_hit,
            "verified_match": False,
        })
        raise RuntimeError(
            f"[REV3 SHA-256 MISMATCH ABORT] kind={kind} path={p} bytes={len(raw)} "
            f"expected={exp} actual={actual}"
        )
    append_audit_jsonl(work_dir, {
        "utc_epoch": time.time(),
        "kind": kind,
        "abs_path": str(p.resolve()),
        "bytes": len(raw),
        "sha256": actual,
        "expected_sha256": exp,
        "cache_hit": cache_hit,
        "verified_match": True,
    })
    return raw, p, actual


def run_stage_jepa(out_dir: str, ckpt_path_str: str, expected_sha: str, dry_verify_only: bool = False):
    assert torch.cuda.is_available(), "CUDA GPU required!"
    device = torch.device("cuda")
    work_dir = Path(out_dir)
    exp = validate_strict_sha(expected_sha, "jepa_ckpt")
    p_key = str(Path(ckpt_path_str).resolve())

    if p_key in JEPA_CACHE:
        entry = JEPA_CACHE[p_key]
        # Section 16: Strict identity consistency check EVEN ON CACHE HIT!
        _, _, actual = read_and_verify_bytes(ckpt_path_str, exp, work_dir, "jepa_ckpt", cache_hit=True)
        if entry["verified_sha"] != actual or entry["verified_sha"] != exp:
            raise RuntimeError(
                f"[REV3 CACHE IDENTITY MISMATCH ABORT] path={p_key} cached={entry['verified_sha']} actual={actual} expected={exp}"
            )
    else:
        raw, _, actual = read_and_verify_bytes(ckpt_path_str, exp, work_dir, "jepa_ckpt", cache_hit=False)
        ckpt = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=False)
        state = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
        full = EVADenoiseJEPAModel(mode="lejepa_sadl_2d")
        full.load_state_dict(state, strict=True)
        full.eval()
        dep = DeployNewJEPAInfer(full).to(device).half().eval()

        static_x = torch.zeros((4, 4, 5, 16), dtype=torch.float16, device=device)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s), torch.no_grad():
            for _ in range(15):
                _ = dep(static_x)
        torch.cuda.current_stream().wait_stream(s)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g), torch.no_grad():
            static_u = dep(static_x)
        JEPA_CACHE[p_key] = {
            "dep": dep,
            "static_x": static_x,
            "static_u": static_u,
            "graph": g,
            "verified_sha": actual,
        }

    if dry_verify_only:
        return

    entry = JEPA_CACHE[p_key]
    static_x, static_u, g = entry["static_x"], entry["static_u"], entry["graph"]

    pk = sio.loadmat(os.path.join(out_dir, "gpu_tx_pack.mat"), squeeze_me=False)
    X_all = np.asarray(pk["X_jepa_all"], dtype=np.float32).reshape(-1, 4, 4, 5, 16)
    n_blk = X_all.shape[0]

    U_r = np.empty((n_blk, 4, 16), dtype=np.float32)
    U_i = np.empty((n_blk, 4, 16), dtype=np.float32)
    X_gpu_all = torch.from_numpy(X_all).to(device=device, dtype=torch.float16)

    torch.cuda.synchronize()
    for k in range(n_blk):
        static_x.copy_(X_gpu_all[k])
        g.replay()
        u_cpu = static_u.float().cpu().numpy()
        U_r[k] = u_cpu[:, 0, :]
        U_i[k] = u_cpu[:, 1, :]
    torch.cuda.synchronize()

    sio.savemat(os.path.join(out_dir, "gpu_jepa_out.mat"), {"U_jepa_gpu_r": U_r, "U_jepa_gpu_i": U_i})


def run_stage_mrc_fixed(out_dir: str, cl_path_str: str, expected_cl_sha: str):
    """Stage 15 Original Fixed MRC ONLY (omega=0.55, 16 iters, strict OpenCL SHA-256 lock)."""
    work_dir = Path(out_dir)
    p_key = str(Path(cl_path_str).resolve())
    cache_hit = p_key in MRC_LAST_CL_SHA
    raw_cl, _, actual_cl_sha = read_and_verify_bytes(cl_path_str, expected_cl_sha, work_dir, "opencl_kernel_fixed_mrc", cache_hit=cache_hit)
    MRC_LAST_CL_SHA[p_key] = actual_cl_sha

    fk = sio.loadmat(os.path.join(out_dir, "gpu_fuse_pack.mat"), squeeze_me=False)
    Y_sub_r = np.asarray(fk["Y_sub_r"], dtype=np.float32).reshape(-1, 1024)
    Y_sub_i = np.asarray(fk["Y_sub_i"], dtype=np.float32).reshape(-1, 1024)
    dpow_all = np.asarray(fk["dpow_all"], dtype=np.float32).reshape(-1, 1024)
    P_paths_all = np.asarray(fk["P_paths_all"], dtype=np.int32).reshape(-1)
    n_blk = Y_sub_r.shape[0]
    l_taps_all = np.asarray(fk["l_taps_all"], dtype=np.int32).reshape(n_blk, -1)
    P_max = l_taps_all.shape[1]
    ph_r_all = np.asarray(fk["ph_r_all"], dtype=np.float32).reshape(n_blk, P_max, 1024)
    ph_i_all = np.asarray(fk["ph_i_all"], dtype=np.float32).reshape(n_blk, P_max, 1024)
    pha_r_all = np.asarray(fk["pha_r_all"], dtype=np.float32).reshape(n_blk, P_max, 1024)
    pha_i_all = np.asarray(fk["pha_i_all"], dtype=np.float32).reshape(n_blk, P_max, 1024)
    didx_0 = np.asarray(fk["didx_0based"], dtype=np.int64).reshape(-1)
    sig2_raw = np.asarray(fk["sig2"], dtype=np.float64).reshape(-1)
    sig2_vec = np.full(n_blk, float(sig2_raw[0]), dtype=np.float64) if len(sig2_raw) == 1 else sig2_raw

    MN = 1024
    bps = 4
    dmask = np.zeros(MN, dtype=np.float32)
    dmask[didx_0] = 1.0
    llr_gather = np.repeat(didx_0, bps) * bps + np.tile(np.arange(bps), len(didx_0))

    gpus = list_gpu_devices()
    nv_gpu = next((g for g in gpus if "NVIDIA" in g["name"].upper() or "RTX" in g["name"].upper()), gpus[0])

    ctx = OCLDeviceContext(nv_gpu, enable_profiling=True)
    prog = ctx.build_program(raw_cl.decode("utf-8"), build_opts="-cl-mad-enable")
    kern = ctx.create_kernel(prog, "otfs_sparse_mrc_16qam_fused")

    b_y = ctx.buf_empty(MN * 8, CL_MEM_READ_ONLY)
    b_dm = ctx.buf_from_numpy(dmask, CL_MEM_READ_ONLY)
    b_idn = ctx.buf_empty(MN * 4, CL_MEM_READ_ONLY)
    b_idp = ctx.buf_empty(MN * 4, CL_MEM_READ_ONLY)
    b_lt = ctx.buf_empty(P_max * 4, CL_MEM_READ_ONLY)
    b_ph = ctx.buf_empty(P_max * MN * 8, CL_MEM_READ_ONLY)
    b_pha = ctx.buf_empty(P_max * MN * 8, CL_MEM_READ_ONLY)
    b_dout = ctx.buf_empty(MN * 8, CL_MEM_WRITE_ONLY)
    b_llr = ctx.buf_empty(bps * MN * 4, CL_MEM_WRITE_ONLY)

    llr_full = np.empty(bps * MN, dtype=np.float32)
    llr_gpu_all = np.empty((n_blk, bps * len(didx_0)), dtype=np.float32)
    y_f2 = np.empty((MN, 2), dtype=np.float32)
    ph_f2 = np.empty((P_max, MN, 2), dtype=np.float32)
    pha_f2 = np.empty((P_max, MN, 2), dtype=np.float32)
    gpu_ms = np.empty(n_blk, dtype=np.float64)
    host_ms = np.empty(n_blk, dtype=np.float64)

    n_iter = 16
    omega = 0.55
    for k in range(n_blk):
        Pf = int(P_paths_all[k])
        s2k = float(sig2_vec[k])
        dp_k = dpow_all[k]
        idn_k = np.ascontiguousarray((1.0 / (dp_k + s2k)).astype(np.float32))
        idp_k = np.ascontiguousarray((1.0 / np.maximum(dp_k, 1e-6)).astype(np.float32))
        y_f2[:, 0] = Y_sub_r[k]
        y_f2[:, 1] = Y_sub_i[k]
        ph_f2[:Pf, :, 0] = ph_r_all[k, :Pf, :]
        ph_f2[:Pf, :, 1] = ph_i_all[k, :Pf, :]
        pha_f2[:Pf, :, 0] = pha_r_all[k, :Pf, :]
        pha_f2[:Pf, :, 1] = pha_i_all[k, :Pf, :]
        lt_k = np.ascontiguousarray(l_taps_all[k].astype(np.int32))

        t0 = time.perf_counter()
        ctx.write_buf(b_y, y_f2.reshape(-1), blocking=False)
        ctx.write_buf(b_idn, idn_k, blocking=False)
        ctx.write_buf(b_idp, idp_k, blocking=False)
        ctx.write_buf(b_lt, lt_k, blocking=False)
        ctx.write_buf(b_ph, ph_f2.reshape(-1), blocking=False)
        ctx.write_buf(b_pha, pha_f2.reshape(-1), blocking=False)
        ctx.set_args(kern, [
            ("buf", b_y), ("buf", b_dm), ("buf", b_idn), ("buf", b_idp),
            ("buf", b_lt), ("buf", b_ph), ("buf", b_pha),
            ("buf", b_dout), ("buf", b_llr),
            int(Pf), int(n_iter), float(s2k), float(omega),
        ])
        ev = ctx.launch(kern, (256,), (256,), record_event=True)
        ctx.read_buf(b_llr, llr_full, blocking=True)
        host_ms[k] = (time.perf_counter() - t0) * 1e3
        gpu_ms[k] = ctx.event_ms(ev)
        llr_gpu_all[k] = llr_full[llr_gather]

    ctx.release()
    sio.savemat(
        os.path.join(out_dir, "gpu_mrc_out.mat"),
        {
            "llr_gpu_all": llr_gpu_all,
            "mrc_mean_ms": float(gpu_ms.mean()),
            "mrc_median_ms": float(np.median(gpu_ms)),
            "mrc_p95_ms": float(np.percentile(gpu_ms, 95)),
            "mrc_host_median_ms": float(np.median(host_ms)),
            "mrc_host_p95_ms": float(np.percentile(host_ms, 95)),
        },
    )


def main(directory: str):
    if not torch.cuda.is_available() or not list_gpu_devices():
        raise RuntimeError("Requires CUDA PyTorch and OpenCL GPU")
    print("READY", flush=True)
    for line in sys.stdin:
        req = line.strip()
        if not req:
            continue
        if req == "quit":
            return
        if req.startswith("mrc_fixed|"):
            parts = req.split("|")
            if len(parts) != 3:
                raise ValueError(f"Expected mrc_fixed|<cl_abs_path>|<sha64>, got {req}")
            run_stage_mrc_fixed(directory, parts[1], parts[2])
        elif req.startswith("jepa|"):
            parts = req.split("|")
            if len(parts) != 3:
                raise ValueError(f"Expected jepa|<ckpt_abs_path>|<sha64>, got {req}")
            run_stage_jepa(directory, parts[1], parts[2], dry_verify_only=False)
        elif req.startswith("jepa_verify_only|"):
            parts = req.split("|")
            if len(parts) != 3:
                raise ValueError(f"Expected jepa_verify_only|<ckpt_abs_path>|<sha64>, got {req}")
            run_stage_jepa(directory, parts[1], parts[2], dry_verify_only=True)
        else:
            raise ValueError(f"[REV3 STRICT CMD ABORT] Unknown or disallowed command (ANY/unfolded disabled): {req}")
        print("DONE", flush=True)


if __name__ == "__main__":
    try:
        main(str(Path(sys.argv[1]).resolve()))
    except Exception:
        traceback.print_exc()
        sys.exit(1)
