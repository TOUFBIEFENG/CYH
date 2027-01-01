"""One local stdin/stdout worker per MATLAB job. No socket or shared GPU service."""
import sys
import traceback
from pathlib import Path

import os
import json
import numpy as np
import scipy.io as sio
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "models"))
sys.path.insert(0, os.path.join(ROOT, "kernels"))

from models import EVADenoiseJEPAModel
from models import DeployNewJEPAInfer
from ocl_runtime import OCLDeviceContext, list_gpu_devices, CL_MEM_READ_ONLY, CL_MEM_WRITE_ONLY


def run_stage_jepa(out_dir: str, ckpt_name: str = "stage15_5f_reg_best.pt"):
    assert torch.cuda.is_available(), "未检测到 CUDA GPU！"
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)

    pk = sio.loadmat(os.path.join(out_dir, "gpu_tx_pack.mat"), squeeze_me=False)
    X_all = np.asarray(pk["X_jepa_all"], dtype=np.float32).reshape(-1, 4, 4, 5, 16)
    n_blk = X_all.shape[0]

    ckpt = torch.load(os.path.join(ROOT, "..", "weights", ckpt_name),
                      map_location="cpu", weights_only=True)
    full = EVADenoiseJEPAModel(mode="lejepa_sadl_2d")
    full.load_state_dict(ckpt["state_dict"], strict=True)
    full.eval()
    dep = DeployNewJEPAInfer(full).to(device).half().eval()

    # 预分配静态 CUDA Graph 输入缓冲并捕获单帧 [4, 4, 5, 16] FP16 CUDA Graph
    static_x = torch.zeros((4, 4, 5, 16), dtype=torch.float16, device=device)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s), torch.no_grad():
        for _ in range(20):
            _ = dep(static_x)
    torch.cuda.current_stream().wait_stream(s)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g), torch.no_grad():
        static_u = dep(static_x)

    # 真实跑完 320 帧并用 CUDA 硬件事件逐帧计时
    U_r = np.empty((n_blk, 4, 16), dtype=np.float32)
    U_i = np.empty((n_blk, 4, 16), dtype=np.float32)
    # 预先将 320 帧放入显存，精确计量单帧纯 GPU 推理延迟
    X_gpu_all = torch.from_numpy(X_all).to(device=device, dtype=torch.float16)
    ev_s = [torch.cuda.Event(enable_timing=True) for _ in range(n_blk)]
    ev_e = [torch.cuda.Event(enable_timing=True) for _ in range(n_blk)]

    torch.cuda.synchronize()
    for k in range(n_blk):
        static_x.copy_(X_gpu_all[k])
        ev_s[k].record()
        g.replay()
        ev_e[k].record()
        u_cpu = static_u.float().cpu().numpy()  # [4, 2, 16]
        U_r[k] = u_cpu[:, 0, :]
        U_i[k] = u_cpu[:, 1, :]
    torch.cuda.synchronize()
    ms_arr = np.array([a.elapsed_time(b) for a, b in zip(ev_s, ev_e)], dtype=np.float64)

    sio.savemat(os.path.join(out_dir, "gpu_jepa_out.mat"), {
        "U_jepa_gpu_r": U_r, "U_jepa_gpu_i": U_i
    })
    timing_path = os.path.join(out_dir, "gpu_timing.json")
    meta = {
        "gpu_name": gpu_name,
        "jepa_cuda_fp16_mean_ms": float(ms_arr.mean()),
        "jepa_cuda_fp16_p50_ms": float(np.percentile(ms_arr, 50)),
        "jepa_cuda_fp16_p95_ms": float(np.percentile(ms_arr, 95)),
    }
    with open(timing_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"S15_GPU_JEPA_OK [{gpu_name}]: {n_blk} frames CUDA FP16 Graph | mean={meta['jepa_cuda_fp16_mean_ms']:.4f} ms (P50={meta['jepa_cuda_fp16_p50_ms']:.4f} ms)")


def run_stage_mrc(out_dir: str, mod: str = "qpsk"):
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
    if len(sig2_raw) == 1:
        sig2_vec = np.full(Y_sub_r.shape[0], float(sig2_raw[0]), dtype=np.float64)
    else:
        sig2_vec = sig2_raw

    n_blk, MN = Y_sub_r.shape
    bps = 4 if mod.lower() == "16qam" else 2
    dmask = np.zeros(MN, dtype=np.float32)
    dmask[didx_0] = 1.0
    llr_gather = np.repeat(didx_0, bps) * bps + np.tile(np.arange(bps), len(didx_0))

    # 精确选取本机 NVIDIA RTX 3070 OpenCL 设备
    gpus = list_gpu_devices()
    nv_gpu = next((g for g in gpus if "NVIDIA" in g["name"].upper() or "RTX" in g["name"].upper()), gpus[0])
    cl_file = "otfs_sparse_mrc_16qam_fused.cl" if bps == 4 else "otfs_sparse_mrc_fused.cl"
    k_name = "otfs_sparse_mrc_16qam_fused" if bps == 4 else "otfs_sparse_mrc_fused"
    with open(os.path.join(ROOT, "kernels", cl_file), "r", encoding="utf-8") as f:
        cl_src = f.read()

    ctx = OCLDeviceContext(nv_gpu, enable_profiling=True)
    prog = ctx.build_program(cl_src, build_opts="-cl-mad-enable")
    kern = ctx.create_kernel(prog, k_name)

    # 预分配复用显存缓冲（零帧间 malloc 开销！）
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
    n_iter, omega = (16, 0.55) if bps == 4 else (12, 0.65)

    # 简短热身
    ctx.set_args(kern, [
        ("buf", b_y), ("buf", b_dm), ("buf", b_idn), ("buf", b_idp),
        ("buf", b_lt), ("buf", b_ph), ("buf", b_pha),
        ("buf", b_dout), ("buf", b_llr),
        int(1), int(n_iter), float(sig2_vec[0]), float(omega),
    ])
    for _ in range(15):
        ctx.launch(kern, (256,), (256,), record_event=False)
    ctx.finish()

    for k in range(n_blk):
        Pf = int(P_paths_all[k])
        s2k = float(sig2_vec[k])
        dp_k = dpow_all[k]
        idn_k = np.ascontiguousarray((1.0 / (dp_k + s2k)).astype(np.float32))
        idp_k = np.ascontiguousarray((1.0 / np.maximum(dp_k, 1e-6)).astype(np.float32))
        y_f2[:, 0] = Y_sub_r[k]; y_f2[:, 1] = Y_sub_i[k]
        ph_f2[:Pf, :, 0] = ph_r_all[k, :Pf, :]; ph_f2[:Pf, :, 1] = ph_i_all[k, :Pf, :]
        pha_f2[:Pf, :, 0] = pha_r_all[k, :Pf, :]; pha_f2[:Pf, :, 1] = pha_i_all[k, :Pf, :]
        lt_k = np.ascontiguousarray(l_taps_all[k].astype(np.int32))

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
        gpu_ms[k] = ctx.event_ms(ev)
        llr_gpu_all[k] = llr_full[llr_gather]

    ctx.release()
    sio.savemat(os.path.join(out_dir, "gpu_mrc_out.mat"), {"llr_gpu_all": llr_gpu_all})

    timing_path = os.path.join(out_dir, "gpu_timing.json")
    if os.path.isfile(timing_path):
        with open(timing_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
    else:
        meta = {"jepa_cuda_fp16_mean_ms": 0.0}
    meta["ocl_device"] = nv_gpu["name"]
    meta["mrc_ocl_mean_ms"] = float(gpu_ms.mean())
    meta["mrc_ocl_p50_ms"] = float(np.percentile(gpu_ms, 50))
    meta["mrc_ocl_p95_ms"] = float(np.percentile(gpu_ms, 95))
    meta["total_gpu_mean_ms"] = meta.get("jepa_cuda_fp16_mean_ms", 0.0) + meta["mrc_ocl_mean_ms"]
    with open(timing_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"S15_GPU_MRC_OK [{nv_gpu['name']}]: {n_blk} frames OpenCL SLM | mean={meta['mrc_ocl_mean_ms']:.4f} ms | TOTAL RTX3070={meta['total_gpu_mean_ms']:.4f} ms/frame!")



ALLOWED = {f"stage15_{v}_best.pt" for v in ("1f_sup", "5f_sup", "5f_reg")}


def main(directory):
    if not torch.cuda.is_available() or not list_gpu_devices():
        raise RuntimeError("Stage 15 requires CUDA PyTorch and an OpenCL GPU")
    print("READY", flush=True)
    for line in sys.stdin:
        request = line.strip()
        if request == "quit":
            return
        if request == "mrc":
            run_stage_mrc(directory, mod="16qam")
        elif request in ALLOWED:
            run_stage_jepa(directory, ckpt_name=request)
        else:
            raise ValueError("Unexpected stage or checkpoint")
        print("DONE", flush=True)


if __name__ == "__main__":
    try:
        main(str(Path(sys.argv[1]).resolve()))
    except Exception:
        traceback.print_exc()
        sys.exit(1)
