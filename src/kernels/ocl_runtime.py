"""
ocl_runtime.py —— 零外部依赖的轻量跨显卡 OpenCL 1.2/3.0 Python ctypes 驱动
直接调用 Windows 系统自带 OpenCL.dll，支持 NVIDIA 独显、Intel/AMD 核显及国产 GPU 同源运行，
提供硬件级纳秒事件计时 (CL_QUEUE_PROFILING_ENABLE) 与完整编译错误诊断。
"""
import ctypes as C
import numpy as np

# OpenCL 常量
CL_SUCCESS = 0
CL_DEVICE_TYPE_ALL = 0xFFFFFFFF
CL_DEVICE_TYPE_GPU = (1 << 2)
CL_MEM_READ_WRITE = (1 << 0)
CL_MEM_WRITE_ONLY = (1 << 1)
CL_MEM_READ_ONLY = (1 << 2)
CL_MEM_COPY_HOST_PTR = (1 << 5)
CL_MEM_ALLOC_HOST_PTR = (1 << 4)
CL_QUEUE_PROFILING_ENABLE = (1 << 1)
CL_PROFILING_COMMAND_START = 0x1282
CL_PROFILING_COMMAND_END = 0x1283
CL_PROGRAM_BUILD_LOG = 0x1183


def _load_opencl():
    cl = C.WinDLL("OpenCL.dll")
    cl.clGetPlatformIDs.argtypes = [C.c_uint, C.c_void_p, C.POINTER(C.c_uint)]
    cl.clGetPlatformIDs.restype = C.c_int

    cl.clGetPlatformInfo.argtypes = [C.c_void_p, C.c_uint, C.c_size_t, C.c_void_p, C.POINTER(C.c_size_t)]
    cl.clGetPlatformInfo.restype = C.c_int

    cl.clGetDeviceIDs.argtypes = [C.c_void_p, C.c_ulonglong, C.c_uint, C.c_void_p, C.POINTER(C.c_uint)]
    cl.clGetDeviceIDs.restype = C.c_int

    cl.clGetDeviceInfo.argtypes = [C.c_void_p, C.c_uint, C.c_size_t, C.c_void_p, C.POINTER(C.c_size_t)]
    cl.clGetDeviceInfo.restype = C.c_int

    cl.clCreateContext.argtypes = [C.c_void_p, C.c_uint, C.POINTER(C.c_void_p), C.c_void_p, C.c_void_p, C.POINTER(C.c_int)]
    cl.clCreateContext.restype = C.c_void_p

    cl.clReleaseContext.argtypes = [C.c_void_p]
    cl.clReleaseContext.restype = C.c_int

    cl.clCreateCommandQueue.argtypes = [C.c_void_p, C.c_void_p, C.c_ulonglong, C.POINTER(C.c_int)]
    cl.clCreateCommandQueue.restype = C.c_void_p

    cl.clReleaseCommandQueue.argtypes = [C.c_void_p]
    cl.clReleaseCommandQueue.restype = C.c_int

    cl.clCreateBuffer.argtypes = [C.c_void_p, C.c_ulonglong, C.c_size_t, C.c_void_p, C.POINTER(C.c_int)]
    cl.clCreateBuffer.restype = C.c_void_p

    cl.clReleaseMemObject.argtypes = [C.c_void_p]
    cl.clReleaseMemObject.restype = C.c_int

    cl.clEnqueueWriteBuffer.argtypes = [
        C.c_void_p, C.c_void_p, C.c_uint, C.c_size_t, C.c_size_t, C.c_void_p,
        C.c_uint, C.c_void_p, C.POINTER(C.c_void_p),
    ]
    cl.clEnqueueWriteBuffer.restype = C.c_int

    cl.clEnqueueReadBuffer.argtypes = [
        C.c_void_p, C.c_void_p, C.c_uint, C.c_size_t, C.c_size_t, C.c_void_p,
        C.c_uint, C.c_void_p, C.POINTER(C.c_void_p),
    ]
    cl.clEnqueueReadBuffer.restype = C.c_int

    cl.clCreateProgramWithSource.argtypes = [
        C.c_void_p, C.c_uint, C.POINTER(C.c_char_p), C.POINTER(C.c_size_t), C.POINTER(C.c_int),
    ]
    cl.clCreateProgramWithSource.restype = C.c_void_p

    cl.clBuildProgram.argtypes = [
        C.c_void_p, C.c_uint, C.POINTER(C.c_void_p), C.c_char_p, C.c_void_p, C.c_void_p,
    ]
    cl.clBuildProgram.restype = C.c_int

    cl.clGetProgramBuildInfo.argtypes = [
        C.c_void_p, C.c_void_p, C.c_uint, C.c_size_t, C.c_void_p, C.POINTER(C.c_size_t),
    ]
    cl.clGetProgramBuildInfo.restype = C.c_int

    cl.clReleaseProgram.argtypes = [C.c_void_p]
    cl.clReleaseProgram.restype = C.c_int

    cl.clCreateKernel.argtypes = [C.c_void_p, C.c_char_p, C.POINTER(C.c_int)]
    cl.clCreateKernel.restype = C.c_void_p

    cl.clReleaseKernel.argtypes = [C.c_void_p]
    cl.clReleaseKernel.restype = C.c_int

    cl.clSetKernelArg.argtypes = [C.c_void_p, C.c_uint, C.c_size_t, C.c_void_p]
    cl.clSetKernelArg.restype = C.c_int

    cl.clEnqueueNDRangeKernel.argtypes = [
        C.c_void_p, C.c_void_p, C.c_uint, C.c_void_p,
        C.POINTER(C.c_size_t), C.POINTER(C.c_size_t),
        C.c_uint, C.c_void_p, C.POINTER(C.c_void_p),
    ]
    cl.clEnqueueNDRangeKernel.restype = C.c_int

    cl.clFinish.argtypes = [C.c_void_p]
    cl.clFinish.restype = C.c_int

    cl.clWaitForEvents.argtypes = [C.c_uint, C.POINTER(C.c_void_p)]
    cl.clWaitForEvents.restype = C.c_int

    cl.clGetEventProfilingInfo.argtypes = [C.c_void_p, C.c_uint, C.c_size_t, C.c_void_p, C.POINTER(C.c_size_t)]
    cl.clGetEventProfilingInfo.restype = C.c_int

    cl.clReleaseEvent.argtypes = [C.c_void_p]
    cl.clReleaseEvent.restype = C.c_int

    return cl


CL = _load_opencl()


def list_gpu_devices():
    """枚举本机全部支持 OpenCL 的 GPU 设备（自动识别 NVIDIA 独显与 Intel/AMD 核显）"""
    n_plat = C.c_uint(0)
    assert CL.clGetPlatformIDs(0, None, C.byref(n_plat)) == CL_SUCCESS
    plats = (C.c_void_p * n_plat.value)()
    CL.clGetPlatformIDs(n_plat.value, plats, None)
    buf = C.create_string_buffer(4096)
    devices = []
    for ip in range(n_plat.value):
        p = C.c_void_p(plats[ip])
        CL.clGetPlatformInfo(p, 0x0902, 4096, buf, None)
        pname = buf.value.decode("utf-8", "ignore").strip()
        n_dev = C.c_uint(0)
        rc = CL.clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, 0, None, C.byref(n_dev))
        if rc != CL_SUCCESS or n_dev.value == 0:
            continue
        devs = (C.c_void_p * n_dev.value)()
        CL.clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, n_dev.value, devs, None)
        for idv in range(n_dev.value):
            d = C.c_void_p(devs[idv])
            CL.clGetDeviceInfo(d, 0x102B, 4096, buf, None)
            dname = buf.value.decode("utf-8", "ignore").strip()
            CL.clGetDeviceInfo(d, 0x102F, 4096, buf, None)
            dver = buf.value.decode("utf-8", "ignore").strip()
            cus = C.c_uint(0)
            CL.clGetDeviceInfo(d, 0x1002, 4, C.byref(cus), None)
            lmem = C.c_ulonglong(0)
            CL.clGetDeviceInfo(d, 0x1023, 8, C.byref(lmem), None)
            mwg = C.c_size_t(0)
            CL.clGetDeviceInfo(d, 0x1004, C.sizeof(C.c_size_t), C.byref(mwg), None)
            CL.clGetDeviceInfo(d, 0x1030, 4096, buf, None)
            exts = buf.value.decode("utf-8", "ignore")
            devices.append({
                "platform_id": p,
                "device_id": d,
                "platform_name": pname,
                "name": dname,
                "version": dver,
                "compute_units": cus.value,
                "local_mem_kb": lmem.value // 1024,
                "max_wg": mwg.value,
                "has_fp16": "cl_khr_fp16" in exts,
                "is_igpu": ("Intel" in dname or "Radeon(TM) Graphics" in dname),
            })
    return devices


class OCLDeviceContext:
    def __init__(self, dev_info: dict, enable_profiling: bool = True):
        self.info = dev_info
        self.dev = dev_info["device_id"]
        err = C.c_int(0)
        dev_arr = (C.c_void_p * 1)(self.dev)
        self.ctx = CL.clCreateContext(None, 1, dev_arr, None, None, C.byref(err))
        assert err.value == CL_SUCCESS, f"clCreateContext failed: {err.value}"
        props = CL_QUEUE_PROFILING_ENABLE if enable_profiling else 0
        self.queue = CL.clCreateCommandQueue(self.ctx, self.dev, props, C.byref(err))
        assert err.value == CL_SUCCESS, f"clCreateCommandQueue failed: {err.value}"
        self._bufs = []
        self._progs = []
        self._kernels = []

    def buf_from_numpy(self, arr: np.ndarray, flags=CL_MEM_READ_ONLY):
        arr = np.ascontiguousarray(arr)
        err = C.c_int(0)
        mem = CL.clCreateBuffer(self.ctx, flags | CL_MEM_COPY_HOST_PTR, arr.nbytes, arr.ctypes.data, C.byref(err))
        assert err.value == CL_SUCCESS, f"clCreateBuffer failed: {err.value}"
        self._bufs.append(mem)
        return mem

    def buf_empty(self, nbytes: int, flags=CL_MEM_READ_WRITE):
        err = C.c_int(0)
        mem = CL.clCreateBuffer(self.ctx, flags, nbytes, None, C.byref(err))
        assert err.value == CL_SUCCESS, f"clCreateBuffer(empty) failed: {err.value}"
        self._bufs.append(mem)
        return mem

    def write_buf(self, mem, arr: np.ndarray, blocking=True):
        arr = np.ascontiguousarray(arr)
        rc = CL.clEnqueueWriteBuffer(self.queue, mem, int(blocking), 0, arr.nbytes, arr.ctypes.data, 0, None, None)
        assert rc == CL_SUCCESS, f"clEnqueueWriteBuffer failed: {rc}"

    def read_buf(self, mem, arr: np.ndarray, blocking=True):
        assert arr.flags["C_CONTIGUOUS"]
        rc = CL.clEnqueueReadBuffer(self.queue, mem, int(blocking), 0, arr.nbytes, arr.ctypes.data, 0, None, None)
        assert rc == CL_SUCCESS, f"clEnqueueReadBuffer failed: {rc}"
        return arr

    def build_program(self, source_str: str, build_opts: str = "-cl-mad-enable"):
        src_bytes = source_str.encode("utf-8")
        src_ptr = C.c_char_p(src_bytes)
        src_len = C.c_size_t(len(src_bytes))
        err = C.c_int(0)
        prog = CL.clCreateProgramWithSource(self.ctx, 1, C.byref(src_ptr), C.byref(src_len), C.byref(err))
        assert err.value == CL_SUCCESS, f"clCreateProgramWithSource failed: {err.value}"
        dev_arr = (C.c_void_p * 1)(self.dev)
        rc = CL.clBuildProgram(prog, 1, dev_arr, build_opts.encode("utf-8"), None, None)
        if rc != CL_SUCCESS:
            log_sz = C.c_size_t(0)
            CL.clGetProgramBuildInfo(prog, self.dev, CL_PROGRAM_BUILD_LOG, 0, None, C.byref(log_sz))
            log_buf = C.create_string_buffer(max(log_sz.value, 1))
            CL.clGetProgramBuildInfo(prog, self.dev, CL_PROGRAM_BUILD_LOG, log_sz.value, log_buf, None)
            raise RuntimeError(f"OpenCL build failed ({rc}) on {self.info['name']}:\n{log_buf.value.decode('utf-8', 'ignore')}")
        self._progs.append(prog)
        return prog

    def create_kernel(self, prog, name: str):
        err = C.c_int(0)
        k = CL.clCreateKernel(prog, name.encode("utf-8"), C.byref(err))
        assert err.value == CL_SUCCESS, f"clCreateKernel({name}) failed: {err.value}"
        self._kernels.append(k)
        return k

    @staticmethod
    def set_args(kernel, args):
        for idx, a in enumerate(args):
            if isinstance(a, C.c_void_p):
                rc = CL.clSetKernelArg(kernel, idx, C.sizeof(C.c_void_p), C.byref(a))
            elif isinstance(a, int) and not isinstance(a, bool):
                v = C.c_int(a)
                rc = CL.clSetKernelArg(kernel, idx, C.sizeof(v), C.byref(v))
            elif isinstance(a, float):
                v = C.c_float(a)
                rc = CL.clSetKernelArg(kernel, idx, C.sizeof(v), C.byref(v))
            elif isinstance(a, tuple) and a[0] == "buf":
                v = C.c_void_p(a[1])
                rc = CL.clSetKernelArg(kernel, idx, C.sizeof(v), C.byref(v))
            else:
                v = C.c_void_p(a)
                rc = CL.clSetKernelArg(kernel, idx, C.sizeof(v), C.byref(v))
            assert rc == CL_SUCCESS, f"clSetKernelArg({idx}) failed: {rc}"

    def launch(self, kernel, global_size, local_size, record_event=False):
        dim = len(global_size)
        gs = (C.c_size_t * dim)(*global_size)
        ls = (C.c_size_t * dim)(*local_size)
        ev = C.c_void_p(0)
        ev_ptr = C.byref(ev) if record_event else None
        rc = CL.clEnqueueNDRangeKernel(self.queue, kernel, dim, None, gs, ls, 0, None, ev_ptr)
        assert rc == CL_SUCCESS, f"clEnqueueNDRangeKernel failed: {rc}"
        return ev if record_event else None

    def finish(self):
        rc = CL.clFinish(self.queue)
        assert rc == CL_SUCCESS, f"clFinish failed: {rc}"

    @staticmethod
    def event_ms(ev):
        t0 = C.c_ulonglong(0)
        t1 = C.c_ulonglong(0)
        CL.clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START, 8, C.byref(t0), None)
        CL.clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END, 8, C.byref(t1), None)
        CL.clReleaseEvent(ev)
        return (t1.value - t0.value) * 1e-6

    def release(self):
        for k in self._kernels:
            CL.clReleaseKernel(k)
        for p in self._progs:
            CL.clReleaseProgram(p)
        for b in self._bufs:
            CL.clReleaseMemObject(b)
        CL.clReleaseCommandQueue(self.queue)
        CL.clReleaseContext(self.ctx)
        self._kernels.clear()
        self._progs.clear()
        self._bufs.clear()
