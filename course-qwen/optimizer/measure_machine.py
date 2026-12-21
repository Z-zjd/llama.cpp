"""Windows x64 CUDA driver bandwidth benchmark. Run with python -m optimizer.measure_machine."""
import ctypes as c
from datetime import datetime
import json
from pathlib import Path
import platform
import subprocess
import sys
from contextlib import ExitStack

from .bandwidth import measure_cpu_memory, _result

P = c.c_void_p
N = 256 << 20
LINK = 64 << 20
THREADS = 512 * 256
STRIDE = THREADS * 16
WARMUP, REPEATS = 10, 31


def kernel(name):
    # Exactly 128 coalesced 16-byte loads/stores per thread. Consume all read lanes.
    load = "ld.global.v4.u32 {a,b,d,e}, [src];"
    store = "st.global.v4.u32 [dst], {a,b,d,e};"
    op = {
        "read": load + "add.u32 a,a,b; add.u32 d,d,e; add.u32 a,a,d; add.u32 sum,sum,a;",
        "copy": load + store,
        "write": "mov.u32 a,7; mov.u32 b,8; mov.u32 d,9; mov.u32 e,10;" + store,
    }[name]
    sink = "mad.wide.u32 dst,i,4,base; st.global.u32 [dst],sum;" if name == "read" else ""
    return f"""
.visible .entry bench_{name}(.param .u64 x, .param .u64 y) {{
    .reg .u64 src,dst,base,offset;
    .reg .u32 i,a,b,d,e,sum,k;
    .reg .pred again;
    mov.u32 i,%ctaid.x;
    mov.u32 a,%tid.x; mad.lo.u32 i,i,256,a;
    mul.wide.u32 offset,i,16;
    ld.param.u64 src,[x]; ld.param.u64 base,[y];
    add.u64 src,src,offset; add.u64 dst,base,offset;
    mov.u32 sum,0; mov.u32 k,{N // STRIDE};
loop:
    {op}
    add.u64 src,src,{STRIDE}; add.u64 dst,dst,{STRIDE};
    sub.u32 k,k,1; setp.ne.u32 again,k,0; @again bra loop;
    {sink}
    ret;
}}
"""


def gpu():
    driver = c.WinDLL("nvcuda.dll")

    def call(name, *args):
        rc = getattr(driver, "cu" + name)(*args)
        if rc:
            raise RuntimeError(f"cu{name}: CUDA error {rc}")

    call("Init", 0)
    with ExitStack() as stack:
        def alloc(create, free, *args):
            obj = P()
            call(create, c.byref(obj), *args)
            stack.callback(call, free, obj)
            return obj

        alloc("CtxCreate_v2", "CtxDestroy_v2", 0, 0)
        version = c.c_int()
        call("DriverGetVersion", c.byref(version))
        name = c.create_string_buffer(128)
        call("DeviceGetName", name, 128, 0)
        source = ".version 7.0\n.target sm_80\n.address_size 64\n"
        source += "".join(map(kernel, ("read", "copy", "write")))
        log = c.create_string_buffer(4096)
        try:
            module = alloc("ModuleLoadDataEx", "ModuleUnload", source.encode(), 2,
                           (c.c_int * 2)(5, 6), (P * 2)(c.addressof(log), len(log)))
        except RuntimeError as exc:
            raise RuntimeError(log.value.decode(errors="replace")) from exc
        a, b = [alloc("MemAlloc_v2", "MemFree_v2", c.c_size_t(N)) for _ in range(2)]
        host = alloc("MemAllocHost_v2", "MemFreeHost", c.c_size_t(LINK))
        start, stop = [alloc("EventCreate", "EventDestroy_v2", 0) for _ in range(2)]
        results = []

        def time_op(pattern, count, run):
            for _ in range(WARMUP):
                run()
            call("CtxSynchronize")
            samples = []
            ms = c.c_float()
            for _ in range(REPEATS):
                call("EventRecord", start, None)
                run()
                call("EventRecord", stop, None)
                call("EventSynchronize", stop)
                call("EventElapsedTime", c.byref(ms), start, stop)
                samples.append(ms.value / 1000)
            results.append(_result(pattern, count, samples))

        call("MemsetD8_v2", a, 1, c.c_size_t(N))
        args = (P * 2)(c.addressof(a), c.addressof(b))
        for kind in ("read", "copy", "write"):
            fn = P()
            call("ModuleGetFunction", c.byref(fn), module, ("bench_" + kind).encode())
            time_op("vram_" + kind, N * (2 if kind == "copy" else 1),
                    lambda: call("LaunchKernel", fn, THREADS // 256, 1, 1, 256, 1, 1, 0, None, args, None))
            expected = {"read": ((0x01010101 * 4 * (N // STRIDE)) & 0xffffffff).to_bytes(4, "little"),
                        "copy": b"\x01", "write": bytes((7,0,0,0,8,0,0,0,9,0,0,0,10,0,0,0))}[kind]
            size = THREADS * 4 if kind == "read" else N
            for off in range(0, size, LINK):
                length = min(LINK, size - off)
                call("MemcpyDtoH_v2", host, P(b.value + off), c.c_size_t(length))
                if c.string_at(host, length) != expected * (length // len(expected)):
                    raise RuntimeError(kind + " validation failed")

        c.memset(host, 37, LINK)
        time_op("pcie_h2d_pinned", LINK, lambda: call("MemcpyHtoDAsync_v2", a, host, c.c_size_t(LINK), None))
        c.memset(host, 0, LINK)
        time_op("pcie_d2h_pinned", LINK, lambda: call("MemcpyDtoHAsync_v2", host, a, c.c_size_t(LINK), None))
        if c.string_at(host, LINK) != bytes([37]) * LINK:
            raise RuntimeError("PCIe round trip failed")
        return dict(device=name.value.decode(), driver_api=version.value, results=results,
                    method="PTX 7.0 / CUDA events", validation="passed")


def snapshot():
    fields = "driver_version,pstate,temperature.gpu,power.draw,utilization.gpu,pcie.link.gen.current,pcie.link.width.current"
    values = subprocess.check_output(["nvidia-smi", "--query-gpu=" + fields,
                                      "--format=csv,noheader,nounits", "-i", "0"], text=True)
    power = c.create_string_buffer(12)
    if not c.windll.kernel32.GetSystemPowerStatus(power):
        raise OSError("GetSystemPowerStatus")
    return dict(time=datetime.now().astimezone().isoformat(), ac_online=power.raw[0],
                gpu=dict(zip(fields.split(","), values.strip().split(", "))))


if __name__ == "__main__":
    output = Path(sys.argv[1])
    data = dict(os=platform.platform(), python=platform.python_version(), before=snapshot(),
                repeats=REPEATS, warmup=WARMUP, cpu=measure_cpu_memory(256, REPEATS, WARMUP),
                gpu=gpu(), after=snapshot())
    with output.open("x", encoding="utf8") as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
