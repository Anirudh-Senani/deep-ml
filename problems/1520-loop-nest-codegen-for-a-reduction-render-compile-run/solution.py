import ctypes
import os
import subprocess
import tempfile
import numpy as np


def _strides(shape):
    st, acc = [], 1
    for s in reversed(shape):
        st.append(acc); acc *= s
    return list(reversed(st))


def render_reduce(shape, axes, op="sum", name="reduce"):
    shape = list(shape)
    kept = [k for k in range(len(shape)) if k not in axes]
    st = _strides(shape)
    out_shape = [shape[k] for k in kept]
    ost = _strides(out_shape)
    lines = [f"void {name}(float* restrict out, const float* restrict in) {{"]
    depth = 1
    for k in kept:
        lines.append("  " * depth + f"for (int r{k} = 0; r{k} < {shape[k]}; r{k}++) {{")
        depth += 1
    lines.append("  " * depth + ("float acc = 0.0f;" if op == "sum" else "float acc = -INFINITY;"))
    for k in axes:
        lines.append("  " * depth + f"for (int r{k} = 0; r{k} < {shape[k]}; r{k}++) {{")
        depth += 1
    flat = " + ".join(f"r{k} * {st[k]}" for k in range(len(shape))) if shape else "0"
    lines.append("  " * depth + (f"acc = acc + in[{flat}];" if op == "sum" else f"acc = fmaxf(acc, in[{flat}]);"))
    for _ in axes:
        depth -= 1
        lines.append("  " * depth + "}")
    flat_out = " + ".join(f"r{k} * {s}" for k, s in zip(kept, ost)) if kept else "0"
    lines.append("  " * depth + f"out[{flat_out}] = acc;")
    for _ in kept:
        depth -= 1
        lines.append("  " * depth + "}")
    lines.append("}")
    return "\n".join(lines) + "\n"


def run_reduce(shape, axes, x, op="sum"):
    src = "#include <math.h>\n" + render_reduce(shape, axes, op, "reduce")
    d = tempfile.mkdtemp()
    cpath, so = os.path.join(d, "k.c"), os.path.join(d, "k.so")
    with open(cpath, "w") as f: f.write(src)
    r = subprocess.run(["cc", "-O2", "-shared", "-fPIC", "-w", cpath, "-o", so, "-lm"], capture_output=True, text=True)
    if r.returncode != 0: raise RuntimeError(r.stderr)
    lib = ctypes.CDLL(so)
    xin = np.ascontiguousarray(x, dtype=np.float32)
    out_shape = tuple(s for k, s in enumerate(shape) if k not in axes)
    out = np.zeros(out_shape, dtype=np.float32)
    lib.reduce(out.ctypes.data_as(ctypes.c_void_p), xin.ctypes.data_as(ctypes.c_void_p))
    return out
