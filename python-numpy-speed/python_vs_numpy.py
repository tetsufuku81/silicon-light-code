"""
Pure Python vs numpy — the same DSP, three ways it can go.
Companion code for the blog article (slug: python-numpy-speed). DSP series.

Three kernels, each written twice (plain Python loop / numpy) and checked to give identical integers:
  1. sine generation            -> vectorizes trivially
  2. 1st-order noise shaping    -> a feedback loop; numpy element-by-element is the slowest of all,
                                   but the loop can be rewritten as floor(cumsum(x)) -> diff
  3. CIC decimator (3 stages)   -> integrators are cumsum, combs are diff; uint32 wraps like a register

All arithmetic is integer (16-bit input), so the same kernels can later be written in C / HDL.

Run:
    pip install numpy matplotlib seaborn            # + matplotlib-fontja if PLOT_LANG=ja
    python python_vs_numpy.py
Prints the timing table and writes PNGs into ./figures/.
Timings depend on your machine; the ratios are what matter.
"""

import math
import os
import platform
import sys
import timeit

import numpy as np
import matplotlib.pyplot as plt

try:
    import seaborn as sns
    sns.set_theme(context="notebook", style="whitegrid")  # cosmetic only; safe to drop
except ImportError:
    pass

# ---- plot language ----
LANG = os.environ.get("PLOT_LANG", "en")   # "en": Colab / English. "ja": blog figures

if LANG == "ja":
    try:
        import matplotlib_fontja  # noqa: F401
    except ImportError:
        import matplotlib
        matplotlib.rcParams["font.family"] = ["IPAexGothic", "Noto Sans CJK JP", "sans-serif"]
    import matplotlib
    matplotlib.rcParams["axes.unicode_minus"] = False


def L(en, ja):
    return ja if LANG == "ja" else en


os.makedirs("figures", exist_ok=True)

# ---- parameters ----
IN_BITS  = 16                 # input word: signed 16-bit
AMP      = 1 << 14            # sine amplitude = half of full scale (headroom for the modulator)
CYCLES_PER_1K = 7             # tone frequency: 7 cycles per 1000 samples
SHIFT    = 12                 # noise shaper: keep the top 4 bits of 16 (step = 2**12)
R, NSTG  = 16, 3              # CIC: decimate by 16, 3 stages (register growth 3*4 = 12 bits)
MASK32   = 0xFFFFFFFF         # CIC registers are 32-bit and wrap around, like in hardware
SIZES    = [1_000, 10_000, 100_000, 1_000_000]
REPEAT   = 7                  # best of REPEAT runs
MIN_WORK = 200_000            # small inputs are called several times per run (>= MIN_WORK samples)


# =====================================================================
# 1. sine generation
# =====================================================================
def sine_py(n):
    w = 2.0 * math.pi * CYCLES_PER_1K / 1000.0
    return [round(AMP * math.sin(w * i)) for i in range(n)]


def sine_np(n):
    w = 2.0 * np.pi * CYCLES_PER_1K / 1000.0
    return np.round(AMP * np.sin(w * np.arange(n))).astype(np.int64)


# =====================================================================
# 2. 1st-order noise shaping (error feedback, NTF = 1 - z^-1)
#    w = x - e_prev ; v = floor to a multiple of 2**SHIFT ; e = v - w
# =====================================================================
def ns_py(x):
    out = []
    e = 0
    for xi in x:
        w = xi - e
        v = (w >> SHIFT) << SHIFT      # floor (>> is arithmetic for negative ints)
        e = v - w
        out.append(v)
    return out


def ns_np_loop(x):
    """The same loop, but indexing a numpy array: every step makes numpy scalars."""
    out = np.empty_like(x)
    e = 0
    for i in range(len(x)):
        w = x[i] - e
        v = (w >> SHIFT) << SHIFT
        e = v - w
        out[i] = v
    return out


def ns_np_vec(x):
    """Rewritten: the running sum of the output is floor(running sum of the input).
       Exact as long as the quantizer never saturates (no clipping)."""
    s = np.cumsum(x)
    sv = (s >> SHIFT) << SHIFT
    return np.diff(sv, prepend=0)


# =====================================================================
# 3. CIC decimator: NSTG integrators -> keep every R-th -> NSTG combs (M = 1)
# =====================================================================
def cic_py(x):
    acc = [0] * NSTG
    dec = []
    for i, xi in enumerate(x):
        v = xi & MASK32
        for k in range(NSTG):
            acc[k] = (acc[k] + v) & MASK32
            v = acc[k]
        if i % R == R - 1:
            dec.append(v)
    prev = [0] * NSTG
    out = []
    for v in dec:
        for k in range(NSTG):
            v, prev[k] = (v - prev[k]) & MASK32, v
        out.append(v - (1 << 32) if v >= (1 << 31) else v)   # back to signed
    return out


def cic_np(x):
    v = x.astype(np.uint32)                  # two's complement wrap, like a 32-bit register
    for _ in range(NSTG):
        v = np.cumsum(v, dtype=np.uint32)    # integrator; overflow wraps modulo 2**32
    v = v[R - 1::R]                          # decimate
    for _ in range(NSTG):
        v = np.diff(v, prepend=np.uint32(0)) # comb; wraps back
    return v.view(np.int32).astype(np.int64)


# =====================================================================
# correctness: every pair must agree bit for bit
# =====================================================================
def check():
    n = 100_000
    xs_py, xs_np = sine_py(n), sine_np(n)
    assert xs_py == xs_np.tolist(), "sine mismatch"
    ns_ref = ns_py(xs_py)
    assert ns_ref == ns_np_loop(xs_np).tolist(), "noise shaping (np loop) mismatch"
    assert ns_ref == ns_np_vec(xs_np).tolist(), "noise shaping (np vectorized) mismatch"
    assert cic_py(xs_py) == cic_np(xs_np).tolist(), "CIC mismatch"
    # the rewrite needs a non-saturating quantizer: add clipping and drive it hard -> it breaks
    hot = [round(0.99 * 32767 * math.sin(2 * math.pi * 7 * i / 1000)) for i in range(n)]
    lo, hi = -(1 << 15), (1 << 15) - (1 << SHIFT)
    out, e = [], 0
    for xi in hot:
        w = xi - e
        v = min(max((w >> SHIFT) << SHIFT, lo), hi)
        e = v - w
        out.append(v)
    diff = sum(a != b for a, b in zip(out, ns_np_vec(np.array(hot)).tolist()))
    print(f"check: all pairs identical (n={n}). "
          f"with clipping at 99% full scale, the cumsum rewrite differs in {diff} of {n} samples")


# =====================================================================
# timing
# =====================================================================
def best(fn, arg, n):
    """Seconds per call: best of REPEAT runs, each run calling fn enough times to be measurable."""
    number = max(1, MIN_WORK // n)
    return min(timeit.repeat(lambda: fn(arg), number=number, repeat=REPEAT)) / number


def bench():
    rows = {}
    for n in SIZES:
        xl, xa = sine_py(n), sine_np(n)
        rows[n] = {
            "sine: Python":        best(sine_py, n, n),
            "sine: numpy":         best(sine_np, n, n),
            "NS: Python":          best(ns_py, xl, n),
            "NS: numpy loop":      best(ns_np_loop, xa, n),
            "NS: numpy rewritten": best(ns_np_vec, xa, n),
            "CIC: Python":         best(cic_py, xl, n),
            "CIC: numpy":          best(cic_np, xa, n),
        }
    return rows


def report(rows):
    print(f"Python {sys.version.split()[0]}, numpy {np.__version__}, {platform.machine()}")
    keys = list(rows[SIZES[0]].keys())
    print(f"{'':22s}" + "".join(f"{n:>14,d}" for n in SIZES) + "   (Msamples/s)")
    for k in keys:
        print(f"{k:22s}" + "".join(f"{n / rows[n][k] / 1e6:14.2f}" for n in SIZES))
    n = SIZES[-1]
    print(f"\nspeed-up vs Python at n={n:,}:")
    for task, ref in [("sine", "sine: Python"), ("NS", "NS: Python"), ("CIC", "CIC: Python")]:
        for k in keys:
            if k.startswith(task) and k != ref:
                print(f"  {k:22s} x{rows[n][ref] / rows[n][k]:8.2f}")


def plot(rows):
    groups = [
        (L("Sine generation", "正弦波の生成"), ["sine: Python", "sine: numpy"]),
        (L("1st-order noise shaping", "1 次ノイズシェーピング"),
         ["NS: Python", "NS: numpy loop", "NS: numpy rewritten"]),
        (L("CIC decimator (3 stages, R=16)", "CIC 間引き（3 段・R=16）"), ["CIC: Python", "CIC: numpy"]),
    ]
    label = {
        "sine: Python": L("Python loop", "素の Python"),
        "sine: numpy": "numpy",
        "NS: Python": L("Python loop", "素の Python"),
        "NS: numpy loop": L("numpy, element loop", "numpy（要素ごとのループ）"),
        "NS: numpy rewritten": L("numpy, rewritten (cumsum)", "numpy（cumsum に書き換え）"),
        "CIC: Python": L("Python loop", "素の Python"),
        "CIC: numpy": L("numpy (cumsum / diff)", "numpy（cumsum / diff）"),
    }
    style = {"Python": ("o", "-"), "loop": ("s", "--"), "numpy": ("^", "-")}
    fig, axes = plt.subplots(3, 1, figsize=(7, 12), sharey=True)   # stacked: readable on phones
    for ax, (title, keys) in zip(axes, groups):
        for k in keys:
            m, ls = style["loop"] if "loop" in k else style["Python"] if "Python" in k else style["numpy"]
            ax.plot(SIZES, [n / rows[n][k] / 1e6 for n in SIZES], marker=m, ls=ls, label=label[k])
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_title(title)
        ax.set_ylabel(L("throughput [Msamples/s]", "スループット [M サンプル/秒]"))
        ax.set_xlabel(L("samples per call", "1 回に処理するサンプル数"))
        ax.legend(fontsize=10, loc="best")
    fig.tight_layout(h_pad=3.0)   # room between one panel's x label and the next panel's title
    fig.savefig("figures/fig1_throughput.png", dpi=150)
    plt.show()


def plot_rewrite(n=20):
    """Why the rewrite works: the running sum of the output is the running sum of the input, floored."""
    x = sine_np(n)
    v = ns_np_vec(x)
    step = 1 << SHIFT
    k = np.arange(n)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 6.2), sharex=True)
    a1.plot(k, np.cumsum(x) / step, "o-", ms=3, label=L("running sum of input", "入力の累積和"))
    a1.step(k, np.cumsum(v) / step, where="mid", label=L("running sum of output (= floored)", "出力の累積和（＝切り捨て）"))
    a1.set_ylabel(L("[steps]", "[量子化ステップ]"))
    a1.legend(fontsize=9, loc="upper left")
    a2.plot(k, x / step, "o-", ms=3, label=L("input x", "入力 x"))
    a2.step(k, v / step, where="mid", label=L("output v = diff(...)", "出力 v（累積和の差分）"))
    a2.set_ylabel(L("[steps]", "[量子化ステップ]"))
    a2.set_xlabel(L("sample index", "サンプル番号"))
    a2.legend(fontsize=9, loc="lower right")
    fig.tight_layout()
    fig.savefig("figures/fig2_cumsum_view.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    check()
    rows = bench()
    report(rows)
    plot(rows)
    plot_rewrite()
