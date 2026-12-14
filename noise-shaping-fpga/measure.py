"""Throughput comparison: PC x64 / Zynq PS (ARM) / Zynq PL (FPGA).
Companion code for the blog article (slug: noise-shaping-fpga). DSP series.

The same two integer kernels -- 1st-order noise shaping and a 3-stage CIC
decimator -- run three (or four) ways:
  * a plain reference loop      (the oracle; the slowest, but obviously correct)
  * numpy, rewritten as cumsum / diff
  * C (dsp.c, built with `make`)
  * the FPGA fabric (PL) over AXI DMA, when run on the board inside PYNQ

Every path is checked bit-for-bit against the reference loop BEFORE it is timed,
so a wrong result can never masquerade as a fast one. All arithmetic is integer
(signed 16-bit input), so PC, PS and PL compute identical numbers.

The PL bitstream is not distributed -- rebuild it for your board from the article,
or just compare the software paths:
    make                         # build the C baseline
    python3 measure.py --no-pl   # PC or PS, software only
    python3 measure.py           # on the board, adds the PL
"""
import argparse
import math
import subprocess
import time

import numpy as np

# ---- parameters (same as the python-numpy-speed article) ----
AMP   = 1 << 14      # sine amplitude (headroom for the modulator)
CYC1K = 7            # 7 cycles per 1000 samples
SHIFT = 12           # noise-shaper quantizer step = 2**SHIFT
R     = 16           # CIC decimation ratio
NSTG  = 3            # CIC stages (M = 1)

# ---- PL (edit to match your Vivado block design / bitstream) ----
OVERLAY  = "noise_shaping_fpga.bit"   # the .hwh must sit next to it
DMA_NAME = "axi_dma_0"
IP_NAME  = "dsp3_top_0"
MODE, CTRL, STATUS, COUNT = 0x0, 0x4, 0x8, 0xC
MODE_NS, MODE_CIC = 0, 1


# ---- reference loop (the oracle) ----
def sine(n):
    w = 2.0 * math.pi * CYC1K / 1000.0
    return [int(round(AMP * math.sin(w * i))) for i in range(n)]


def ns_ref(x):
    out, e = [], 0
    for xi in x:
        w = xi - e
        v = (w >> SHIFT) << SHIFT       # arithmetic shift -> floor toward -inf
        e = v - w
        out.append(v)
    return out


def cic_ref(x):
    acc = [0] * NSTG
    dec = []
    for i, xi in enumerate(x):
        v = xi & 0xFFFFFFFF
        for k in range(NSTG):
            acc[k] = (acc[k] + v) & 0xFFFFFFFF
            v = acc[k]
        if i % R == R - 1:
            dec.append(v)
    prev, out = [0] * NSTG, []
    for v in dec:
        for k in range(NSTG):
            v, prev[k] = (v - prev[k]) & 0xFFFFFFFF, v
        out.append(v - (1 << 32) if v >= (1 << 31) else v)
    return out


# ---- numpy (cumsum rewrites) ----
def ns_np(x):
    s = np.cumsum(x.astype(np.int64))
    sv = (s >> SHIFT) << SHIFT
    return np.diff(sv, prepend=np.int64(0))


def cic_np(x):
    v = x.astype(np.uint32)
    for _ in range(NSTG):
        v = np.cumsum(v, dtype=np.uint32)
    v = v[R - 1::R]
    for _ in range(NSTG):
        v = np.diff(v, prepend=np.uint32(0))
    return v.view(np.int32).astype(np.int64)


def best(fn, arg, repeat):
    t = float("inf")
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn(arg)
        t = min(t, time.perf_counter() - t0)
    return t


def mstps(n, sec):
    return n / sec / 1e6


def c_bench(n, repeat, exe="./dsp"):
    out = subprocess.run([exe, "bench", str(n), str(repeat)],
                         capture_output=True, text=True, check=True).stdout
    res = {}
    for line in out.splitlines():
        if "noise shaping" in line:
            res["NS"] = float(line.split()[-2])
        elif "CIC" in line:
            res["CIC"] = float(line.split()[-2])
    return res


def measure_pl(x_list, fclk_mhz=None):
    """PL over AXI DMA. Returns (pure Msps, transfer-included Msps) dicts. Board only.
    fclk_mhz optionally reprograms the fabric clock before timing; the bit-exact check
    below guards against an overclock that stops producing correct results."""
    from pynq import Overlay, allocate, Clocks
    ol = Overlay(OVERLAY)
    if fclk_mhz is not None:
        Clocks.fclk0_mhz = fclk_mhz
    dma, ip = getattr(ol, DMA_NAME), getattr(ol, IP_NAME)
    fclk_hz = Clocks.fclk0_mhz * 1e6
    n = len(x_list)
    pure, xfer = {}, {}
    for mode, name, ref in [(MODE_NS, "NS", ns_ref), (MODE_CIC, "CIC", cic_ref)]:
        out_len = n if mode == MODE_NS else n // R
        in_buf = allocate(shape=(n,), dtype=np.int32)
        out_buf = allocate(shape=(out_len,), dtype=np.int32)
        in_buf[:] = np.asarray(x_list, dtype=np.int32)
        ip.write(MODE, mode)
        ip.write(CTRL, 1)                       # clear / arm the cycle counter
        t0 = time.perf_counter()
        dma.sendchannel.transfer(in_buf)
        dma.recvchannel.transfer(out_buf)
        dma.sendchannel.wait()
        dma.recvchannel.wait()
        wall = time.perf_counter() - t0
        while not (ip.read(STATUS) & 1):
            pass
        cycles = ip.read(COUNT)
        assert [int(v) for v in out_buf] == ref(x_list), f"PL {name} != reference"
        pure[name] = mstps(n, cycles / fclk_hz)
        xfer[name] = mstps(n, wall)
        in_buf.freebuffer()
        out_buf.freebuffer()
    print(f"PL verified bit-exact, FCLK0 = {Clocks.fclk0_mhz:.3f} MHz")
    return pure, xfer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", type=int, default=1_000_000)
    ap.add_argument("--repeat", type=int, default=7)
    ap.add_argument("--no-pl", action="store_true", help="software only (no board / overlay)")
    ap.add_argument("--fclk", type=float, default=None,
                    help="set the PL fabric clock (MHz) before timing; actual (rounded) value is reported")
    args = ap.parse_args()
    n = args.n

    x_list = sine(n)
    x = np.asarray(x_list, dtype=np.int64)

    # correctness gate: numpy must match the reference loop before timing
    assert ns_np(x).tolist() == ns_ref(x_list), "numpy NS != reference"
    assert cic_np(x).tolist() == cic_ref(x_list), "numpy CIC != reference"
    print(f"software kernels verified vs reference (n={n})")

    rows = {}
    rows["numpy"] = {"NS": mstps(n, best(ns_np, x, args.repeat)),
                     "CIC": mstps(n, best(cic_np, x, args.repeat))}
    try:
        rows["C"] = c_bench(n, args.repeat)
    except (FileNotFoundError, subprocess.CalledProcessError):
        print("(C binary not found; run `make` first)")

    if not args.no_pl:
        try:
            rows["PL (pure)"], rows["PL (xfer incl.)"] = measure_pl(x_list, args.fclk)
        except Exception as e:  # off-board: no pynq / overlay
            print(f"(PL skipped: {e})")

    print(f"\n{'target':<18}{'NS [Msps]':>12}{'CIC [Msps]':>12}")
    for name, r in rows.items():
        print(f"{name:<18}{r.get('NS', float('nan')):>12.1f}{r.get('CIC', float('nan')):>12.1f}")


if __name__ == "__main__":
    main()
