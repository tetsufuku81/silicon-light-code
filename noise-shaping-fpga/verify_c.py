"""Check the C baseline (dsp.c) against the reference loop, bit-for-bit.

Pipes a sine tone through `./dsp verify` and compares its output with the oracle in
measure.py. Run by `make verify`. A wrong C result can never masquerade as a fast one.
"""
import subprocess

from measure import sine, ns_ref, cic_ref, R


def main(n=4096, exe="./dsp"):
    assert n % R == 0, "n must be a multiple of the CIC ratio"
    x = sine(n)
    stdin = f"{n}\n" + "\n".join(str(v) for v in x) + "\n"
    out = subprocess.run([exe, "verify"], input=stdin,
                         capture_output=True, text=True, check=True).stdout.splitlines()

    sep = out.index("---CIC---")
    ns = [int(v) for v in out[:sep]]
    cic = [int(v) for v in out[sep + 1:] if v.strip()]

    assert ns == ns_ref(x), "C noise shaping != reference"
    assert cic == cic_ref(x), "C CIC != reference"
    print(f"C verified bit-exact vs reference (n={n}, {len(ns)} NS / {len(cic)} CIC outputs)")


if __name__ == "__main__":
    main()
