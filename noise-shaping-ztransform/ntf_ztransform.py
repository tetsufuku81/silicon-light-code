"""
Deriving the noise-shaping NTF with the Z-transform — why 1 - z^-1.
Companion code for the blog article (slug: noise-shaping-ztransform).
Theory companion to noise-shaping-python / oversampling-python.

Spine of the figures (no modulator is simulated here — we evaluate the NTF itself):
  - 1st-order NTF is NTF(z) = 1 - z^-1, so on the unit circle
        |NTF(e^jw)|^2 = |1 - e^-jw|^2 = (2 sin(w/2))^2,
    which is ~ w near DC (a differentiator) and peaks at 2 at w = pi.
  - L-th order is (1 - z^-1)^L, so |NTF|^2 ~ w^(2L) near DC. Integrating the
    white quantization noise over the signal band [0, pi/OSR] gives in-band
    noise ∝ 1/OSR^(2L+1): the SNR slope is (6L+3) dB/oct = (L+0.5) bit/oct.

- Pure numpy; matplotlib for plots; seaborn only for cosmetics.
- Deterministic by construction: this evaluates closed-form transfer functions,
  so there is no RNG at all — identical figures/numbers on any OS / Colab.
- Bilingual plot labels: LANG = "en" (portable / Colab / Medium / LinkedIn) or "ja" (blog figures).

Run:
    pip install numpy matplotlib seaborn            # + matplotlib-fontja if LANG="ja"
    python ntf_ztransform.py
Writes PNGs into ./figures/ and prints the slope-vs-order table.
"""

import os
import numpy as np
import matplotlib.pyplot as plt

try:
    import seaborn as sns
    sns.set_theme(context="notebook", style="whitegrid")  # cosmetic only; safe to drop
except ImportError:
    pass

# ---- plot language ----
LANG = os.environ.get("PLOT_LANG", "en")   # "en": Colab/英語（Medium・LinkedIn 流用）。"ja": ブログ用日本語図。環境変数 PLOT_LANG でも切替可

if LANG == "ja":
    try:
        import matplotlib_fontja  # noqa: F401  (pip install matplotlib-fontja / 日本語フォント同梱・Python 3.12+ 対応)
    except ImportError:
        import matplotlib
        matplotlib.rcParams["font.family"] = ["IPAexGothic", "Noto Sans CJK JP", "sans-serif"]
        # 豆腐（□）が出るなら: pip install matplotlib-fontja  （または WSL で sudo apt install fonts-noto-cjk）
    import matplotlib
    matplotlib.rcParams["axes.unicode_minus"] = False  # 日本語フォントでのマイナス記号対策

# Headless (bare WSL shell, no display)? Uncomment to avoid opening windows:
#   import matplotlib; matplotlib.use("Agg")

os.makedirs("figures", exist_ok=True)

# ---- labels (en / ja) ----
JA = (LANG == "ja")
def L_(en, ja):
    return ja if JA else en

ORDERS = (1, 2, 3)
COLORS = {1: "#1f77b4", 2: "#d62728", 3: "#2ca02c"}

# =====================================================================
# Figure 2: |NTF(e^jw)| for L = 1, 2, 3, with the low-frequency slope w.
# On a log-log axis each order is a straight line of slope L near DC; the
# high-frequency end lifts to 2^L at w = pi. This is the whole "high-pass
# weighting of the quantization error" story in one picture.
# =====================================================================
w = np.linspace(1e-3, np.pi, 4000)              # unit circle, angular freq 0..pi

plt.figure(figsize=(7.5, 4.5))
for L in ORDERS:
    mag = np.abs(1 - np.exp(-1j * w)) ** L       # |(1 - e^-jw)^L| = (2 sin(w/2))^L
    plt.loglog(w, mag, color=COLORS[L], lw=1.6,
               label=L_(f"L={L}:  |1 - z^-1|^{L}", f"{L}次:  |1 - z^-1|^{L}"))
plt.loglog(w, w, "k:", lw=1.2,
           label=L_("low-freq slope  ~ w  (1st order)", "低域近似  ～ ω（1次）"))
plt.axhline(1.0, color="#999", lw=0.8, ls="--")
plt.xlabel(L_("angular frequency  w  [rad/sample]", "角周波数 ω [rad/サンプル]"))
plt.ylabel(L_("|NTF(e^jw)|", "|NTF(e^{jω})|"))
plt.legend(loc="lower right", fontsize=8)
plt.title(L_("The NTF is high-pass: ~ w^L near DC, lifting to 2^L at w = pi",
             "NTF は高域通過：低域で ～ω^L、ω=π で 2^L まで持ち上がる"))
plt.tight_layout(); plt.savefig("figures/fig2_ntf_response.png", dpi=130); plt.show()

# =====================================================================
# Figure 3: in-band noise vs OSR for L = 1, 2, 3.
# The shaped in-band noise is the white quantization noise weighted by |NTF|^2
# and integrated over the signal band [0, pi/OSR]. We integrate the EXACT
# (2 sin(w/2))^(2L) numerically (markers) and overlay the small-angle asymptote
#   integral of w^(2L) = (pi/OSR)^(2L+1) / (2L+1)   ∝  1/OSR^(2L+1)   (dashed).
# They converge at high OSR -> this is where 1/OSR^(2L+1) (and 1/OSR^3 for L=1)
# comes from.
# =====================================================================
osr = 2.0 ** np.arange(1, 9)                      # 2, 4, ..., 256

def inband_exact(L, o):
    wb = np.pi / o
    ww = np.linspace(0.0, wb, 20000)
    return np.trapezoid((2 * np.sin(ww / 2)) ** (2 * L), ww)   # ∫ |NTF|^2 dw over the band

def inband_asymptote(L, o):
    wb = np.pi / o
    return wb ** (2 * L + 1) / (2 * L + 1)          # ∫ w^(2L) dw over the band

plt.figure(figsize=(7.5, 4.5))
for L in ORDERS:
    exact = np.array([inband_exact(L, o) for o in osr])
    asym  = np.array([inband_asymptote(L, o) for o in osr])
    plt.loglog(osr, exact, "o", base=2, color=COLORS[L],
               label=L_(f"L={L}: exact integral of |NTF|^2",
                        f"{L}次: |NTF|² の数値積分"))
    plt.loglog(osr, asym, "--", base=2, color=COLORS[L], alpha=0.6,
               label=L_(f"L={L}: slope 1/OSR^{2*L+1}",
                        f"{L}次: 傾き 1/OSR^{2*L+1}"))
plt.xlabel(L_("oversampling ratio (OSR)", "オーバーサンプリング比 (OSR)"))
plt.ylabel(L_("in-band noise  (arb.)", "帯域内ノイズ（相対）"))
plt.legend(loc="lower left", fontsize=8)
plt.title(L_("In-band noise falls as 1/OSR^(2L+1): steeper with every order",
             "帯域内ノイズは 1/OSR^(2L+1)：次数ごとに傾きが立つ"))
plt.tight_layout(); plt.savefig("figures/fig3_slope_vs_order.png", dpi=130); plt.show()

# ---- console: slope per order ----
print(f"{'order L':>8}{'in-band noise':>16}{'SNR slope':>14}{'per octave':>18}")
for L in ORDERS:
    print(f"{L:>8}{'1/OSR^'+str(2*L+1):>16}{str(10*(2*L+1))+'*log10(OSR)':>14}"
          f"{str(6*L+3)+' dB = '+str(L+0.5)+' bit':>18}")

print("\nfigures written to ./figures/")
