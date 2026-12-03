# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""Centralized publication style.

No LaTeX distribution is installed on this machine (checked: no `latex` /
`pdflatex` on PATH) -- so math labels use matplotlib's built-in mathtext
with the Computer-Modern font set (`mathtext.fontset: cm`), not real LaTeX
rendering, and figures are saved as PDF/SVG (true vector, safe to
`\includegraphics` into a LaTeX document) rather than PGF -- matplotlib's
PGF backend needs a working TeX install for text metrics, which isn't
available here. If a TeX distribution is installed later, PGF export can
be added; claiming it now would be a capability that doesn't actually
work on this setup.

Every experimental condition is distinguished by both color (seaborn's
"colorblind" palette) and marker shape, so figures stay legible in
grayscale printing, not only assuming color reproduction.
"""

from __future__ import annotations

from contextlib import contextmanager

import matplotlib.pyplot as plt
import seaborn as sns

try:
    import scienceplots  # noqa: F401 -- registers the 'science'/'no-latex' styles
    _HAS_SCIENCEPLOTS = True
except ImportError:
    _HAS_SCIENCEPLOTS = False

SYMBOL_ORDER = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
SYMBOL_MARKERS = {"BTCUSDT": "o", "ETHUSDT": "s", "SOLUSDT": "^"}
_PALETTE = sns.color_palette("colorblind", n_colors=len(SYMBOL_ORDER))
SYMBOL_COLORS = dict(zip(SYMBOL_ORDER, _PALETTE))


def marker_for(symbol: str) -> str:
    return SYMBOL_MARKERS.get(symbol, "D")


def color_for(symbol: str):
    if symbol in SYMBOL_COLORS:
        return SYMBOL_COLORS[symbol]
    # Extend the palette deterministically for a symbol not in SYMBOL_ORDER
    # rather than silently reusing an existing color.
    idx = len(SYMBOL_COLORS) + (hash(symbol) % 4)
    return sns.color_palette("colorblind", n_colors=idx + 1)[idx]


_RC_OVERRIDES = {
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "lines.linewidth": 1.4,
    "lines.markersize": 5,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linewidth": 0.5,
    "legend.frameon": False,
    "mathtext.fontset": "cm",
    "savefig.bbox": "tight",
}


@contextmanager
def publication_style():
    """Context manager applying the project's publication style. Use around
    every figure-generating call so all figures share one look:

        with publication_style():
            fig, ax = plt.subplots()
            ...
            fig.savefig(path)
    """
    style_names = ["science", "no-latex"] if _HAS_SCIENCEPLOTS else ["seaborn-v0_8-whitegrid"]
    with plt.style.context(style_names):
        with plt.rc_context(_RC_OVERRIDES):
            yield
