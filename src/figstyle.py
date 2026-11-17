"""
Publication figure mechanics for the HLM benchmark.

Sets the role-mapped font ladder, outward ticks, frameless legends, 300 dpi
output and Type-42 embedded fonts that Journal of Cheminformatics (and most
publishers) expect. Mechanics only - no house palette.

    from figstyle import apply_figure_style, FOCAL, CLASSICAL, DEEP
    apply_figure_style()

Kept in src/ rather than relied on from the session kernel so the repository
reproduces the figures standalone.
"""
from __future__ import annotations


def apply_figure_style(*, frame: str = "open", font: str | None = None,
                       sizes: tuple[int, int, int] = (8, 7, 6),
                       grid: bool = False) -> None:
    """Set matplotlib rcParams for publication output. Call once before plotting.

    frame : 'open' (bottom+left spines) | 'boxed' | 'none'
    sizes : (base, secondary, tick) - titles/axis-labels, legend/annotation, ticks
    """
    import matplotlib as mpl
    if frame not in ("open", "boxed", "none"):
        raise ValueError(f"frame must be 'open'|'boxed'|'none', got {frame!r}")
    base, secondary, tick = sizes
    boxed = frame == "boxed"
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.size": base,
        "axes.labelsize": base,
        "axes.titlesize": base,
        "legend.fontsize": secondary,
        "xtick.labelsize": tick,
        "ytick.labelsize": tick,
        "axes.linewidth": 0.6,
        "xtick.direction": "out", "ytick.direction": "out",
        "xtick.major.size": 3, "ytick.major.size": 3,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "axes.spines.top": boxed, "axes.spines.right": boxed,
        "axes.spines.left": frame != "none", "axes.spines.bottom": frame != "none",
        "axes.grid": bool(grid),
        "legend.frameon": False,
        "figure.dpi": 200,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "axes.titleweight": "normal",
        "axes.titlelocation": "left",
        "axes.labelweight": "normal",
        "lines.linewidth": 1.2,
        "patch.linewidth": 0.6,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        **({"font.sans-serif": [font, "DejaVu Sans"]} if font else {}),
    })


META_GREY = "#8A8A8A"

# One colour per model family, threaded across every figure in the paper.
# Classical families share a blue-green family, deep families a warm family,
# so the ML/DL split is readable before any legend is consulted. The pair that
# carries the headline contrast (RF, the cheap winner; ChemBERTa, the expensive
# loser) is the most saturated in each group. No red/green opposition.
FAMILY_COLOR = {
    "kNN":       "#9EC9C4",
    "LGBM":      "#5FA8A0",
    "RF":        "#1B7F76",
    "SVR":       "#7FB2D6",
    "MLP":       "#F0C27B",
    "GCN":       "#E8954A",
    "DMPNN":     "#C96A2B",
    "ChemBERTa": "#8C3A12",
}
CLASSICAL = ["kNN", "LGBM", "RF", "SVR"]
DEEP = ["MLP", "GCN", "DMPNN", "ChemBERTa"]
KIND_COLOR = {"classical": "#1B7F76", "deep": "#C96A2B"}
