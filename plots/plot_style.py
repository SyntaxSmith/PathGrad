"""Data locations and shared plotting conventions for the paper figures."""

import os
from pathlib import Path

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("PATHGRAD_DATA", ROOT / "data"))
RESULTS = Path(os.environ.get("PATHGRAD_RESULTS", ROOT / "results"))
DOUBLE_WIDTH = 510 * 72 / 72.27
WIDTH = 246 * 72 / 72.27  # REVTeX 4.2 aps,prl,reprint column in PDF points
BLUE, GREY, ORANGE = "#0072B2", "#595959", "#D55E00"
STYLE: dict = {
    "font.sans-serif": ["DejaVu Sans"],
    "font.size": 8,
    "axes.labelsize": 9,
    "axes.linewidth": 0.7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "xtick.major.pad": 2,
    "ytick.major.pad": 2,
    "lines.linewidth": 1.15,
    "legend.frameon": False,
    "legend.borderaxespad": 0,
    "legend.borderpad": 0,
    "legend.handletextpad": 0.5,
    "legend.handlelength": 1.8,
    "legend.columnspacing": 1.5,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
}


def table(path: str) -> np.ndarray:
    return np.genfromtxt(
        DATA / path, names=True, delimiter=",", dtype=None, encoding="utf8"
    )


def axes(fig: Figure, x: float, y: float, w: float, h: float) -> Axes:
    width, height = fig.get_size_inches() * 72
    return fig.add_axes((x / width, y / height, w / width, h / height))
