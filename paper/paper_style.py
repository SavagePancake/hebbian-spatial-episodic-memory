"""
Shared look for the paper figures: sizes, colours, and where files are saved.

Figures are drawn at a journal's full page width (7.2 in) in Times New Roman, with text no smaller than 7 pt,
and saved as PNG in figures/paper/.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent          # the repository folder
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))                       # so `import config`, `import world` work
OUT = ROOT / "figures" / "paper"

PAGE_WIDTH = 7.2                                        # inches, two-column journal page

# one colour per meaning, used the same way in every figure
PLACE = "#3C78D8"        # location inputs, place cells
OBJECT = "#E69138"       # object inputs, object cells
MEMORY = "#EDEFF3"       # memory neurons (fill)
LINKS = "#C2185B"        # fast links R, and recall with them
NO_LINKS = "#8C8C8C"     # recall without fast links
OLD_LINKS = "#E3A9C3"    # recall with links from before the episode
INK = "#1A1A1A"
MUTED = "#5F5F5F"
RULE = "#BFBFBF"


def setup():
    plt.rcParams.update({
        # Times New Roman; Liberation Serif and TeX Gyre Termes have the same letter widths
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "Liberation Serif", "TeX Gyre Termes", "STIXGeneral"],
        "mathtext.fontset": "stix",                     # Times-style maths
        "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
        "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlelocation": "left", "axes.titleweight": "normal",
        "xtick.direction": "out", "ytick.direction": "out",
        "legend.frameon": False,
        "savefig.dpi": 400, "savefig.bbox": "tight", "savefig.pad_inches": 0.05,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def panel_letter(ax, letter, dx=-0.08, dy=1.04):
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="right", color=INK)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    fig.savefig(path)
    plt.close(fig)
    print(f"wrote {path.relative_to(ROOT)}")
    return path
