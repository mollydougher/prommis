#####################################################################################################
# “PrOMMiS” was produced under the DOE Process Optimization and Modeling for Minerals Sustainability
# (“PrOMMiS”) initiative, and is copyright (c) 2023-2026 by the software owners: The Regents of the
# University of California, through Lawrence Berkeley National Laboratory, et al. All rights reserved.
# Please see the files COPYRIGHT.md and LICENSE.md for full copyright and license information.
#####################################################################################################
"""
Publication-quality figure settings shared by all analysis scripts, following
https://ndcbe.github.io/data-and-computing/notebooks/01/Publication-Quality-Figures.html
(4 x 6.4 in panels, 300 dpi, line width 3, marker size 8, tick labels 15 pt,
bold 16 pt axis labels with units in brackets, inward ticks on all sides,
legend font 10 pt, tight bounding box, PNG output).

The guidelines do not specify a colorblind-friendly palette, so the Okabe-Ito
palette is used (one color per solute).
"""

import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter, ScalarFormatter

PANEL_SIZE = (6.4, 4)  # inches, per panel (the guidelines allow 4 x 4 or 4 x 6.4)
DPI = 300

# Okabe-Ito colorblind-friendly palette
SOLUTE_COLORS = {
    "Li": "#0072B2",
    "Co": "#E69F00",
    "Al": "#009E73",
    "Na": "#0072B2",
    "Ca": "#E69F00",
    "La": "#009E73",
    "Cl": "#CC79A7",
    "pressure": "#000000",
}


def apply_style():
    """
    Set the matplotlib defaults for all figures made afterwards.
    """
    plt.rcParams.update(
        {
            "figure.dpi": DPI,
            "savefig.dpi": DPI,
            "savefig.bbox": "tight",
            "lines.linewidth": 3,
            "lines.markersize": 8,
            "axes.labelsize": 16,
            "axes.labelweight": "bold",
            "xtick.labelsize": 15,
            "ytick.labelsize": 15,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "xtick.minor.visible": True,
            "ytick.minor.visible": True,
            "xtick.minor.top": True,
            "ytick.minor.right": True,
            "legend.fontsize": 10,
        }
    )


def set_plain_ticks(ax, axis, ticks):
    """
    Plain (non-scientific) tick labels at ``ticks`` on a log axis, with no minor
    tick labels, so the labels do not depend on matplotlib's log-axis defaults.
    """
    getattr(ax, f"set_{axis}ticks")(ticks)
    axis_obj = getattr(ax, f"{axis}axis")
    axis_obj.set_major_formatter(ScalarFormatter())
    axis_obj.set_minor_formatter(NullFormatter())


def save_figure(fig, path):
    """
    Save the figure as a PNG (``path`` is given without a suffix).
    """
    fig.savefig(f"{path}.png")
