#####################################################################################################
# “PrOMMiS” was produced under the DOE Process Optimization and Modeling for Minerals Sustainability
# (“PrOMMiS”) initiative, and is copyright (c) 2023-2026 by the software owners: The Regents of the
# University of California, through Lawrence Berkeley National Laboratory, et al. All rights reserved.
# Please see the files COPYRIGHT.md and LICENSE.md for full copyright and license information.
#####################################################################################################
"""
Step 5: validation of the model with the identified parameters (``DEFAULT_PHI``,
``DEFAULT_DM_OVER_L``) against the measured single-salt NF270 permeate concentrations
(``data_comparison_plots`` of ``multi_component_analysis.py``). The predictions are the solves of
the parameter sweep (02_parameter_sweep.py) at the identified parameters, so no new solves are made.

Outputs (written next to this file):
    figures/permeate_conc_data_comparison_single_salts.png
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from prommis.nanofiltration.analysis.build_model import (
    DEFAULT_DM_OVER_L,
    DEFAULT_PHI,
)
from prommis.nanofiltration.analysis.figure_style import (
    apply_style,
    save_figure,
)

HERE = Path(__file__).parent
SWEEP = HERE / "results" / "parameter_sweep"

CATIONS = ["Na", "Ca", "La"]
# Tol bright colors of the original figure (the yellow of the repo palette is hard to see)
COLORS = {"Na": "#4477AA", "Ca": "#EE6677", "La": "#228833"}
CLOSED_ALPHA = 0.6  # predicted values are closed and transparent, measured values open
MARKERSIZE = 10
MEASURED_MARKER = "s"  # measured values: open squares, predicted values: closed circles
FEED_ERROR = (
    0.0093  # relative error of the measured feed concentration (conductivity probe)
)
PERMEATE_ERROR = 0.03  # relative error of the measured permeate concentration (ICP-OES)
LABEL = dict(fontsize=16, fontweight="bold")


def load_results():
    """Sweep solves at the identified parameters: feed, measured and predicted permeate [mM]."""
    rows = []
    for cation in CATIONS:
        df = pd.read_csv(
            SWEEP
            / f"{cation}_Cl_phi_{DEFAULT_PHI['Cl']:g}_Dm_over_l_{DEFAULT_DM_OVER_L:g}.csv"
        )
        df = df[np.isclose(df["cation_phi"], DEFAULT_PHI[cation])]
        assert df["converged"].all()
        rows.append(
            pd.DataFrame(
                dict(
                    cation=cation,
                    feed=df["feed_conc"],
                    measured=df["measured_perm"],
                    predicted=df[f"permeate_conc_{cation}"],
                )
            )
        )
    return pd.concat(rows)


def plot_comparison(ax, results):
    """Measured (open squares, error bars) and predicted (closed, transparent circles) permeate concentration."""
    for cation, g in results.groupby("cation"):
        color = COLORS[cation]
        ax.plot(
            g["feed"],
            g["predicted"],
            "o",
            color=color,
            alpha=CLOSED_ALPHA,
            markersize=MARKERSIZE,
            zorder=2,
        )
        ax.errorbar(
            g["feed"],
            g["measured"],
            xerr=FEED_ERROR * g["feed"],
            yerr=PERMEATE_ERROR * g["measured"],
            fmt=MEASURED_MARKER,
            markerfacecolor="none",
            markeredgecolor=color,
            color=color,
            markersize=MARKERSIZE,
            elinewidth=0.8,
            capsize=2,
            capthick=0.8,
            zorder=3,
        )


def plot_validation(results, fname):
    apply_style()
    fig, ax = plt.subplots(figsize=(6.4, 5.5))
    inset = ax.inset_axes([0.1, 0.5, 0.45, 0.45])
    inset.set_xlim(3, 23)
    inset.set_ylim(0, 1.1)
    inset.tick_params(labelsize=10)
    for a in (ax, inset):
        plot_comparison(a, results)
    ax.axline((0, 0), slope=1, color="black", linestyle="-", linewidth=1)
    ax.set_xlabel("Feed or Retentate Concentration [mM]", **LABEL)
    ax.set_ylabel("Permeate Concentration [mM]", **LABEL)
    # legend as in the original figure: circles for the cations (color), measured and predicted
    for cation in CATIONS:
        ax.plot(
            [],
            [],
            "o",
            color=COLORS[cation],
            alpha=CLOSED_ALPHA,
            markersize=MARKERSIZE,
            label=cation,
        )
    ax.plot(
        [],
        [],
        MEASURED_MARKER,
        markerfacecolor="none",
        markeredgecolor="black",
        markersize=MARKERSIZE,
        label="measured",
    )
    ax.plot(
        [],
        [],
        "o",
        color="black",
        alpha=CLOSED_ALPHA,
        markersize=MARKERSIZE,
        label="predicted",
    )
    ax.legend(loc="lower right", ncol=2)
    fig.tight_layout()
    save_figure(fig, fname)


if __name__ == "__main__":
    plot_validation(
        load_results(), HERE / "figures" / "permeate_conc_data_comparison_single_salts"
    )
