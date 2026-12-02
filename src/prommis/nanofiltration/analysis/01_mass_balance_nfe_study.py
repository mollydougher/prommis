#####################################################################################################
# “PrOMMiS” was produced under the DOE Process Optimization and Modeling for Minerals Sustainability
# (“PrOMMiS”) initiative, and is copyright (c) 2023-2026 by the software owners: The Regents of the
# University of California, through Lawrence Berkeley National Laboratory, et al. All rights reserved.
# Please see the files COPYRIGHT.md and LICENSE.md for full copyright and license information.
#####################################################################################################
"""
Step 1: closure of the component mole balances and convergence of the outlet
quantities of the multi-component diafiltration unit model as a function of
the number of finite elements in the module-length direction (NFE_x).

The cation mole balance is discretized in conservative form, so the absolute
closure error should sit at round-off level for every NFE_x. Because there is
no ground-truth solution, convergence of the outlet quantities is judged by how
they level off with NFE_x (the percent change from the previous, coarser NFE_x is
also recorded in the CSV).

Outputs (written next to this file):
    results/mass_balance_nfe_study.csv
    figures/mass_balance_nfe_study.png
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from prommis.nanofiltration.analysis.figure_style import (
    PANEL_SIZE,
    SOLUTE_COLORS,
    apply_style,
    save_figure,
    set_plain_ticks,
)
from prommis.nanofiltration.analysis.build_model import (
    build_and_solve,
    closure_metrics,
    outlet_quantities,
)

HERE = Path(__file__).parent
NFE_X_VALUES = [1, 5, 10, 20, 40, 80, 160]
NFE_Z = 10  # boundary layer and membrane thickness elements held fixed

FLOWS = {"feed": 12.5, "diafiltrate": 3.75}
CASES = {
    # name: (cations, feed conc, diafiltrate conc)  [mM]
    "NaCl+CaCl2": (
        ["Na", "Ca"],
        {"Na": 200, "Ca": 200, "Cl": 600},
        {"Na": 14, "Ca": 3, "Cl": 20},
    ),
}


def run_study(cases=CASES, nfe_x_values=NFE_X_VALUES):
    rows = []
    for name, (cations, feed, diafiltrate) in cases.items():
        conc = {"feed": feed, "diafiltrate": diafiltrate}
        for nfe_x in nfe_x_values:
            # loop through constant guesses until the surrogates are re-fit
            m, info = build_and_solve(
                cations,
                FLOWS,
                conc,
                nfe_x=nfe_x,
                nfe_zbl=NFE_Z,
                nfe_zm=NFE_Z,
                use_surrogates=False,
            )
            row = {
                "case": name,
                "nfe_x": nfe_x,
                "converged": info["converged"],
                "attempts": info["attempts"],
                "H_feed_guess": info.get("H_feed_guess"),
                "H_perm_guess": info.get("H_perm_guess"),
                "failures": ",".join(info["failures"]),
            }
            if info["converged"]:
                for comp, r in closure_metrics(m).items():
                    row[f"abs_error_{comp}"] = r["abs_error"]
                row.update(outlet_quantities(m))
            rows.append(row)
    df = pd.DataFrame(rows)
    # percent change of each outlet quantity from the previous NFE_x
    outputs = [
        c
        for c in df.columns
        if c.startswith(("applied", "retentate_conc", "permeate_conc", "overall"))
    ]
    for col in outputs:
        df[f"pct_change_{col}"] = df.groupby("case")[col].pct_change() * 100
    return df


def plot(df, fname):
    apply_style()
    fig = plt.figure(figsize=(2 * PANEL_SIZE[0] + 1, 6))
    gs = fig.add_gridspec(1, 2)
    ax1 = fig.add_subplot(gs[0, 0])
    nfe_x_values = sorted(df["nfe_x"].unique())

    # (a) closure error
    for case, g in df.groupby("case"):
        for col in [
            c for c in g.columns if c.startswith("abs_error_") and "water" not in c
        ]:
            comp = col[len("abs_error_") :]
            ax1.loglog(
                g["nfe_x"],
                g[col].abs().clip(lower=1e-14),
                "o-",
                color=SOLUTE_COLORS[comp],
                label=comp,
            )
    ax1.legend(title="component", frameon=False, loc="lower right")
    ax1.set_xlabel(r"NFE$_x$ [-]")
    ax1.set_ylabel("Absolute balance error [mol/h]")
    set_plain_ticks(ax1, "x", nfe_x_values)

    # (b) outlet concentrations on a broken y-axis: one segment per curve, each
    # clipped to the range of its own data so the levelling off is visible
    cations = [
        c[len("overall_observed_sieving_") :]
        for c in df.columns
        if c.startswith("overall_observed_sieving_")
    ]
    curves = [  # (column, label, line style): retentate then permeate, by cation
        (f"{stream}_conc_{k}", f"{k} {stream}", style)
        for stream, style in [("retentate", "o-"), ("permeate", "s--")]
        for k in cations
    ]
    legend_curves = list(curves)
    curves.sort(key=lambda c: -df[c[0]].max())  # segments from highest to lowest
    inner = gs[0, 1].subgridspec(len(curves), 1, hspace=0.15)
    segments = []
    for i, (col, label, style) in enumerate(curves):
        ax = fig.add_subplot(inner[i], sharex=segments[0] if segments else None)
        comp = col.rsplit("_", 1)[-1]
        for case, g in df.groupby("case"):
            ax.semilogx(g["nfe_x"], g[col], style, color=SOLUTE_COLORS[comp])
        low, high = df[col].min(), df[col].max()
        pad = 0.15 * (high - low)
        ax.set_ylim(low - pad, high + pad)
        ax.yaxis.set_major_locator(MaxNLocator(3))
        if i < len(curves) - 1:  # break marks between segments
            ax.spines["bottom"].set_visible(False)
            ax.tick_params(which="both", bottom=False, labelbottom=False)
        if i > 0:
            ax.spines["top"].set_visible(False)
            ax.tick_params(which="both", top=False)
        for x, y in [(0, 0), (1, 0)] if i < len(curves) - 1 else []:
            ax.plot(
                [x - 0.015, x + 0.015],
                [y - 0.03, y + 0.03],
                transform=ax.transAxes,
                color="k",
                clip_on=False,
                lw=1.5,
            )
        for x, y in [(0, 1), (1, 1)] if i > 0 else []:
            ax.plot(
                [x - 0.015, x + 0.015],
                [y - 0.03, y + 0.03],
                transform=ax.transAxes,
                color="k",
                clip_on=False,
                lw=1.5,
            )
        segments.append(ax)
    set_plain_ticks(segments[-1], "x", nfe_x_values)
    # legend in the empty upper right of the bottom segment (retentate, permeate)
    segments[-1].legend(
        handles=[
            Line2D(
                [],
                [],
                color=SOLUTE_COLORS[col.rsplit("_", 1)[-1]],
                ls=style[1:],
                marker=style[0],
                label=label,
            )
            for col, label, style in legend_curves
        ],
        ncol=2,
        loc="upper right",
        frameon=False,
    )
    segments[-1].set_xlabel(r"NFE$_x$ [-]")
    big = fig.add_subplot(gs[0, 1], frameon=False)  # carries the shared y-label
    big.tick_params(labelcolor="none", top=False, bottom=False, left=False, right=False)
    big.minorticks_off()
    big.set_ylabel("Outlet concentration [mM]", labelpad=45)

    for ax, letter in [(ax1, "a"), (big, "b")]:
        ax.text(0.0, 1.04, f"({letter})", transform=ax.transAxes, fontweight="bold")
    fig.tight_layout()
    save_figure(fig, fname)


if __name__ == "__main__":
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "figures").mkdir(exist_ok=True)
    df = run_study()
    df.to_csv(HERE / "results" / "mass_balance_nfe_study.csv", index=False)
    plot(df, HERE / "figures" / "mass_balance_nfe_study")
    print(df.T.to_string())
