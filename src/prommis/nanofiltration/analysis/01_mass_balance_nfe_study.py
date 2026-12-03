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

A second study varies the number of elements in the boundary layer (NFE_zbl) and
membrane (NFE_zm): the balances should still close, and the successive change of
the permeate concentrations with each mesh size indicates how far each mesh is
from converged (compared to the experimental measurement error).

Outputs (written next to this file):
    results/mass_balance_nfe_study.csv, figures/mass_balance_nfe_study.png
    results/mass_balance_nfe_z_study.csv
    figures/mass_balance_nfe_z_error.png, figures/mass_balance_nfe_selection.png
"""

from itertools import product
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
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
NFE_X_VALUES = [5, 10, 20, 40, 80, 160]
NFE_Z = 10  # boundary layer and membrane thickness elements held fixed

# NFE_z study: joint NFE_zbl = NFE_zm scan over NFE_x, and the full NFE_zbl x NFE_zm
# grid at a few NFE_x
# (NFE_zbl, NFE_zm) pairs followed over NFE_x
Z_PAIRS = [(5, 5), (5, 10), (10, 5), (10, 10), (10, 20), (20, 10), (20, 20)]
Z_SCAN = [5, 10, 20, 40]
Z_SCAN_NFE_X = [10, 40]
Z_FIXED = 10
ORDER = 1  # assumed order of convergence in every direction
ICP_UNCERTAINTY = 0.03  # relative measurement error of the permeate concentrations

FLOWS = {"feed": 12.5, "diafiltrate": 3.75}
CASES = {
    # name: (cations, feed conc, diafiltrate conc)  [mM]
    "NaCl+CaCl2": (
        ["Na", "Ca"],
        {"Na": 200, "Ca": 200, "Cl": 600},
        {"Na": 14, "Ca": 3, "Cl": 20},
    ),
}


def run_study(cases=CASES, nfe_x_values=NFE_X_VALUES, z_meshes=((NFE_Z, NFE_Z),)):
    rows = []
    for name, (cations, feed, diafiltrate) in cases.items():
        conc = {"feed": feed, "diafiltrate": diafiltrate}
        for (nfe_zbl, nfe_zm), nfe_x in product(z_meshes, nfe_x_values):
            # loop through constant guesses until the surrogates are re-fit
            start = perf_counter()
            m, info = build_and_solve(
                cations,
                FLOWS,
                conc,
                nfe_x=nfe_x,
                nfe_zbl=nfe_zbl,
                nfe_zm=nfe_zm,
                use_surrogates=False,
            )
            row = {
                "case": name,
                "nfe_x": nfe_x,
                "nfe_zbl": nfe_zbl,
                "nfe_zm": nfe_zm,
                "solve_time": perf_counter() - start,  # includes failed attempts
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
        df[f"pct_change_{col}"] = (
            df.groupby(["case", "nfe_zbl", "nfe_zm"])[col].pct_change() * 100
        )
    return df


def plot_nfe_x_study(df, fname):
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


def run_nfe_z_study(cases=CASES):
    """Selected (NFE_zbl, NFE_zm) pairs over NFE_x, plus the full z grid at a few NFE_x.

    The pairs follow the NFE_x dependence for a few z meshes. The grid (every
    combination of Z_SCAN) isolates the NFE_zbl and NFE_zm dependence at two NFE_x. The
    NFE_x values of the grid are skipped for the pairs because the grid already
    contains every pair there. The finest mesh (about 2 GB of memory and a couple of
    minutes) and its next coarser neighbours in each direction give the limit.
    """
    x_pairs = [x for x in NFE_X_VALUES if x not in Z_SCAN_NFE_X]
    pairs = run_study(cases, x_pairs, Z_PAIRS)
    grid = run_study(cases, Z_SCAN_NFE_X, list(product(Z_SCAN, Z_SCAN)))
    # finest mesh and the next coarser mesh of each direction (for the extrapolation)
    x_fine, z_fine = max(NFE_X_VALUES), max(Z_SCAN)
    finest = [
        run_study(cases, [x_fine], [(z_fine, z_fine), (z_fine, z_fine // 2)]),
        run_study(cases, [x_fine], [(z_fine // 2, z_fine)]),
        run_study(cases, [x_fine // 2], [(z_fine, z_fine)]),
    ]
    df = pd.concat([pairs, grid, *finest]).sort_values(
        ["case", "nfe_zbl", "nfe_zm", "nfe_x"]
    )
    # percent changes only make sense along the NFE_x scan, so they are not kept
    return df.drop(columns=[c for c in df if c.startswith("pct_change")])


def successive_changes(x, y):
    """|y_coarse - y_fine| between each mesh and its half-size neighbour.

    This is the absolute error epsilon of Meana-Fernandez et al. (2019), eq. (7).

    x: NFE of each mesh of one series (ascending); y: the result on each mesh. A
    change is only returned where the coarser neighbour has half as many elements
    (refinement ratio r = 2), so all changes are comparable. It is returned at the
    NFE of the finer mesh.
    """
    x, y = np.asarray(x), np.asarray(y)
    # entry i + 1 is a finer mesh if entry i has half as many elements
    is_finer = x[1:] == 2 * x[:-1]
    fine = np.flatnonzero(is_finer) + 1  # positions of the finer meshes
    coarse = fine - 1  # positions of their half-size neighbours
    return x[fine], np.abs(y[coarse] - y[fine])


def plot_closure(ax, df):
    """Closure error of every solve in the NFE_z study."""
    scans = {  # marker: selection of the rows belonging to each scan
        "o": df["nfe_zbl"] == df["nfe_zm"],
        "^": df["nfe_zm"] == Z_FIXED,
        "s": df["nfe_zbl"] == Z_FIXED,
    }
    labels = {  # what is varied and what the other NFE_z is fixed to
        "o": r"NFE$_{zbl}$ = NFE$_{zm}$",
        "^": rf"NFE$_{{zbl}}$ varies, NFE$_{{zm}}$ = {Z_FIXED}",
        "s": rf"NFE$_{{zm}}$ varies, NFE$_{{zbl}}$ = {Z_FIXED}",
    }
    comps = [c[len("abs_error_") :] for c in df if c.startswith("abs_error_")]
    comps = [c for c in comps if c in SOLUTE_COLORS]
    for marker, rows in scans.items():
        for comp in comps:
            ax.loglog(
                df.loc[rows, "nfe_x"],
                df.loc[rows, f"abs_error_{comp}"].abs().clip(lower=1e-14),
                marker,
                color=SOLUTE_COLORS[comp],
                alpha=0.5,
            )
    leg = ax.legend(
        handles=[
            Line2D([], [], color=SOLUTE_COLORS[c], ls="", marker="o", label=c)
            for c in comps
        ],
        title="component",
        frameon=False,
        loc="center left",
        bbox_to_anchor=(0, 0.4),
    )
    ax.add_artist(leg)
    ax.legend(
        handles=[
            Line2D([], [], color="k", ls="", marker=m, label=l)
            for m, l in labels.items()
        ],
        title=r"NFE$_z$ varied",
        frameon=False,
        loc="center right",
        bbox_to_anchor=(1, 0.4),
    )
    ax.set_xlabel(r"NFE$_x$ [-]")
    ax.set_ylabel("|Balance error| [mol/h]")
    set_plain_ticks(ax, "x", sorted(df["nfe_x"].unique()))


def plot_successive_change(ax, df):
    """Change of each permeate concentration from the half-size mesh, per direction.

    The change does not depend on the other directions' meshes (checked in the data),
    so one representative curve per direction is drawn: NFE_x with the z meshes at
    Z_FIXED, and NFE_zbl and NFE_zm at the finest NFE_x of the z grid.
    """
    x_fine = Z_SCAN_NFE_X[-1]
    directions = {  # label: (column, rows of the curve)
        rf"NFE$_x$ varies, NFE$_{{zbl}}$ = NFE$_{{zm}}$ = {Z_FIXED}": (
            "nfe_x",
            (df["nfe_zbl"] == Z_FIXED) & (df["nfe_zm"] == Z_FIXED),
        ),
        rf"NFE$_{{zbl}}$ varies, NFE$_x$ = {x_fine}, NFE$_{{zm}}$ = {Z_FIXED}": (
            "nfe_zbl",
            (df["nfe_x"] == x_fine) & (df["nfe_zm"] == Z_FIXED),
        ),
        rf"NFE$_{{zm}}$ varies, NFE$_x$ = {x_fine}, NFE$_{{zbl}}$ = {Z_FIXED}": (
            "nfe_zm",
            (df["nfe_x"] == x_fine) & (df["nfe_zbl"] == Z_FIXED),
        ),
    }
    colors = plt.cm.viridis(np.linspace(0.1, 0.8, len(directions)))
    styles = dict(zip(permeate_cations(df), ["o-", "s--"]))
    finest = df.sort_values(["nfe_x", "nfe_zbl", "nfe_zm"]).iloc[-1]
    ticks = set()
    for color, (xcol, rows) in zip(colors, directions.values()):
        g = df[rows].sort_values(xcol)
        for k, style in styles.items():
            x, dy = successive_changes(g[xcol], g[f"permeate_conc_{k}"])
            ax.loglog(x, dy, style, color=color, alpha=0.8)
            ticks.update(x)
    for k, style in styles.items():  # experimental (ICP) uncertainty
        ref = ICP_UNCERTAINTY * finest[f"permeate_conc_{k}"]
        ax.axhline(ref, color="k", ls=":")
        ax.text(
            0.02,
            ref * 1.1,
            f"{k}: {ICP_UNCERTAINTY:.0%} ICP error",
            transform=ax.get_yaxis_transform(),
            va="bottom",
        )
    leg = ax.legend(
        handles=[
            Line2D([], [], color=c, label=label) for c, label in zip(colors, directions)
        ],
        frameon=False,
        loc="center right",
        bbox_to_anchor=(1, 0.8),
    )
    ax.add_artist(leg)
    ax.legend(
        handles=[
            Line2D([], [], color="k", ls=style[1:], marker=style[0], label=k)
            for k, style in styles.items()
        ],
        frameon=False,
        loc="upper right",
        bbox_to_anchor=(1, 0.72),
    )
    ax.set_xlabel("Varied NFE [-]")
    ax.set_ylabel(r"|$\Delta$ permeate concentration| [mM]")
    set_plain_ticks(ax, "x", sorted(ticks))


def plot_error(df, fname):
    """(a) balance closure and (b) successive change of the permeate concentrations."""
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(2 * PANEL_SIZE[0] + 1, 6))
    plot_closure(axes[0], df)
    plot_successive_change(axes[1], df)
    for ax, letter in zip(axes, "ab"):
        ax.text(0.0, 1.04, f"({letter})", transform=ax.transAxes, fontweight="bold")
    fig.tight_layout()
    save_figure(fig, fname)


def permeate_cations(df):
    return [
        c[len("permeate_conc_") :]
        for c in df.columns
        if c.startswith("permeate_conc_") and c != "permeate_conc_Cl"
    ]


def richardson_extrapolation(
    predicted_conc_perm_fine, predicted_conc_perm_coarse, r=2, p=ORDER
):
    """Estimate of the exact value from a fine and a coarse solution.

    Eq. (10) of Meana-Fernandez et al., Eng. Appl. Comput. Fluid Mech. 13 (2019) 359,
    where the paper's phi_1 is the fine and phi_2 the coarse solution:
    (r**p * fine - coarse) / (r**p - 1) = fine + (fine - coarse) / (r**p - 1),
    the latter being their eq. (5), with the refinement ratio r = h_coarse / h_fine
    (= NFE_fine / NFE_coarse) and the order of convergence p. The paper's eq. (7)-(9)
    fit an apparent p from three meshes; here p = ORDER is assumed, as in eq. (5) (the
    fit gives 1.0 to 1.1 for our data, see the AI usage log).
    """
    return (r**p * predicted_conc_perm_fine - predicted_conc_perm_coarse) / (r**p - 1)


def extrapolated_limit(df, k):
    """Permeate concentration of cation k for infinite NFE_x, NFE_zbl and NFE_zm.

    predicted_conc_perm(nfe_x, nfe_zbl, nfe_zm) is the permeate concentration [mM] of the
    solve with these meshes. Starting from the finest solve, each direction is
    extrapolated separately from its finest and next coarser mesh (the other two
    directions at their finest), and the three corrections are added because the errors
    of the directions add (checked on the z grid: the interaction is about 1e-5 mM).
    """
    x_fine, z_fine = max(df["nfe_x"]), max(Z_SCAN)

    def predicted_conc_perm(nfe_x, nfe_zbl, nfe_zm):
        rows = (
            (df["nfe_x"] == nfe_x)
            & (df["nfe_zbl"] == nfe_zbl)
            & (df["nfe_zm"] == nfe_zm)
        )
        return df.loc[rows, f"permeate_conc_{k}"].iloc[0]

    finest = predicted_conc_perm(x_fine, z_fine, z_fine)
    coarser = [  # next coarser mesh of NFE_x, NFE_zm and NFE_zbl
        predicted_conc_perm(x_fine // 2, z_fine, z_fine),
        predicted_conc_perm(x_fine, z_fine, z_fine // 2),
        predicted_conc_perm(x_fine, z_fine // 2, z_fine),
    ]
    return finest + sum(
        richardson_extrapolation(finest, coarse) - finest for coarse in coarser
    )


def plot_selection(df, fname):
    """Signed error of the permeate concentrations against the extrapolated limit."""
    apply_style()
    cations = permeate_cations(df)
    zm_values = sorted({zm for _, zm in Z_PAIRS})
    zbl_values = sorted({zbl for zbl, _ in Z_PAIRS})
    colors = dict(zip(zm_values, plt.cm.viridis(np.linspace(0.1, 0.8, len(zm_values)))))
    # nested ("bull's eye") markers for NFE_zbl so that overlapping curves stay visible
    sizes = dict(zip(zbl_values, np.linspace(16, 6, len(zbl_values))))
    hollow = {z: z != zbl_values[-1] for z in zbl_values}
    fig, axes = plt.subplots(
        len(cations) + 1,
        1,
        figsize=(1.4 * PANEL_SIZE[0], (len(cations) + 1) * PANEL_SIZE[1]),
        sharex=True,
    )
    for ax, k in zip(axes, cations):
        limit = extrapolated_limit(df, k)
        # ICP error of the best estimate of the model value (the extrapolated limit)
        for frac, alpha in [(ICP_UNCERTAINTY, 0.1), (0.1 * ICP_UNCERTAINTY, 0.2)]:
            ax.axhspan(-frac * limit, frac * limit, color="k", alpha=alpha, lw=0)
        ax.axhline(0, color="k", lw=1)
        ax.set_ylabel(rf"{k} permeate $-$ limit [mM]")
    for zbl, zm in Z_PAIRS:
        g = df[(df["nfe_zbl"] == zbl) & (df["nfe_zm"] == zm)].sort_values("nfe_x")
        kwargs = dict(
            color=colors[zm],
            marker="o",
            ms=sizes[zbl],
            mfc="none" if hollow[zbl] else colors[zm],
            mew=2,
            alpha=0.8,
        )
        for ax, k in zip(axes, cations):
            ax.semilogx(
                g["nfe_x"],
                g[f"permeate_conc_{k}"] - extrapolated_limit(df, k),
                **kwargs,
            )
        axes[-1].loglog(g["nfe_x"], g["solve_time"], **kwargs)
    axes[0].add_artist(
        axes[0].legend(
            handles=[Line2D([], [], color=c, label=zm) for zm, c in colors.items()],
            title=r"NFE$_{zm}$",
            frameon=False,
            loc="upper right",
        )
    )
    axes[0].legend(
        handles=[
            Line2D(
                [],
                [],
                color="k",
                ls="",
                marker="o",
                ms=sizes[zbl],
                mfc="none" if hollow[zbl] else "k",
                mew=2,
                label=zbl,
            )
            for zbl in zbl_values
        ],
        title=r"NFE$_{zbl}$",
        frameon=False,
        loc="upper center",
    )
    axes[-1].set_ylabel("Solve time [s]")
    axes[-1].set_xlabel(r"NFE$_x$ [-]")
    set_plain_ticks(axes[-1], "x", sorted(df["nfe_x"].unique()))
    fig.tight_layout()
    save_figure(fig, fname)


if __name__ == "__main__":
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "figures").mkdir(exist_ok=True)
    df = run_study()
    df.to_csv(HERE / "results" / "mass_balance_nfe_study.csv", index=False)
    plot_nfe_x_study(df, HERE / "figures" / "mass_balance_nfe_study")
    print(df.T.to_string())

    df_z = run_nfe_z_study()
    df_z.to_csv(HERE / "results" / "mass_balance_nfe_z_study.csv", index=False)
    plot_error(df_z, HERE / "figures" / "mass_balance_nfe_z_error")
    plot_selection(df_z, HERE / "figures" / "mass_balance_nfe_selection")
