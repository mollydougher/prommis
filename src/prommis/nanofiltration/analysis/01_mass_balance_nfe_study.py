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
    figures/mass_balance_nfe_z_error_<case>.png, figures/mass_balance_nfe_selection.png

Run options (python 01_mass_balance_nfe_study.py --help):
    --studies main z   which studies to run (default both)
    --jobs N           solve N meshes of the NFE_z study at once, in separate processes
    --mem-gb G         keep the estimated memory of the running solves below G (the finest
                       mesh needs about 4 GB)
    --param-scale F    multiply every Phi and Dm/l by F; the outputs get the suffix _phi_dml_xF
"""

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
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
    DEFAULT_DM_OVER_L,
    DEFAULT_PHI,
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
Z_PAIRS = [
    (5, 5),
    (5, 10),
    (10, 5),
    (10, 10),
    (10, 20),
    (20, 10),
    (20, 20),
    (20, 40),
    (40, 20),
    (40, 40),
]
Z_SCAN = [5, 10, 20, 40]
Z_SCAN_NFE_X = [10, 40]
Z_FIXED = 10
Z_FINE = 80  # NFE_zbl and NFE_zm of the finest mesh
# (NFE_x, NFE_zbl, NFE_zm) of the finest mesh, the reference for the other meshes
FINEST = (max(NFE_X_VALUES), Z_FINE, Z_FINE)
# lowest mesh; the scans of one NFE are run with the other two at LOW and at FINEST (bounds)
LOW = (min(NFE_X_VALUES), min(Z_SCAN), min(Z_SCAN))
MESH_COLUMNS = ["nfe_x", "nfe_zbl", "nfe_zm"]
SCANS = [NFE_X_VALUES, [*Z_SCAN, Z_FINE], [*Z_SCAN, Z_FINE]]  # meshes of each NFE
# differences from the finest mesh, relative to its permeate concentration, that count as
# converged (wide, tight)
TOLERANCES = [1e-3, 1e-4]

FLOWS = {"feed": 12.5, "diafiltrate": 3.75}
CASES = {
    # name: (cations, feed conc, diafiltrate conc)  [mM]
    "NaCl+CaCl2": (
        ["Na", "Ca"],
        {"Na": 200, "Ca": 200, "Cl": 600},
        {"Na": 14, "Ca": 3, "Cl": 20},
    ),
}


# NFE_z study: Na and Ca at a low and a high concentration in the combined feeds, i.e. the
# flow-weighted mean of the feed and the diafiltrate; the feed concentrations give it
DIAFILTRATE = {"Na": 14, "Ca": 3, "Cl": 20}


def feed_for_combined(conc):
    """Feed concentrations [mM] that give `conc` of each cation in the combined feeds."""
    feed = {
        k: (conc * sum(FLOWS.values()) - DIAFILTRATE[k] * FLOWS["diafiltrate"])
        / FLOWS["feed"]
        for k in ("Na", "Ca")
    }
    return {**feed, "Cl": feed["Na"] + 2 * feed["Ca"]}


Z_CASES = {
    f"NaCl+CaCl2 {c} mM": (["Na", "Ca"], feed_for_combined(c), DIAFILTRATE)
    for c in (50, 200)  # low and high
}


def run_study(
    cases=CASES,
    nfe_x_values=NFE_X_VALUES,
    z_meshes=((NFE_Z, NFE_Z),),
    param_scale=1.0,
):
    """Solve every case on every mesh; `param_scale` multiplies all Phi and Dm/l."""
    phi = {k: param_scale * v for k, v in DEFAULT_PHI.items()}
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
                phi=phi,
                dm_over_l=param_scale * DEFAULT_DM_OVER_L,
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


def nfe_z_meshes():
    """(NFE_x, NFE_zbl, NFE_zm) of every solve of the NFE_z study.

    The pairs of Z_PAIRS follow the NFE_x dependence for a few z meshes. The grid (every
    combination of Z_SCAN) isolates the NFE_zbl and NFE_zm dependence at two NFE_x; it
    already contains every pair at those NFE_x. The scan of each NFE with the other two
    at LOW and at FINEST bounds the dependence on the other NFEs. FINEST, the reference for
    the rest, is the largest mesh of the scans.
    """
    x_pairs = [x for x in NFE_X_VALUES if x not in Z_SCAN_NFE_X]
    meshes = {(x, *pair) for x in x_pairs for pair in Z_PAIRS}
    meshes |= {(x, *z) for x in Z_SCAN_NFE_X for z in product(Z_SCAN, Z_SCAN)}
    meshes |= {
        tuple(v if i == d else b for i, b in enumerate(bound))
        for d, values in enumerate(SCANS)
        for bound in (LOW, FINEST)
        for v in values
    }
    return sorted(meshes)


def mesh_memory_gb(nfe_x, nfe_zbl, nfe_zm):
    """Rough memory of one solve, from (160, 40, 40) ~ 2.2 GB and (80, 80, 80) ~ 2.1 GB."""
    return 1.7e-4 * nfe_x * (nfe_zbl + nfe_zm)


def solve_mesh(task):
    name, case, x, zbl, zm, param_scale = task
    return run_study({name: case}, [x], [(zbl, zm)], param_scale)


def run_tasks(tasks, jobs=1, mem_gb=None):
    """Results of `solve_mesh` for each task, in the order of the tasks.

    With `jobs` > 1 the tasks run in separate processes, largest mesh first, never more than
    `jobs` at once and (if `mem_gb` is given) never with more than `mem_gb` of estimated memory
    in use, unless a single task needs more.
    """
    if jobs == 1:
        return [solve_mesh(t) for t in tasks]
    order = sorted(range(len(tasks)), key=lambda i: -mesh_memory_gb(*tasks[i][2:5]))
    limit = np.inf if mem_gb is None else mem_gb
    running, results, used = {}, {}, 0.0
    with ProcessPoolExecutor(jobs) as pool:
        while order or running:
            while order and len(running) < jobs:
                need = mesh_memory_gb(*tasks[order[0]][2:5])
                if running and used + need > limit:
                    break  # wait for memory so that the large meshes are not starved
                i = order.pop(0)
                running[pool.submit(solve_mesh, tasks[i])] = (i, need)
                used += need
            done, _ = wait(running, return_when=FIRST_COMPLETED)
            for f in done:
                i, need = running.pop(f)
                used -= need
                results[i] = f.result()
    return [results[i] for i in range(len(tasks))]


def run_nfe_z_study(cases=Z_CASES, param_scale=1.0, jobs=1, mem_gb=None):
    """Every mesh of `nfe_z_meshes` for every case, without percent changes."""
    tasks = [
        (name, case, x, zbl, zm, param_scale)
        for name, case in cases.items()
        for x, zbl, zm in nfe_z_meshes()
    ]
    df = pd.concat(run_tasks(tasks, jobs, mem_gb))
    # percent changes only make sense along the NFE_x scan, so they are not kept
    return df.drop(columns=[c for c in df if c.startswith("pct_change")])


def successive_changes(x, y):
    """|y_coarse - y_fine| between each mesh and its half-size neighbour.

    x: NFE of each mesh of one series (ascending); y: the result on each mesh. A
    change is only returned where the coarser neighbour has half as many elements
    (refinement ratio r = 2), so all changes are comparable. It is returned at the
    NFE of the coarser mesh: the change that doubling from this NFE brings.
    """
    x, y = np.asarray(x), np.asarray(y)
    # entry i + 1 is a finer mesh if entry i has half as many elements
    is_finer = x[1:] == 2 * x[:-1]
    fine = np.flatnonzero(is_finer) + 1  # positions of the finer meshes
    coarse = fine - 1  # positions of their half-size neighbours
    return x[coarse], np.abs(y[coarse] - y[fine])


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
    ax.set_ylim(bottom=5e-15)  # room below the data for the legends
    set_plain_ticks(ax, "x", sorted(df["nfe_x"].unique()))


def permeate_cations(df):
    return [
        c[len("permeate_conc_") :]
        for c in df.columns
        if c.startswith("permeate_conc_") and c != "permeate_conc_Cl"
    ]


def plot_change(ax, df, k):
    """Change of the permeate concentration of cation k when an NFE is doubled.

    It is given in percent of the permeate concentration of the finest mesh.

    The x-axis is the NFE before doubling, so a point says how much doubling from
    this NFE changes the result. Each NFE has its own colour; the other two are at LOW
    (solid) or at FINEST (dashed), and the band between the two curves shows how much
    the other NFEs matter.
    """
    labels = [r"NFE$_x$", r"NFE$_{zbl}$", r"NFE$_{zm}$"]
    colors = plt.cm.viridis(np.linspace(0.1, 0.8, len(labels)))
    ticks = set()
    finest = predicted_conc_perm(df, k, *FINEST)
    for d, color in enumerate(colors):
        curves = []
        for bound, style, fill in [(LOW, "o-", color), (FINEST, "s--", "none")]:
            # scan of NFE d with the other two at the bound
            rows = np.all(
                [df[c] == bound[i] for i, c in enumerate(MESH_COLUMNS) if i != d],
                axis=0,
            )
            g = df[rows].sort_values(MESH_COLUMNS[d])
            x, dy = successive_changes(g[MESH_COLUMNS[d]], g[f"permeate_conc_{k}"])
            dy = 100 * dy / finest
            ax.loglog(x, dy, style, color=color, mfc=fill, alpha=0.8)
            curves.append(dy)
            ticks.update(x)
        ax.fill_between(x, *curves, color=color, alpha=0.15, lw=0)
    for tol in TOLERANCES:
        ax.axhline(100 * tol, color="k", ls=":")
        ax.text(
            0.55,
            100 * tol * 1.1,
            f"tolerance {100 * tol:g} %",
            transform=ax.get_yaxis_transform(),
        )
    leg = ax.legend(
        handles=[
            Line2D([], [], color=c, label=label) for c, label in zip(colors, labels)
        ],
        title="NFE doubled",
        frameon=False,
        loc="upper right",
    )
    ax.add_artist(leg)
    ax.legend(
        handles=[
            Line2D([], [], color="k", ls="-", marker="o", label=f"others at {LOW[0]}"),
            Line2D(
                [],
                [],
                color="k",
                ls="--",
                marker="s",
                mfc="none",
                label=rf"others at NFE$_x$ = {FINEST[0]}, NFE$_z$ = {FINEST[1]}",
            ),
        ],
        title="NFE held",
        frameon=False,
        loc="lower right",
        bbox_to_anchor=(1, 0.15),
    )
    ax.set_xlabel("NFE before doubling [-]")
    set_plain_ticks(ax, "x", sorted(ticks))


def plot_error(df, fname):
    """(a) balance closure and (b, c) change of the permeate concentrations."""
    apply_style()
    cations = permeate_cations(df)
    fig, axes = plt.subplots(1, 1 + len(cations), figsize=((1 + len(cations)) * 6.5, 6))
    plot_closure(axes[0], df)
    for ax, k in zip(axes[1:], cations):
        plot_change(ax, df, k)
        ax.text(0.5, 0.96, k, transform=ax.transAxes, ha="center", fontweight="bold")
    axes[1].set_ylabel(r"|$\Delta$ conc.| on doubling [% of finest]")
    ylims = [ax.get_ylim() for ax in axes[1:]]
    axes[2].sharey(axes[1])
    axes[1].set_ylim(min(lo for lo, _ in ylims), 1.5 * max(hi for _, hi in ylims))
    for ax, letter in zip(axes, "abc"):
        ax.text(0.0, 1.04, f"({letter})", transform=ax.transAxes, fontweight="bold")
    fig.tight_layout()
    save_figure(fig, fname)


def predicted_conc_perm(df, k, nfe_x, nfe_zbl, nfe_zm):
    """Permeate concentration [mM] of cation k from the solve with these meshes."""
    rows = (
        (df["nfe_x"] == nfe_x) & (df["nfe_zbl"] == nfe_zbl) & (df["nfe_zm"] == nfe_zm)
    )
    return df.loc[rows, f"permeate_conc_{k}"].iloc[0]


def plot_selection(df, fname, param_scale=1.0):
    """Signed difference of the permeate concentrations from the finest mesh (FINEST).

    The difference is 100 * (mesh - finest) / finest of the outlet permeate concentration, so a
    tolerance band has the same height in every panel but a different size in mM.

    One column per case, in the order of the data.
    """
    apply_style()
    cations = permeate_cations(df)
    cases = list(df["case"].unique())
    zm_values = sorted({zm for _, zm in Z_PAIRS})
    zbl_values = sorted({zbl for zbl, _ in Z_PAIRS})
    colors = dict(zip(zm_values, plt.cm.viridis(np.linspace(0.1, 0.8, len(zm_values)))))
    # nested ("bull's eye") markers for NFE_zbl so that overlapping curves stay visible
    sizes = dict(zip(zbl_values, np.linspace(16, 6, len(zbl_values))))
    hollow = {z: z != zbl_values[-1] for z in zbl_values}
    fig, axes = plt.subplots(
        len(cations) + 1,
        len(cases),
        figsize=(1.1 * PANEL_SIZE[0] * len(cases), (len(cations) + 1) * PANEL_SIZE[1]),
        sharex=True,
        sharey="row",
        squeeze=False,
    )
    for col, case in zip(axes.T, cases):
        dc = df[df["case"] == case]
        # band half-width in mM: the tolerance times the finest-mesh concentration
        band = ", ".join(
            f"{k} {max(TOLERANCES) * predicted_conc_perm(dc, k, *FINEST):.2g}"
            for k in cations
        )
        col[0].set_title(
            f"{case}\n" rf"outer band $\pm${100 * max(TOLERANCES):g} % = {band} mM"
        )
        for ax, k in zip(col, cations):
            # linear within the tightest tolerance, logarithmic beyond it
            ax.set_yscale("symlog", linthresh=100 * min(TOLERANCES))
            for tol, alpha in zip(TOLERANCES, [0.1, 0.2]):
                ax.axhspan(-100 * tol, 100 * tol, color="k", alpha=alpha, lw=0)
            ax.axhline(0, color="k", lw=1)
        for zbl, zm in Z_PAIRS:
            g = dc[(dc["nfe_zbl"] == zbl) & (dc["nfe_zm"] == zm)].sort_values("nfe_x")
            kwargs = dict(
                color=colors[zm],
                marker="o",
                ms=sizes[zbl],
                mfc="none" if hollow[zbl] else colors[zm],
                mew=2,
                alpha=0.8,
            )
            for ax, k in zip(col, cations):
                finest = predicted_conc_perm(dc, k, *FINEST)
                ax.semilogx(
                    g["nfe_x"],
                    100 * (g[f"permeate_conc_{k}"] - finest) / finest,
                    **kwargs,
                )
            col[-1].loglog(g["nfe_x"], g["solve_time"], **kwargs)
        col[-1].set_xlabel(r"NFE$_x$ [-]")
        set_plain_ticks(col[-1], "x", sorted(dc["nfe_x"].unique()))
    for ax, k in zip(axes[:, 0], cations):
        ax.set_ylabel(rf"{k} difference [%]")
    axes[-1, 0].set_ylabel("Solve time [s]")
    fig.supxlabel(
        "difference = 100 (mesh $-$ finest) / finest, of the outlet permeate "
        f"concentration; finest mesh = {FINEST}"
        + (f"; Phi and Dm/l x {param_scale:g}" if param_scale != 1 else ""),
        fontsize=10,
    )
    axes[0, 0].add_artist(
        axes[0, 0].legend(
            handles=[Line2D([], [], color=c, label=zm) for zm, c in colors.items()],
            title=r"NFE$_{zm}$",
            frameon=False,
            loc="lower left",
        )
    )
    axes[0, 0].legend(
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
        loc="lower center",
    )
    fig.tight_layout()
    save_figure(fig, fname)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--studies", nargs="+", choices=["main", "z"], default=["main", "z"]
    )
    parser.add_argument(
        "--jobs", type=int, default=1, help="processes for the NFE_z study"
    )
    parser.add_argument(
        "--mem-gb", type=float, help="memory budget for the running solves"
    )
    parser.add_argument("--param-scale", type=float, default=1.0)
    args = parser.parse_args()
    suffix = "" if args.param_scale == 1 else f"_phi_dml_x{args.param_scale:g}"
    results, figures = HERE / "results", HERE / "figures"
    results.mkdir(exist_ok=True)
    figures.mkdir(exist_ok=True)

    if "main" in args.studies:
        df = run_study(param_scale=args.param_scale)
        df.to_csv(results / f"mass_balance_nfe_study{suffix}.csv", index=False)
        plot_nfe_x_study(df, figures / f"mass_balance_nfe_study{suffix}")
        print(df.T.to_string())

    if "z" in args.studies:
        df_z = run_nfe_z_study(
            param_scale=args.param_scale, jobs=args.jobs, mem_gb=args.mem_gb
        )
        df_z.to_csv(results / f"mass_balance_nfe_z_study{suffix}.csv", index=False)
        plot_selection(
            df_z, figures / f"mass_balance_nfe_selection{suffix}", args.param_scale
        )
        for case in df_z["case"].unique():
            name = case.replace("+", "_").replace(" ", "_")
            plot_error(
                df_z[df_z["case"] == case],
                figures / f"mass_balance_nfe_z_error_{name}{suffix}",
            )
