#####################################################################################################
# “PrOMMiS” was produced under the DOE Process Optimization and Modeling for Minerals Sustainability
# (“PrOMMiS”) initiative, and is copyright (c) 2023-2026 by the software owners: The Regents of the
# University of California, through Lawrence Berkeley National Laboratory, et al. All rights reserved.
# Please see the files COPYRIGHT.md and LICENSE.md for full copyright and license information.
#####################################################################################################
"""
Step 3: compare the parameter sweep (02_parameter_sweep.py) with the measured permeate
concentrations. For every (cation, chloride Phi, Dm/l, cation Phi) the residuals of the
measured and predicted permeate concentrations give

    MAE    mean absolute error [mM]
    MAPE   mean absolute percentage error [%]
    RMS z  root mean square of the scaled residuals z = (measured - predicted) / (sigma * measured),
           with the ICP-OES error sigma = 3 % of the measurement (Liu et al., Ind. Eng. Chem.
           Res. 2025, 64, 12111, eqs 33-35); about 1 means the fit is within the measurement error

Outputs (written next to this file):
    results/parameter_sweep_metrics.csv       metrics of every grid point
    results/parameter_sweep_best.csv          best grid point per cation, chloride Phi and metric
    figures/parameter_sweep_{mae,mape,rms_z}.png   heat maps (star = minimum)
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm

from prommis.nanofiltration.analysis.figure_style import (
    PANEL_SIZE,
    apply_style,
    save_figure,
)

HERE = Path(__file__).parent
SIGMA = 0.03  # ICP-OES measurement error, proportional to the measurement
KEYS = ["cation", "cl_phi", "dm_over_l", "cation_phi"]
LABEL = dict(
    fontsize=16, fontweight="bold"
)  # axis labels, column titles, colour bar labels
METRICS = {  # column: (label, file name)
    "mae": ("MAE [mM]", "mae"),
    "mape": ("MAPE [%]", "mape"),
    "rms_z": (r"RMS $\mathbf{z}$ [-]", "rms_z"),
}


def load_sweep():
    df = pd.concat(
        pd.read_csv(f)
        for f in sorted((HERE / "results" / "parameter_sweep").glob("*.csv"))
    )
    return df.reset_index(drop=True)


def compute_metrics(df):
    """Metrics per grid point; unconverged points are counted and make the metrics NaN."""
    rows = []
    for key, g in df.groupby(KEYS):
        cation = key[0]
        predicted = g[f"permeate_conc_{cation}"]
        residual = g["measured_perm"] - predicted
        rows.append(
            dict(
                zip(KEYS, key),
                n_points=len(g),
                n_converged=int(g["converged"].sum()),
                mae=residual.abs().mean(),
                mape=100 * (residual / g["measured_perm"]).abs().mean(),
                rms_z=np.sqrt(((residual / (SIGMA * g["measured_perm"])) ** 2).mean()),
            )
        )
    out = pd.DataFrame(rows)
    out.loc[out["n_converged"] < out["n_points"], list(METRICS)] = np.nan
    return out


def best_points(metrics):
    """Grid point with the smallest value of each metric, and whether it lies on the grid edge."""
    rows = []
    for (cation, cl_phi), g in metrics.groupby(["cation", "cl_phi"]):
        phis, dml = sorted(g["cation_phi"].unique()), sorted(g["dm_over_l"].unique())
        for metric in METRICS:
            best = g.loc[g[metric].idxmin()]
            rows.append(
                dict(
                    cation=cation,
                    cl_phi=cl_phi,
                    metric=metric,
                    value=best[metric],
                    cation_phi=best["cation_phi"],
                    dm_over_l=best["dm_over_l"],
                    on_edge=best["cation_phi"] in (phis[0], phis[-1])
                    or best["dm_over_l"] in (dml[0], dml[-1]),
                )
            )
    return pd.DataFrame(rows)


def find_minimums(df):
    """Annotation table (as in DATA_comparison_analysis.py): a star and the value at the minimum."""
    df_min = pd.DataFrame("", index=df.index, columns=df.columns)
    df_min.at[df.stack().idxmin()] = f"★\n{df.min().min():.2g}"
    return df_min


def plot_data(df, df_min, ax, cbar_ax, norm, yticklabels=False, xticklabels=False):
    """Heat map of one panel as in DATA_comparison_analysis.py (viridis colours)."""
    image = ax.imshow(
        df.values, norm=norm, cmap="viridis_r", aspect="auto", origin="lower"
    )
    ax.set_xticks(
        range(df.shape[1]), [f"{c:g}" for c in df.columns] if xticklabels else []
    )
    ax.set_yticks(
        range(df.shape[0]), [f"{p:g}" for p in df.index] if yticklabels else []
    )
    for (r, c), text in np.ndenumerate(df_min.values):
        if text:  # black text on light cells, white on dark ones
            red, green, blue, _ = image.cmap(norm(df.values[r, c]))
            light = 0.299 * red + 0.587 * green + 0.114 * blue > 0.5
            ax.text(
                c,
                r,
                text,
                ha="center",
                va="center",
                color="k" if light else "w",
                fontsize=12,
                fontweight="bold",
            )
    ax.figure.colorbar(image, cax=cbar_ax)


def plot_heat_maps(metrics, metric, fname):
    """Rows: cation; columns: chloride Phi; one colour bar per cation (last column)."""
    apply_style()
    cations = [c for c in ("Na", "Ca", "La") if c in set(metrics["cation"])]
    cl_phis = sorted(metrics["cl_phi"].unique())
    fig, axes = plt.subplots(
        len(cations),
        len(cl_phis) + 1,
        figsize=(PANEL_SIZE[0] * len(cl_phis) / 1.2, PANEL_SIZE[1] * len(cations)),
        gridspec_kw={"width_ratios": [*[1] * len(cl_phis), 0.05]},
    )
    for i, cation in enumerate(cations):
        # common colour scale along the row so the chloride Phi values can be compared
        values = metrics.loc[metrics["cation"] == cation, metric].dropna()
        norm = LogNorm(vmin=values.min(), vmax=values.max())
        cbar_ax = axes[i, -1]
        for j, cl_phi in enumerate(cl_phis):
            ax = axes[i, j]
            g = metrics[(metrics["cation"] == cation) & (metrics["cl_phi"] == cl_phi)]
            df = g.pivot(index="cation_phi", columns="dm_over_l", values=metric)
            plot_data(
                df,
                find_minimums(df),
                ax,
                cbar_ax,
                norm,
                yticklabels=j == 0,
                xticklabels=i == len(cations) - 1,
            )
            ax.set_xlabel(
                (
                    r"$\mathbf{D_m}$/$\mathbf{l}$ [$\mu$m/s]"
                    if i == len(cations) - 1
                    else ""
                ),
                **LABEL,
            )
            ax.set_ylabel(rf"$\mathbf{{\phi_{{{cation}}}}}$" if j == 0 else "", **LABEL)
            if i == 0:
                ax.set_title(rf"$\mathbf{{\Phi_{{Cl}}}}$ = {cl_phi:g}", **LABEL)
        cbar_ax.set_ylabel(METRICS[metric][0], labelpad=12, **LABEL)
    fig.tight_layout()
    save_figure(fig, fname)


if __name__ == "__main__":
    metrics = compute_metrics(load_sweep())
    metrics.to_csv(HERE / "results" / "parameter_sweep_metrics.csv", index=False)
    best = best_points(metrics)
    best.to_csv(HERE / "results" / "parameter_sweep_best.csv", index=False)
    print(best.to_string(index=False))
    for metric, (_, name) in METRICS.items():
        plot_heat_maps(metrics, metric, HERE / "figures" / f"parameter_sweep_{name}")
