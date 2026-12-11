#####################################################################################################
# “PrOMMiS” was produced under the DOE Process Optimization and Modeling for Minerals Sustainability
# (“PrOMMiS”) initiative, and is copyright (c) 2023-2026 by the software owners: The Regents of the
# University of California, through Lawrence Berkeley National Laboratory, et al. All rights reserved.
# Please see the files COPYRIGHT.md and LICENSE.md for full copyright and license information.
#####################################################################################################
"""
Step 4: re-fit the surrogates that guess the partition coefficients (H) and the observed sieving
coefficient (S) when the module is initialized (``plot_Donnan_potentials`` of
``multi_component_analysis.py``). Each single salt (NaCl, CaCl2, LaCl3) is solved at feed cation
concentrations of 10 to 200 mM with the identified parameters (``DEFAULT_PHI``, ``DEFAULT_DM_OVER_L``)
and a fixed water flux, initializing with constant guesses (``use_surrogates=False``). The average
local H on the feed and permeate sides (over the module length) and the overall observed sieving
coefficient are fitted with y = a exp(b x) + c against the feed cation concentration x [mM].

Outputs (written next to this file):
    results/initialization_surrogate_data.csv   one row per solve
    results/initialization_surrogate_fits.csv   a, b, c and RMSE per cation (valence) and quantity
    figures/H_and_S_fitted_surrogates_for_initialization.png

Run options (python 04_initialization_surrogates.py --help): --jobs N processes, --overwrite to
redo solves that are already in the data CSV.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pyomo.environ import value
from scipy.optimize import curve_fit

from prommis.nanofiltration.analysis.build_model import build_and_solve
from prommis.nanofiltration.analysis.figure_style import (
    PANEL_SIZE,
    SOLUTE_COLORS,
    apply_style,
    save_figure,
)

HERE = Path(__file__).parent
DATA_FILE = HERE / "results" / "initialization_surrogate_data.csv"
FITS_FILE = HERE / "results" / "initialization_surrogate_fits.csv"

NFE = dict(nfe_x=40, nfe_zbl=5, nfe_zm=20)
FLOWS = {"feed": 12.5 + 3.75, "diafiltrate": 1e-10}  # m3/h
VALENCE = {"Na": 1, "Ca": 2, "La": 3}
CONCENTRATIONS = [10, 20, 30, 40, 50, 75, 100, 125, 150, 175, 200]  # mM
# initial applied pressure(s) [bar] for cases where the default single-cation rule (20 bar for these La
# feeds) does not converge; found by trying 5, 10, 15 and 30 bar
INITIAL_PRESSURES = {("La", 125): (15,), ("La", 150): (10,), ("La", 175): (10,)}
LABEL = dict(fontsize=16, fontweight="bold")
MARKERS = {"Na": "o", "Ca": "v", "La": "^"}
NAMES = {"Na": "sodium", "Ca": "calcium", "La": "lanthanum"}

# initial guesses of a, b and c of y = a exp(b x) for the regression of each quantity (in figure order)
REGRESSION_GUESSES = {
    "S_obs": [-3, -0.1, 0.3],
    "H_feed": [3, -0.1, 0.3],
    "H_perm": [3, -0.1, 0.3],
}
Y_LABELS = {
    "S_obs": "Observed sieving [-]",
    "H_feed": "Local H, feed side [-]",
    "H_perm": "Local H, permeate side [-]",
}


def inlet(cation, conc):
    """Feed concentrations [mM]; the diafiltrate flow is negligible."""
    return {
        "feed": {cation: conc, "Cl": VALENCE[cation] * conc},
        "diafiltrate": {cation: 1e-10, "Cl": 1e-10},
    }


def calculate_average_local_variable(m, cation, name):
    """Average over the module length (not the inlet) of a local variable."""
    u = m.fs.membrane
    var = getattr(u, name)
    return np.mean(
        [
            value(var[t, x, cation])
            for t in u.time
            for x in u.dimensionless_module_length
            if x != 0
        ]
    )


def solve_case(cation, conc):
    """Solve one single-salt case and return its averages."""
    m, info = build_and_solve(
        [cation],
        FLOWS,
        inlet(cation, conc),
        use_surrogates=False,
        initial_pressures=INITIAL_PRESSURES.get((cation, conc), (None,)),
        **NFE,
    )
    row = dict(
        cation=cation,
        valence=VALENCE[cation],
        feed_conc=conc,
        converged=info["converged"],
        attempts=info["attempts"],
    )
    if info["converged"]:
        u = m.fs.membrane
        row.update(
            H_feed=calculate_average_local_variable(
                m, cation, "local_partition_coefficient_feed_side"
            ),
            H_perm=calculate_average_local_variable(
                m, cation, "local_partition_coefficient_permeate_side"
            ),
            S_obs=value(u.overall_observed_sieving_coefficient[u.time.first(), cation]),
        )
    return row


def run_solves(jobs, overwrite):
    """Solve the missing cases (largest valence first) and keep the data CSV up to date."""
    done = pd.DataFrame(columns=["cation", "feed_conc"])
    if DATA_FILE.exists() and not overwrite:
        done = pd.read_csv(DATA_FILE)
    finished = set(zip(done["cation"], done["feed_conc"]))
    tasks = [
        (cation, conc)
        for cation in ("La", "Ca", "Na")
        for conc in CONCENTRATIONS
        if (cation, conc) not in finished
    ]
    rows = [] if overwrite else done.to_dict("records")
    DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(jobs) as pool:
        for future in as_completed([pool.submit(solve_case, *t) for t in tasks]):
            row = future.result()
            rows.append(row)
            print(
                row["cation"],
                row["feed_conc"],
                "converged:",
                row["converged"],
                flush=True,
            )
            pd.DataFrame(rows).to_csv(DATA_FILE, index=False)
    return load_data()


def load_data():
    df = pd.read_csv(DATA_FILE)
    order = {c: i for i, c in enumerate(VALENCE)}
    return df.sort_values(["cation", "feed_conc"], key=lambda s: s.map(order).fillna(s))


def exp_fit(x, a, b, c):
    return a * np.exp(b * x) + c


def fit_surrogates(data):
    """Fit y = a exp(b x) + c for every cation (one per valence) and quantity."""
    rows = []
    for cation, g in data[data["converged"]].groupby("cation", sort=False):
        for quantity, p0 in REGRESSION_GUESSES.items():
            x, y = g["feed_conc"].to_numpy(), g[quantity].to_numpy()
            (a, b, c), _ = curve_fit(exp_fit, x, y, p0=p0, maxfev=10000)
            rows.append(
                dict(
                    cation=cation,
                    valence=VALENCE[cation],
                    quantity=quantity,
                    a=a,
                    b=b,
                    c=c,
                    rmse=np.sqrt(np.mean((exp_fit(x, a, b, c) - y) ** 2)),
                    n_points=len(x),
                )
            )
    return pd.DataFrame(rows)


def plot_surrogates(data, fits, fname):
    """Rows: observed sieving, feed-side H and permeate-side H; one legend."""
    apply_style()
    fig, axes = plt.subplots(
        len(REGRESSION_GUESSES),
        1,
        sharex=True,
        figsize=(PANEL_SIZE[0], PANEL_SIZE[1] * len(REGRESSION_GUESSES)),
    )
    for ax, quantity in zip(axes, REGRESSION_GUESSES):
        for cation, g in data[data["converged"]].groupby("cation", sort=False):
            color = SOLUTE_COLORS[cation]
            ax.plot(
                g["feed_conc"],
                g[quantity],
                MARKERS[cation],
                color=color,
                label=NAMES[cation],
            )
            a, b, c = fits.loc[
                (fits["cation"] == cation) & (fits["quantity"] == quantity),
                ["a", "b", "c"],
            ].iloc[0]
            x = np.linspace(g["feed_conc"].min(), g["feed_conc"].max(), 200)
            ax.plot(x, exp_fit(x, a, b, c), "--", color=color)
        ax.set_ylabel(Y_LABELS[quantity], **LABEL)
    axes[-1].set_xlabel("Cation concentration in feed [mM]", **LABEL)
    axes[0].plot([], [], "k--", label="fit")
    axes[0].legend(loc="best")
    fig.tight_layout()
    save_figure(fig, fname)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    data = run_solves(args.jobs, args.overwrite)
    fits = fit_surrogates(data)
    fits.to_csv(FITS_FILE, index=False)
    plot_surrogates(
        data, fits, HERE / "figures" / "H_and_S_fitted_surrogates_for_initialization"
    )
    print(fits.to_string(index=False))
