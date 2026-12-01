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
closure error should sit at solver tolerance for every NFE_x. Because there is
no ground-truth solution, convergence of the outlet quantities is judged by the
percent change from the previous (coarser) NFE_x.

Outputs (written next to this file):
    results/mass_balance_nfe_study.csv
    figures/mass_balance_nfe_study.png
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import NullFormatter, ScalarFormatter

from prommis.nanofiltration.analysis.build_model import (
    build_and_solve,
    closure_metrics,
    outlet_quantities,
)

HERE = Path(__file__).parent
NFE_X_VALUES = [5, 10, 20, 40, 80]
NFE_Z = 10  # boundary layer and membrane thickness elements held fixed
ABS_TOLERANCES = [0.1, 0.01]  # mol/h

FLOWS = {"feed": 12.5, "diafiltrate": 3.75}
CASES = {
    # name: (cations, feed conc, diafiltrate conc)  [mM]
    "LiCl+CoCl2": (
        ["Li", "Co"],
        {"Li": 200, "Co": 200, "Cl": 600},
        {"Li": 14, "Co": 3, "Cl": 20},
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
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    for case, g in df.groupby("case"):
        for col in [
            c for c in g.columns if c.startswith("abs_error_") and "water" not in c
        ]:
            ax1.loglog(g["nfe_x"], g[col].abs().clip(lower=1e-14), "o-", label=col[10:])
        for col in [c for c in g.columns if c.startswith("pct_change_permeate_conc")]:
            ax2.loglog(g["nfe_x"], g[col].abs(), "o-", label=col.rsplit("_", 1)[-1])
        ax2.loglog(
            g["nfe_x"], g["pct_change_applied_pressure"].abs(), "k--", label="pressure"
        )
    for tol in ABS_TOLERANCES:
        ax1.axhline(tol, color="gray", lw=0.8, ls=":")
    ax1.set_xlabel("NFE$_x$")
    ax1.set_ylabel("|absolute component balance error| (mol/h)")
    ax1.legend(title="component", fontsize=7)
    ax2.set_xlabel("NFE$_x$")
    ax2.set_ylabel("|% change from previous NFE$_x$|")
    ax2.legend(title="permeate conc.", fontsize=7)
    # plain tick labels at the NFE_x values (and, for the percent change, at fixed
    # values) so the figure does not depend on matplotlib's log-axis defaults
    for ax in (ax1, ax2):
        ax.set_xticks(sorted(df["nfe_x"].unique()))
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.xaxis.set_minor_formatter(NullFormatter())
    ax2.set_yticks([0.03, 0.05, 0.1, 0.2, 0.5])
    ax2.yaxis.set_major_formatter(ScalarFormatter())
    ax2.yaxis.set_minor_formatter(NullFormatter())
    fig.tight_layout()
    fig.savefig(fname, dpi=300)


if __name__ == "__main__":
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "figures").mkdir(exist_ok=True)
    df = run_study()
    df.to_csv(HERE / "results" / "mass_balance_nfe_study.csv", index=False)
    plot(df, HERE / "figures" / "mass_balance_nfe_study.png")
    print(df.T.to_string())
