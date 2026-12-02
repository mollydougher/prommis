#####################################################################################################
# “PrOMMiS” was produced under the DOE Process Optimization and Modeling for Minerals Sustainability
# (“PrOMMiS”) initiative, and is copyright (c) 2023-2026 by the software owners: The Regents of the
# University of California, through Lawrence Berkeley National Laboratory, et al. All rights reserved.
# Please see the files COPYRIGHT.md and LICENSE.md for full copyright and license information.
#####################################################################################################
"""
PRELIMINARY (not part of the main analysis): compare the previous, non-conservative
discretization of the cation mole balance with the conservative one used now.

The old discretization is the PR-branch commit ``OLD_COMMIT``. Its source is taken
from git history (extracted with ``git archive`` into a temporary folder together
with a copy of the analysis folder; each solve runs in a subprocess that imports
``prommis`` from there), so the working tree and the installed package are not
changed. The conservative results are read from the main study's CSV
(``../results/mass_balance_nfe_study.csv``), or computed if it does not exist.

Outputs (written next to this file):
    results/old_vs_conservative_discretization.csv
    figures/old_vs_conservative_discretization.png
"""

import contextlib
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from prommis.nanofiltration.analysis.build_model import (
    DEFAULT_DM_OVER_L,
    DEFAULT_PHI,
    DEFAULT_WATER_FLUX,
    FAILURES,
    closure_metrics,
    outlet_quantities,
)
from prommis.nanofiltration.analysis.figure_style import (
    PANEL_SIZE,
    SOLUTE_COLORS,
    apply_style,
    save_figure,
    set_plain_ticks,
)

HERE = Path(__file__).parent
# PR-branch tip: last commit before the conservative discretization
OLD_COMMIT = "e49bec3"

# the main study script starts with a digit, so it is loaded by path
_spec = importlib.util.spec_from_file_location(
    "mass_balance_nfe_study", HERE.parent / "01_mass_balance_nfe_study.py"
)
study = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(study)


def solve_old_discretization(cations, conc, nfe_x):
    """
    Solve one case with the old unit model (surrogate initialization) and return
    its closure errors and outlet quantities. Must run in a process where
    ``prommis`` is imported from the ``OLD_COMMIT`` source tree.
    """
    from prommis.nanofiltration import diafiltration_flowsheet_two_salt as flowsheet

    phi = {k: DEFAULT_PHI[k] for k in cations + ["Cl"]}
    for initial_pressure in (None, 10, 5):  # the start can decide convergence
        try:
            m = flowsheet.build_flowsheet_model(
                cations,
                ["Cl"],
                study.FLOWS,
                conc,
                True,
                nfe_x,
                study.NFE_Z,
                study.NFE_Z,
                phi,
                DEFAULT_DM_OVER_L,
            )
            flowsheet.fix_variables(m, study.FLOWS, conc)
            if initial_pressure is not None:
                m.fs.membrane.applied_pressure.fix(initial_pressure)
            flowsheet.add_and_connect_streams(m)
            with contextlib.redirect_stdout(io.StringIO()):  # silence the solver
                m.fs.membrane.default_initializer(multiplier_H_feed=1.2).initialize(
                    m.fs.membrane
                )
                flowsheet.solve_model(m)
                flowsheet.set_water_flux_target(m, flux_target=DEFAULT_WATER_FLUX)
                flowsheet.solve_model(m)
            break
        except FAILURES:
            continue
    else:
        return {"converged": False}
    row = {"converged": True, "initial_pressure": initial_pressure}
    for comp, r in closure_metrics(m).items():
        row[f"abs_error_{comp}"] = r["abs_error"]
    row.update(outlet_quantities(m))
    return row


def run_old_discretization(cases=study.CASES, nfe_x_values=study.NFE_X_VALUES):
    """
    Run the study with the discretization from ``OLD_COMMIT``. The commit's source
    is extracted from git history into a temporary folder (together with this
    analysis folder) and each solve runs in a subprocess that imports ``prommis``
    from there, so the working tree and the installed package are not changed.
    """
    repo = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"],
        cwd=HERE,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    archive = subprocess.run(
        ["git", "archive", OLD_COMMIT, "src"], cwd=repo, capture_output=True, check=True
    ).stdout
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
            tar.extractall(tmp)
        shutil.copytree(
            HERE.parent,
            Path(tmp) / "src" / "prommis" / "nanofiltration" / "analysis",
            ignore=shutil.ignore_patterns("results", "figures", "__pycache__"),
        )
        env = {**os.environ, "PYTHONPATH": str(Path(tmp) / "src")}
        for name, (cations, feed, diafiltrate) in cases.items():
            conc = {"feed": feed, "diafiltrate": diafiltrate}
            for nfe_x in nfe_x_values:
                args = {"cations": cations, "conc": conc, "nfe_x": nfe_x}
                out = subprocess.run(
                    [sys.executable, __file__, "--old-worker", json.dumps(args)],
                    env=env,
                    capture_output=True,
                    text=True,
                    check=True,
                ).stdout
                result = next(
                    line for line in out.splitlines() if line.startswith("RESULT ")
                )
                rows.append(
                    {
                        "case": name,
                        "nfe_x": nfe_x,
                        **json.loads(result[len("RESULT ") :]),
                    }
                )
    return pd.DataFrame(rows)


def extrapolate(df, col):
    # first-order Richardson extrapolation (NFE_x -> infinity) from the two finest meshes
    (n1, f1), (n2, f2) = df.sort_values("nfe_x")[["nfe_x", col]].tail(2).values
    return (n2 / n1 * f2 - f1) / (n2 / n1 - 1)


def plot_comparison(df, df_old, fname):
    """
    Closure error and permeate concentrations for both discretizations
    (solid: conservative, dashed: old).
    """
    apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(2 * PANEL_SIZE[0] + 1, PANEL_SIZE[1]))
    errors = [c for c in df.columns if c.startswith("abs_error_") and "water" not in c]
    for data, style, label in [(df, "o-", "conservative"), (df_old, "s--", "old")]:
        ax1.loglog(
            data["nfe_x"],
            data[errors].abs().max(axis=1).clip(lower=1e-14),
            style,
            color="black",
            label=label,
        )
        for col in [
            c
            for c in data.columns
            if c.startswith("permeate_conc_") and not c.endswith("_Cl")
        ]:
            comp = col.rsplit("_", 1)[-1]
            ax2.semilogx(
                data["nfe_x"],
                data[col],
                style,
                color=SOLUTE_COLORS[comp],
                label=f"{comp} {label}",
            )
    nfe_x_values = sorted(df["nfe_x"].unique())
    for ax, ylabel in [
        (ax1, "Max. balance error [mol/h]"),
        (ax2, "Permeate conc. [mM]"),
    ]:
        ax.set_xlabel(r"NFE$_x$ [-]")
        ax.set_ylabel(ylabel)
        set_plain_ticks(ax, "x", nfe_x_values)
    ax1.legend(frameon=False, title="discretization")
    ax2.legend(frameon=False, ncol=2, loc="center")
    for ax, letter in zip((ax1, ax2), "ab"):
        ax.text(0.0, 1.04, f"({letter})", transform=ax.transAxes, fontweight="bold")
    fig.tight_layout()
    save_figure(fig, fname)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--old-worker":
        # one solve with the old unit model, run by run_old_discretization
        result = solve_old_discretization(**json.loads(sys.argv[2]))
        print("RESULT " + json.dumps(result))
        sys.exit()

    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "figures").mkdir(exist_ok=True)
    main_csv = HERE.parent / "results" / "mass_balance_nfe_study.csv"
    df = pd.read_csv(main_csv) if main_csv.exists() else study.run_study()
    df_old = run_old_discretization()
    df_old.to_csv(
        HERE / "results" / "old_vs_conservative_discretization.csv", index=False
    )
    plot_comparison(df, df_old, HERE / "figures" / "old_vs_conservative_discretization")

    quantities = [
        c
        for c in df.columns
        if c.startswith(("applied", "retentate_conc", "permeate_conc"))
    ]
    limits = pd.DataFrame(
        {
            "conservative": {c: extrapolate(df, c) for c in quantities},
            "old": {c: extrapolate(df_old, c) for c in quantities},
        }
    )
    limits["difference"] = limits["old"] - limits["conservative"]
    limits["difference [%]"] = 100 * limits["difference"] / limits["conservative"]
    print("Extrapolated (NFE_x -> infinity) values:\n", limits.to_string())
