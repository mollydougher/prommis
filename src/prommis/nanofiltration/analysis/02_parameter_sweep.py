#####################################################################################################
# “PrOMMiS” was produced under the DOE Process Optimization and Modeling for Minerals Sustainability
# (“PrOMMiS”) initiative, and is copyright (c) 2023-2026 by the software owners: The Regents of the
# University of California, through Lawrence Berkeley National Laboratory, et al. All rights reserved.
# Please see the files COPYRIGHT.md and LICENSE.md for full copyright and license information.
#####################################################################################################
"""
Step 2: sweep of the cation partition coefficient (Phi), the chloride Phi and Dm/l for the
single-salt NF270 data (NaCl, CaCl2, LaCl3), solving the model at every measured feed
concentration and water flux. The results are compared with the measured permeate
concentrations in a later step.

Each (cation, chloride Phi, Dm/l) is a chain of solves that runs in one process. The first
solve initializes with constant (H, S) guesses (``build_and_solve``); the following ones start
from the previous solution (Phi, feed concentration and water flux are changed in place), and
fall back to the constant guesses if that fails. Phi is stepped through the list and the
concentrations are swept up and down alternately, so neighbouring solves are close.

Outputs (written next to this file), one CSV per chain so that a stopped run can be resumed:
    results/parameter_sweep/<cation>_Cl_phi_<Cl Phi>_Dm_over_l_<Dm/l>.csv

Run options (python 02_parameter_sweep.py --help): --jobs N processes, --cation, --cl-phi,
--dm-over-l to select chains, --verify-every K to also solve every K-th warm-started point
from scratch and record the difference, --overwrite to redo finished chains.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import pandas as pd
from idaes.core.util import DiagnosticsToolbox

from prommis.nanofiltration.analysis.build_model import (
    FAILURES,
    build_and_solve,
    closure_metrics,
    outlet_quantities,
)
from prommis.nanofiltration.diafiltration_flowsheet_two_salt import (
    set_water_flux_target,
    solve_model,
)

HERE = Path(__file__).parent
OUT = HERE / "results" / "parameter_sweep"

NFE = dict(nfe_x=40, nfe_zbl=5, nfe_zm=20)
FLOWS = {"feed": 12.5 + 3.75, "diafiltrate": 1e-10}  # m3/h
VALENCE = {"Na": 1, "Ca": 2, "La": 3}

# measured feed concentration [mM], permeate concentration [mM] and water flux [m3/m2/h]
# (NF270; the lowest-concentration point of each series is not used)
DATA = {
    "Na": dict(
        feed=[
            30.5114,
            43.1343,
            54.5286,
            64.7312,
            74.1947,
            83.0378,
            91.3303,
            98.4631,
            105.1806,
        ],
        perm=[
            7.0040,
            15.3808,
            24.0802,
            32.6817,
            40.8896,
            49.0773,
            57.0895,
            62.5871,
            70.2565,
        ],
        flux=[0.033, 0.031, 0.030, 0.028, 0.026, 0.025, 0.026, 0.023, 0.023],
    ),
    "Ca": dict(
        feed=[
            10.4631,
            15.2044,
            19.6055,
            23.6953,
            27.5362,
            31.0213,
            34.3589,
            37.4959,
            40.3890,
        ],
        perm=[
            2.1731,
            4.8337,
            7.0021,
            8.9125,
            10.8142,
            12.8956,
            14.8202,
            16.4538,
            18.1746,
        ],
        flux=[0.030, 0.026, 0.026, 0.023, 0.022, 0.021, 0.019, 0.019, 0.018],
    ),
    "La": dict(
        feed=[
            4.8072,
            7.0910,
            9.2925,
            11.3234,
            13.5457,
            15.5382,
            17.4718,
            19.3323,
            21.1177,
        ],
        perm=[0.1152, 0.2026, 0.2901, 0.3791, 0.4640, 0.5566, 0.6580, 0.7562, 0.8842],
        flux=[0.030, 0.029, 0.026, 0.022, 0.024, 0.020, 0.019, 0.018, 0.016],
    ),
}

# parameter grids (cation Phi from high to low)
DM_OVER_L = [40, 50, 60, 70, 80]  # um/s
CL_PHI = [0.1, 0.05, 0.01]
CATION_PHI = {
    "Na": [0.75, 0.7, 0.65, 0.6, 0.55, 0.5, 0.45, 0.4, 0.35, 0.3, 0.25, 0.2],
    "Ca": [0.5, 0.45, 0.4, 0.35, 0.3, 0.25, 0.2, 0.15, 0.1, 0.05],
    "La": [0.25, 0.2, 0.15, 0.1, 0.05, 0.01, 0.005, 0.001, 0.0005, 0.0001],
}


def inlet(cation, conc):
    """Feed concentrations [mM]; the diafiltrate flow is negligible."""
    return {
        "feed": {cation: conc, "Cl": VALENCE[cation] * conc},
        "diafiltrate": {cation: 1e-10, "Cl": 1e-10},
    }


def solve_from_scratch(cation, phi, cl_phi, dm_over_l, conc, flux):
    return build_and_solve(
        [cation],
        FLOWS,
        inlet(cation, conc),
        phi={cation: phi, "Cl": cl_phi},
        dm_over_l=dm_over_l,
        water_flux=flux,
        use_surrogates=False,
        **NFE,
    )


def solve_warm(m, cation, phi, conc, flux):
    """Change Phi, the feed concentration and the water flux of a solved model and re-solve."""
    u = m.fs.membrane
    m.fs.properties.non_Donnan_partition_coefficient[cation] = phi
    for t in u.time:
        u.feed_conc_mol_comp[t, cation].fix(conc)
        u.feed_conc_mol_comp[t, "Cl"].fix(VALENCE[cation] * conc)
    m.del_component(m.water_flux_constraint)
    set_water_flux_target(m, flux)
    solve_model(m, tee=False)
    DiagnosticsToolbox(m).assert_no_numerical_warnings()


def chain_points(cation):
    """(Phi, index of the measurement) in order; concentrations up and down alternately."""
    n = len(DATA[cation]["feed"])
    for i, phi in enumerate(CATION_PHI[cation]):
        for j in range(n) if i % 2 == 0 else reversed(range(n)):
            yield phi, j


def run_chain(task):
    cation, cl_phi, dm_over_l, verify_every, overwrite = task
    fname = OUT / f"{cation}_Cl_phi_{cl_phi}_Dm_over_l_{dm_over_l}.csv"
    if fname.exists() and not overwrite:
        return fname.name, "skipped"
    d = DATA[cation]
    m, rows, n_warm = None, [], 0
    for phi, j in chain_points(cation):
        conc, flux = d["feed"][j], d["flux"][j]
        start, method, attempts = perf_counter(), "scratch", None
        if m is not None:
            try:
                solve_warm(m, cation, phi, conc, flux)
                method = "warm"
            except FAILURES:
                m = None
        if m is None:
            m, info = solve_from_scratch(cation, phi, cl_phi, dm_over_l, conc, flux)
            attempts = info["attempts"]
            if not info["converged"]:
                m = None
        row = dict(
            cation=cation,
            cl_phi=cl_phi,
            dm_over_l=dm_over_l,
            cation_phi=phi,
            feed_conc=conc,
            flux=flux,
            measured_perm=d["perm"][j],
            converged=m is not None,
            method=method,
            attempts=attempts,
            solve_time=perf_counter() - start,
        )
        if m is not None:
            row.update(outlet_quantities(m))
            row["max_abs_closure_error"] = max(
                abs(r["abs_error"]) for r in closure_metrics(m).values()
            )
            if method == "warm":
                n_warm += 1
                if verify_every and n_warm % verify_every == 0:
                    ref, info = solve_from_scratch(
                        cation, phi, cl_phi, dm_over_l, conc, flux
                    )
                    if info["converged"]:
                        key = f"permeate_conc_{cation}"
                        ref_value = outlet_quantities(ref)[key]
                        row["verify_rel_diff"] = (row[key] - ref_value) / ref_value
        rows.append(row)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(fname, index=False)
    return fname.name, f"{sum(r['converged'] for r in rows)}/{len(rows)} converged"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--cation", nargs="+", choices=list(DATA), default=list(DATA))
    parser.add_argument("--cl-phi", nargs="+", type=float, default=CL_PHI)
    parser.add_argument("--dm-over-l", nargs="+", type=float, default=DM_OVER_L)
    parser.add_argument("--verify-every", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    # slowest chains (La) first
    tasks = [
        (cation, cl_phi, dm_over_l, args.verify_every, args.overwrite)
        for cation in sorted(args.cation, key=["La", "Ca", "Na"].index)
        for cl_phi in args.cl_phi
        for dm_over_l in args.dm_over_l
    ]
    with ProcessPoolExecutor(args.jobs) as pool:
        for name, status in pool.map(run_chain, tasks):
            print(name, status, flush=True)
