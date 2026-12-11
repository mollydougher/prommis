#####################################################################################################
# “PrOMMiS” was produced under the DOE Process Optimization and Modeling for Minerals Sustainability
# (“PrOMMiS”) initiative, and is copyright (c) 2023-2026 by the software owners: The Regents of the
# University of California, through Lawrence Berkeley National Laboratory, et al. All rights reserved.
# Please see the files COPYRIGHT.md and LICENSE.md for full copyright and license information.
#####################################################################################################
"""
Shared helpers for the multi-component diafiltration analysis: build and solve
a single membrane module, and compute the closure of the component mole balances
and the key outlet quantities. These helpers are used for the mass balance / NFE
study and also for the sensitivity analysis that estimates the model parameters
(Phi and Dm/l).

By default the module is initialized with the concentration-dependent surrogates.
The NFE, parameter and surrogate re-fit analyses instead set ``use_surrogates=False``,
which initializes with constant guesses for the sieving and partition coefficients and
loops through (H_feed, H_perm) pairs until a solve succeeds, so that their results do
not depend on the surrogates. The solves of ``04_initialization_surrogates.py`` are
used to re-fit, and check, the surrogates.

Units: flows in m3/h and concentrations in mol/m3 (mM), so molar flows are
in mol/h.
"""

from itertools import product

import numpy as np
from pyomo.contrib.solver.common.util import NoFeasibleSolutionError
from pyomo.environ import value

from idaes.core.util import DiagnosticsToolbox
from idaes.core.util.exceptions import InitializationError

from prommis.nanofiltration.diafiltration_flowsheet_two_salt import (
    add_and_connect_streams,
    build_flowsheet_model,
    fix_variables,
    set_water_flux_target,
    solve_model,
)

# TODO: DEFAULT_PHI and DEFAULT_DM_OVER_L have not been updated yet; the sensitivity
# analysis needs to be re-run with the corrected (conservative) mass balances
# cations of the same valence share a value (Li = Na, Co = Ca, Al = La)
DEFAULT_PHI = {
    "Li": 0.75,
    "Na": 0.75,
    "Co": 0.4,
    "Ca": 0.4,
    "Al": 0.0001,
    "La": 0.0001,
    "Cl": 0.05,
}
DEFAULT_DM_OVER_L = 60  # um/s
DEFAULT_WATER_FLUX = 0.02  # m3/m2/h (20 LMH)
# constant guess by valence
SIEVING_GUESS = {"Li": 0.8, "Na": 0.8, "Co": 0.5, "Ca": 0.5, "Al": 0.2, "La": 0.2}
# solver and initialization failures that move on to the next guess
FAILURES = (
    InitializationError,
    NoFeasibleSolutionError,
    RuntimeError,
    AssertionError,
    ValueError,  # bad solver status
)


def constant_guess_pairs(cation_list, feed_ionic_strength):
    """
    (H_feed, H_perm) guesses, from high to low, to loop through.
    """
    H_feed_guesses = np.arange(0.2, 4.8, 0.1)
    if ("Na" in cation_list) or ("Li" in cation_list) or feed_ionic_strength >= 650:
        H_perm_guesses = np.arange(0.2, 4.8, 0.1)
    else:
        H_perm_guesses = np.arange(2, 48, 1)
    return np.flip(np.column_stack((H_feed_guesses, H_perm_guesses)), axis=0)


def build_and_solve(
    cation_list,
    inlet_flow_volume,
    inlet_concentration,
    nfe_x=10,
    nfe_zbl=10,
    nfe_zm=10,
    phi=None,
    dm_over_l=DEFAULT_DM_OVER_L,
    water_flux=DEFAULT_WATER_FLUX,
    anion_list=("Cl",),
    include_boundary_layer=True,
    initial_pressures=(None,),
    use_surrogates=True,
    multiplier_H_feed=1.2,
    guess_pairs=None,
    check_numerical_warnings=True,
    stop_at_first=True,
    tee=False,
):
    """
    Build, initialize and solve one module with the average water flux fixed at
    ``water_flux``. The model is rebuilt for every attempt. The initial pressure
    only sets the starting point (None uses the flowsheet's ionic strength rule),
    but can decide whether a solve converges, so ``initial_pressures`` is the
    outer axis of the ladder (each pressure is tried with every guess pair).

    By default (``use_surrogates=True``), makes a single attempt with the
    concentration-dependent surrogates. With ``use_surrogates=False``, loops
    through constant (H_feed, H_perm) guesses (``guess_pairs``, or
    ``constant_guess_pairs`` if None) with sieving guesses by valence until a
    solve succeeds. The numerical warnings check is only applied to the final
    solution. With ``stop_at_first=False``, every (pressure, guess) combination is
    attempted, e.g. to check whether different starts reach different solutions.

    Returns the model of the first successful attempt and a dict with the
    convergence flag, the number of attempts, the successful pressure and guesses,
    the failure type of each failed attempt, and a record of every attempt.
    If no attempt succeeds, the model of the last attempt is returned and
    ``converged`` is False.
    """
    phi = dict(DEFAULT_PHI if phi is None else phi)
    anion_list = list(anion_list)
    non_Donnan_partition_dict = {k: phi[k] for k in list(cation_list) + anion_list}

    def _build(initial_pressure):
        m = build_flowsheet_model(
            list(cation_list),
            anion_list,
            inlet_flow_volume,
            inlet_concentration,
            include_boundary_layer,
            nfe_x,
            nfe_zbl,
            nfe_zm,
            non_Donnan_partition_dict,
            dm_over_l,
        )
        fix_variables(m, inlet_flow_volume, inlet_concentration)
        if initial_pressure is not None:
            m.fs.membrane.applied_pressure.fix(initial_pressure)
        add_and_connect_streams(m)
        return m

    m = _build(None)
    if use_surrogates:
        guesses = [(None, None)]
        sieving_guess = None
    else:
        if guess_pairs is None:
            ionic_strength = value(m.fs.membrane.feed_ionic_strength[0])
            guess_pairs = constant_guess_pairs(cation_list, ionic_strength)
        guesses = guess_pairs
        sieving_guess = {k: SIEVING_GUESS[k] for k in cation_list}

    info = {"converged": False, "attempts": 0, "failures": [], "records": []}
    solution = None
    # a single flat loop so that any failure moves directly to the next combination
    for initial_pressure, (H_feed_guess, H_perm_guess) in product(
        initial_pressures, guesses
    ):
        m = _build(initial_pressure)
        info["attempts"] += 1
        record = {
            "initial_pressure": initial_pressure,
            "H_feed_guess": H_feed_guess,
            "H_perm_guess": H_perm_guess,
            "failure": None,
        }
        try:
            initializer = m.fs.membrane.default_initializer(
                sieving_guess=sieving_guess,
                H_feed_guess=H_feed_guess,
                H_perm_guess=H_perm_guess,
                multiplier_H_feed=multiplier_H_feed,
            )
            initializer.initialize(m.fs.membrane)
            solve_model(m, tee=tee)
            set_water_flux_target(m, flux_target=water_flux)
            solve_model(m, tee=tee)
            if check_numerical_warnings:
                DiagnosticsToolbox(m).assert_no_numerical_warnings()
            record.update(outlet_quantities(m))
            if solution is None:
                solution = m
                info.update(
                    converged=True,
                    sieving_guess=sieving_guess,
                    initial_pressure=initial_pressure,
                    H_feed_guess=H_feed_guess,
                    H_perm_guess=H_perm_guess,
                )
        except FAILURES as e:
            record["failure"] = type(e).__name__
            info["failures"].append(type(e).__name__)
        info["records"].append(record)
        if solution is not None and stop_at_first:
            break
    if solution is not None:
        m = solution
    return m, info


def closure_metrics(m):
    """
    Component mole balance closure for each solute (mol/h):
        inflow    = q_f c_f + q_d c_d
        outflow   = q_r(1) c_r(1) + q_p c_p  (integrated, flow-weighted permeate)
        abs_error = outflow - inflow
    The water balance is returned under the key "water" (m3/h).
    """
    u = m.fs.membrane
    t = u.time.first()
    x_last = u.dimensionless_module_length.last()
    q_in = value(u.feed_flow_volume[t] + u.diafiltrate_flow_volume[t])
    rows = {
        "water": {
            "inflow": q_in,
            "abs_error": value(
                u.retentate_flow_volume[t, x_last] + u.permeate_outlet_flow[t]
            )
            - q_in,
        }
    }
    for j in u.solutes:
        inflow = value(
            u.feed_flow_volume[t] * u.feed_conc_mol_comp[t, j]
            + u.diafiltrate_flow_volume[t] * u.diafiltrate_conc_mol_comp[t, j]
        )
        retentate = value(
            u.retentate_flow_volume[t, x_last] * u.retentate_conc_mol_comp[t, x_last, j]
        )
        permeate = value(
            u.permeate_outlet_flow[t] * u.permeate_outlet_conc_mol_comp[t, j]
        )
        rows[j] = {
            "inflow": inflow,
            "retentate_out": retentate,
            "permeate_out": permeate,
            "abs_error": retentate + permeate - inflow,
            "rel_error_pct": 100 * (retentate + permeate - inflow) / inflow,
        }
    return rows


def outlet_quantities(m):
    """
    Key outlet quantities used to judge convergence with NFE: applied
    pressure and, for each solute, the retentate and (integrated) permeate
    outlet concentrations and the overall observed sieving coefficient.
    """
    u = m.fs.membrane
    t = u.time.first()
    x_last = u.dimensionless_module_length.last()
    out = {"applied_pressure": value(u.applied_pressure[t])}
    for j in u.solutes:
        c_r = value(u.retentate_conc_mol_comp[t, x_last, j])
        c_p = value(u.permeate_outlet_conc_mol_comp[t, j])
        out[f"retentate_conc_{j}"] = c_r
        out[f"permeate_conc_{j}"] = c_p
    for k in u.cations:
        out[f"overall_observed_sieving_{k}"] = value(
            u.overall_observed_sieving_coefficient[t, k]
        )
    return out
