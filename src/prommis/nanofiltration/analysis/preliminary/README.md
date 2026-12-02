# Preliminary analyses

Exploratory work that is **not part of the main analysis** (the numbered scripts in
the parent folder). Nothing here feeds the choice of NFE, Phi, or Dm/l; the results
are kept for reference and to motivate how the main results are presented.

## `old_vs_conservative_discretization.py`

Compares the previous (non-conservative) discretization of the cation mole balance
with the conservative one now in `multi_component_diafiltration.py`, for the Li+Co
flowsheet case (NFE_z = 10) over the NFE_x values of `01_mass_balance_nfe_study.py`.

How the old model is obtained: the source of the PR-branch tip (`OLD_COMMIT`,
`e49bec3`) is extracted from git history into a temporary folder together with a copy
of the analysis folder, and each solve runs in a subprocess that imports `prommis`
from there. The working tree and the installed package are not changed. The old model
uses its surrogate initialization (it has no constant-guess options) with fallback
starting pressures of 10 and 5 bar. The conservative results are read from
`../results/mass_balance_nfe_study.csv` (or computed if that file does not exist).

Run (about 1 minute): `python old_vs_conservative_discretization.py`

Outputs: `results/old_vs_conservative_discretization.csv`,
`figures/old_vs_conservative_discretization.png`, and a printed table of
first-order Richardson-extrapolated (NFE_x -> infinity) values for both models.

### Findings
- Closure error of the old model decreases at first order and is still 0.23 mol/h
  (Co) at NFE_x = 320; the conservative model is at solver precision (<= 3e-12 mol/h)
  at every NFE_x.
- Both models converge at first order (observed order 1.00) to the same solution.
  Extrapolated from NFE_x = 80 and 160, the outlet concentrations agree to about
  1e-4 mM (Co permeate: 65.21763 mM conservative, 65.21753 mM old; Li permeate:
  134.68715 and 134.68709 mM). Differences at that level are comparable to how much
  the extrapolation itself changes when different meshes are used, so they should not
  be interpreted.
- At the same NFE_x the two differ by about 0.12 mM in Co permeate at NFE_x = 10;
  the conservative model is slightly closer to the extrapolated limit.
- The conservative form fixes the balance closure, not the accuracy of the solution at
  a given NFE_x, which is set by the (first-order) truncation error for both models.
