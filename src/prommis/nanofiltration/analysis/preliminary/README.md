# Preliminary analyses

Exploratory work that is **not part of the main analysis** (the numbered scripts in
the parent folder). Nothing here feeds the choice of NFE, Phi, or Dm/l; the results
are kept for reference and to motivate how the main results are presented.

## `old_vs_conservative_discretization.py`

Compares the previous (non-conservative) discretization of the cation mole balance
with the conservative one now in `multi_component_diafiltration.py`, for the Na+Ca
flowsheet case (NFE_z = 10) over the NFE_x values of `01_mass_balance_nfe_study.py`.

How the old model is obtained: the source of the PR-branch tip (`OLD_COMMIT`,
`e49bec3`) is extracted from git history into a temporary folder together with a copy
of the analysis folder, and each solve runs in a subprocess that imports `prommis`
from there. The working tree and the installed package are not changed. The old model
uses its surrogate initialization (it has no constant-guess options) with fallback
starting pressures of 10 and 5 bar. The conservative results are read from
`../results/mass_balance_nfe_study.csv` (or computed if that file does not exist), so
the case is the main study's (NaCl + CaCl2).

Run (about 2 minutes): `python old_vs_conservative_discretization.py`

Outputs: `results/old_vs_conservative_discretization.csv`,
`figures/old_vs_conservative_discretization.png`, and a printed table of
first-order Richardson-extrapolated (NFE_x -> infinity) values for both models.

### Findings (NaCl + CaCl2, NFE_z = 10, NFE_x = 1 to 160)
- Closure error of the old model decreases at first order (Ca: 90.5, 15.3, 7.48, 3.70,
  1.84, 0.92, 0.46 mol/h for NFE_x = 1, 5, 10, 20, 40, 80, 160); the conservative model
  is at round-off level (<= 5e-12 mol/h) at every NFE_x.
- Both models converge at first order (successive changes shrink by a factor of 2.0 per
  doubling of NFE_x) to the same solution. Extrapolated from NFE_x = 80 and 160, the
  outlet concentrations agree to about 1e-4 mM (Ca permeate: 65.92396 mM conservative,
  65.92385 mM old; Na permeate: 137.47040 and 137.47034 mM). Differences at that level
  are comparable to how much the extrapolation itself changes when different meshes are
  used, so they should not be interpreted.
- At the same NFE_x the two differ by about 0.12 mM in Ca permeate at NFE_x = 10 (0.06 at
  20, 0.03 at 40); the conservative model is slightly closer to the extrapolated limit
  (0.45 mM versus 0.57 mM away at NFE_x = 10).
- The conservative form fixes the balance closure, not the accuracy of the solution at
  a given NFE_x, which is set by the (first-order) truncation error for both models.
