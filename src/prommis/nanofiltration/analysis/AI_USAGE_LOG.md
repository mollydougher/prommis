# AI usage log: NFE / mass-balance / parameter analysis

Purpose: running record of what Claude (Anthropic, Claude Sonnet 5.5 via Claude
Code, working on branch `nfe-mass-balance-analysis`) contributed, versus what
originates from the author's own earlier analysis, to support an AI usage
disclosure in the associated manuscript. All results must be reviewed and
verified by the author before publication.

## Source material from the author (not AI-generated)
- Unit model, property packages and example flowsheet on branch
  `update-multi-component-partitioning`
  (`multi_component_diafiltration*.py`, `diafiltration_flowsheet_two_salt.py`),
  including the regression-surrogate warm-start initializer.
- Earlier analysis on branch `origin/revise-partitioning`:
  `multi_component_analysis.py` (parameter sweep over Phi_cations and Dm/l,
  H_f/H_p guess loops), the MAE/MAPE heat maps, comparison to experimental data,
  and the exponential regressions of S, H_f, H_p versus cation concentration.
  These are the origin of the scientific workflow being re-run here.
- Problem framing, analysis plan (steps 1-6), and decisions on scope: NFE study
  varies NFE_x first, absolute-error tolerance of 0.1 / 0.01 mol/h, current
  Phi and Dm/l as the starting point.
- Decision to apply the backward difference to the whole product q_r*c_{k,r};
  direction to reuse existing code and style, keep code concise, and build and
  test the feature before any further analysis.
- All review comments on the documentation and tests below (the AI applied them).

## Session log

### 2026-11-30: scoping and diagnosis (Claude)
- Reviewed the unit model constraints and discretization, and the Copilot PR
  review comment. Diagnosed the source of the component balance error
  analytically (see below). Author asked the clarifying questions that set scope.
- Created branch `nfe-mass-balance-analysis` from
  `update-multi-component-partitioning`.
- Built a Python environment (IDAES 2.13.0, Pyomo 6.11.0, Ipopt 3.13.2) in the
  assistant's Linux VM. Note: this is not the author's `prommis-claude`
  environment; numerical results should be reproduced there.
- New file `build_model.py` (Claude-written): wraps existing flowsheet helper
  functions to build/initialize/solve one module, and `closure_metrics` computing
  per-component inflow, retentate and integrated-permeate outflow, signed
  absolute/relative error, and the analytically predicted error.
- New file `01_mass_balance_nfe_study.py` (Claude-written): NFE_x scan of the
  closure error for the Li+Co flowsheet case.

#### Findings (from running the previous, non-conservative unit model)
- Water balance closed to 0.0; component balances did not.
- The error equals `-sum_n (q_n - q_{n-1})(c_n - c_{n-1})` to 4+ decimals, i.e.
  it is entirely due to evaluating the substituted `c * dq/dx` term at node n
  instead of n-1 (the discrete product rule). This is the term Copilot flagged.
- Error was first order in element size: halving the element width halved it.
  Li+Co flowsheet case, Co abs. error: NFE_x=5: 15.38, 10: 7.54, 20: 3.73,
  40: 1.86, 80: 0.93 mol/h. A 0.01 mol/h tolerance via NFE_x alone would need
  O(10^3) elements.
- Using the local permeate concentration at x=1 (instead of the integrated
  outlet) gives much larger errors that do not shrink with NFE_x.

### 2026-11-30: conservative cation mole balance (Claude, at the author's direction)
Decision (author): apply the backward difference to the whole product q_r*c_{k,r}
rather than to q_r*dc/dx with the c*dq/dx term substituted out.
- `multi_component_diafiltration.py` (edited by Claude): new variable
  `retentate_flow_mol_comp` (n_k = q_r c_k) with constraint
  `retentate_flow_mol_comp_calculation`; new derivative variable
  `d_retentate_flow_mol_comp_dx` replaces `d_retentate_conc_mol_comp_dx`;
  `cation_mol_balance` is now `dn_k/dx = -j_k w L`; removed
  `deactivate_unnecessary_objects` (it only fixed the unused anion gradient);
  initializer updated to compute n_k then c_k = n_k / q_r (identical initial
  guess to before); documentation tables and equations updated.
- `tests/test_multi_component_diafiltration.py` (edited by Claude): structure
  assertions and counts updated; closure assertions added for every solved case
  (inlet = retentate + integrated permeate, abs. tol. 1e-6 mol/h); all
  regression values regenerated from the new model with a throwaway script
  (values written back in order; script not kept); the Li+Al case now uses an
  optional `initial_pressure=10` because the default 15 bar start fails to
  converge (final solution is independent of the start: 5.78009 bar).
- `tests/test_diafiltration_flowsheet_two_salt.py` (edited by Claude): regression
  values updated and a closure assertion added.
- `analysis/build_model.py` (Claude): added `outlet_quantities`; retry logic is described
  in the 2026-12-01 entry below.
- `analysis/01_mass_balance_nfe_study.py` (rewritten by Claude): tracks closure
  error and percent change of outlet quantities from the previous NFE_x.

#### Results (Li+Co flowsheet case, NFE_z = 10)
- Closure error of Li, Co and Cl is at solver precision (<= 2e-12 mol/h) for
  NFE_x = 5 to 80 (previously Co: 15.4 to 0.93 mol/h).
- Outlet quantities now converge at first order in element size. Co permeate
  concentration: 66.10, 65.66, 65.44, 65.33, 65.27 mol/m3 for NFE_x = 5 to 80
  (Richardson extrapolation of the last two gives about 65.22).
- The old scheme overestimated the outflow, so previously reported values
  (e.g. at NFE_x = 10) shift by up to about 0.3% in retentate concentration and
  0.7% in Co permeate concentration.
- All 31 nanofiltration tests pass (1 skipped: WaterTAP not installed in the
  assistant's environment).

#### Caveats to verify by the author
- Numbers were produced in the assistant's Linux VM, not `prommis-claude`.
- The original code only passes the Li+Al test at one lucky start (multiplier 1.2,
  15 bar); the initializer's robustness was not otherwise changed.

### 2026-11-30: review-round edits (Claude, applying the author's comments)
- `multi_component_diafiltration.py` documentation: molar flow rate symbol is
  `n` (not `\dot{n}`); RST table borders re-flowed to the longest entry per
  column; fixed pre-existing typo `membrnane_convection_coefficient` in the
  variables table; definition of n placed under "Differential mole balances"
  introduced by a plain `where` line (matching the partitioning section).
- Consistency check of documentation against code (Claude): documented
  variables/derivative variables match the model; documented equations
  substituted into solved Li+Co and Li+Al models give residuals <= 5.4e-12.
- `tests/test_multi_component_diafiltration.py`: moved the
  `retentate_flow_mol_comp_calculation` assertion under the "dependent on number
  of solutes" comment; replaced 22 per-call `non_Donnan_partition_dict` arguments
  with one module-level `NON_DONNAN_PARTITION_COEFFICIENTS` (Li, Co, Al and Cl;
  values unchanged, regression values unchanged).

### 2026-12-01: initializer guess options and constant-guess ladder (Claude, at the author's direction)
Design (author): `None` selects the concentration-dependent surrogates for the
sieving (S) and partition (H_feed, H_perm) coefficients; a value selects a
constant. First use a ladder over constant H guesses to run the NFE analysis and
re-fit the surrogates, then switch to the surrogates and confirm identical results.
Author also directed which exceptions the retry loop catches (including
`AssertionError`) and that the numerical-warnings check applies to the final
solve only.
- `multi_component_diafiltration.py` (Claude): initializer options `sieving_guess`,
  `H_feed_guess`, `H_perm_guess` (float or per-cation dict; `None` = surrogate;
  multipliers apply to the surrogates only; dict keys validated). Default
  behavior unchanged (existing regression values unchanged).
- `tests/test_multi_component_diafiltration.py` (Claude): fixture arguments for
  the three options; new `test_initialization` (constants for each cation set the
  initial permeate and membrane interface concentrations, including the note that
  the local permeate concentration uses the previous point's retentate; a dict
  missing a cation raises `ConfigurationError`); a Li+Co constant-guess case in
  `test_solve` asserting the same expected solution as the surrogate-initialized
  case.
- `diafiltration_flowsheet_two_salt.py` (Claude): `solve_model` gained a `tee`
  argument (default `True`, behavior unchanged).
- `analysis/build_model.py` (rewritten by Claude): imports `solve_model` from the
  flowsheet; rebuilds the model for each attempt; loops (H_feed, H_perm) pairs
  (ranges and lockstep pairing taken from the author's earlier analysis script) with
  S constants by valence (0.8 / 0.5 / 0.2, from the earlier script); catches
  `InitializationError`, `NoFeasibleSolutionError`, `RuntimeError`,
  `AssertionError`; returns attempt count, successful guesses, and failure types;
  optional `initial_pressure` and `use_surrogates`.
- `analysis/01_mass_balance_nfe_study.py` (Claude): records attempts and the
  successful guesses.

#### Findings
- Li+Co NFE study with constant guesses: first attempt succeeds at every NFE_x and
  reproduces the surrogate-initialized values exactly.
- Constant-guess and surrogate paths agree to <= 2.3e-14 relative on every
  outlet quantity wherever both converge.
- The initial applied pressure (ionic-strength rule gives 15 bar for some feeds,
  while solutions are about 5 to 11 bar) strongly affects convergence and
  interacts with the guesses. Li+Al: all constant-guess pairs fail from the 15 bar
  start, but converge from 10 bar. Li+Co (no boundary layer): constants converge
  immediately from 15 bar but need 31 attempts from 10 bar, where the surrogates
  converge immediately. A ladder over H alone is therefore not sufficient.
- `analysis/build_model.py` (Claude, author's direction): the surrogates are the
  default initialization (`use_surrogates=True`); the NFE script sets
  `use_surrogates=False` to use the constant-guess ladder until the surrogates are
  re-fit. `initial_pressures` is the outer ladder axis; the pressure x (H_feed,
  H_perm) combinations are iterated with one flat `itertools.product` loop so a
  failure moves directly to the next combination (nested-loop skipping caused
  problems in the author's earlier script). `stop_at_first=False` attempts every
  combination and `info["records"]` stores each attempt (guesses, failure type,
  outlet quantities). Module docstring notes the helpers also serve the
  sensitivity analysis; TODO notes that `DEFAULT_PHI` / `DEFAULT_DM_OVER_L` still
  need to be updated after re-running it with the corrected mass balances.
- Li+Co, NFE_x = NFE_z = 10, all 46 (H_feed, H_perm) pairs at three starting
  pressures (ionic-strength rule = 15 bar, 10 bar, 5 bar):
  - successes: 32/46 (rule), 38/46 (10 bar), 7/46 (5 bar); all failures are
    `RuntimeError`;
  - the first (highest) pair succeeds from the rule and 10 bar starts; failures sit
    at the low-H end of the ladder (below about H = 1.6 from the rule start,
    below about 0.9 from 10 bar); 5 bar only succeeds for H of 2.3 and below;
  - all 77 successful solves agree on every outlet quantity to <= 2.7e-15
    relative, i.e. no evidence of multiple solutions for this case.
  - full-state check (Li+Co, NFE_x = NFE_z = 10): the surrogate-initialized solve and
    six constant-guess solves from different starts (rule / 10 bar / 5 bar, H from
    0.4 to 4.7) agree on all 4109 variables that appear in active constraints to
    <= 1.1e-11 relative (largest differences are in boundary-layer concentration
    derivatives). 56 variables appear in no constraint (not part of the solution)
    and were excluded.

### 2026-12-01: figure style (Claude, at the author's direction)
Author directed that all existing and future figures follow the Publication-Quality
Figures guidelines (https://ndcbe.github.io/data-and-computing/notebooks/01/Publication-Quality-Figures.html)
and asked for outlet concentrations versus NFE_x in addition to percent change.
- New file `figure_style.py` (Claude-written): rcParams from the guidelines (4 x 6.4 in
  panels, 300 dpi, line width 3, marker size 8, 15 pt ticks, bold 16 pt labels,
  inward ticks on all sides, 10 pt legends), an Okabe-Ito color per solute (the page
  gives no palette), plain log-axis tick labels, and PNG saving.
- `01_mass_balance_nfe_study.py` (Claude): two panels. (a) Closure error (the earlier
  arbitrary 0.1 / 0.01 mol/h reference lines, and a machine-precision marker that was
  tried next, were removed at the author's direction). (b) Outlet concentrations versus
  NFE_x on a broken y-axis with one segment per curve, each clipped to its own data
  range, with a legend in the empty space of the bottom segment. Percent-change panels
  were dropped because the percent scale skews interpretation (the percent changes
  remain in the CSV), and `alpha` for distinguishing feed compositions was removed, both
  at the author's direction; the helper for the percent change was inlined again.

- NFE study extended to NFE_x = 1, 5, 10, 20, 40, 80, 160 (Li+Co, NFE_z = 10): all
  converge; NFE_x = 1 needs 3 guess attempts, the rest 1; closure error stays at
  <= 3e-12 mol/h. Successive changes in the outlet concentrations shrink by a factor
  of 2.0 per doubling of NFE_x from 5 onward (first order). Relative to NFE_x = 160,
  NFE_x = 10 is within 0.63% (Co permeate), 0.20% (Li permeate), 0.06% (Co
  retentate) and 0.41% (pressure).

### 2026-12-02: old (non-conservative) vs conservative discretization (Claude, at the author's direction)
Author asked whether the old discretization, run at many elements, converges to the
same solution as the conservative one. The old model is the PR-branch tip (commit
e49bec3, the parent of the discretization checkpoint); its source was extracted with
`git archive` into a scratch folder outside the repo and imported through
`PYTHONPATH`, so nothing in the working tree or `.git` was touched. This is now a
preliminary (not main-analysis) script, `preliminary/old_vs_conservative_discretization.py`
(Claude-written, with a README): it extracts `OLD_COMMIT` and a copy of the analysis
folder into a temporary directory, solves each NFE_x in a subprocess against that tree,
and writes `preliminary/results/*.csv`, `preliminary/figures/*` and a table of
extrapolated values including absolute differences. (The numbers below were first
obtained with throwaway driver scripts and reproduced by the script.) At the author's
direction it was first an optional flag of `01_mass_balance_nfe_study.py` and was moved
out once the author judged it not part of the main analysis; its comparison panel of
percent error was removed because the percent scale was misleading.
- Li+Co flowsheet case, NFE_z = 10, surrogate initialization, NFE_x = 1 to 320 for both
  models. Old closure error of Co: 91.3, 15.4, 7.54, 3.73, 1.86, 0.93, 0.46, 0.23 mol/h
  for NFE_x = 1, 5, 10, 20, 40, 80, 160, 320 (first order; still above 0.1 mol/h at 320).
- Both models converge at first order (observed order 1.00) to the same limit:
  first-order Richardson extrapolation from NFE_x = 160 and 320 agrees to <= 4e-5 %
  for pressure and all outlet concentrations (e.g. Co permeate 65.2176 vs 65.2176 mM);
  the script extrapolates from the two finest meshes in its range (80 and 160) and
  agrees to <= 1.5e-4 % (differences of about 1e-4 mM, comparable to how much the
  extrapolation itself changes with the choice of meshes).
- At the same NFE_x the two differ by 0.18 % (Co permeate) at NFE_x = 10 and
  0.04 % at 40; the conservative model is slightly closer to the limit (Co permeate
  0.68 % vs 0.86 % at NFE_x = 10).

### 2026-12-02: NFE study switched to Na / Ca / La (Claude, at the author's direction)
Author directed that the NFE and parameter studies use Na, Ca and La instead of Li, Co
and Al, with every parameter other than those in the property package taken from the
cation of the same valence.
- `build_model.py` (Claude): `DEFAULT_PHI` and `SIEVING_GUESS` gained Na (= Li), Ca (= Co)
  and La (= Al); the (H_feed, H_perm) ladder already treated Na like Li.
- `01_mass_balance_nfe_study.py` (Claude): the case is now NaCl + CaCl2 with the same
  flows and concentrations as the former Li+Co case (feed Na 200, Ca 200, Cl 600 mM;
  diafiltrate Na 14, Ca 3, Cl 20 mM); panel (b) takes its cations from the data.
- `preliminary/old_vs_conservative_discretization.py` and its README (Claude): use the
  main study's Na+Ca case for consistency and read the conservative results from the
  main study's CSV; the permeate panel takes its cations from the data. Re-run for
  Na+Ca (the Li+Co numbers in the entry above came from the earlier run): old closure error of
  Ca 90.5, 15.3, 7.48, 3.70, 1.84, 0.92, 0.46 mol/h for NFE_x = 1 to 160; extrapolated
  limits of the two models agree to about 1e-4 mM (Ca permeate 65.92396 vs 65.92385 mM);
  the two differ by 0.12 mM in Ca permeate at NFE_x = 10.
- Na+Ca, NFE_z = 10, NFE_x = 1 to 160: all converge (3 guess attempts at NFE_x = 1,
  1 otherwise); closure error <= 5e-12 mol/h. Successive changes in the outlet
  concentrations shrink by 2.0 per doubling (first order). Relative to the extrapolated
  limit (Richardson from NFE_x = 80 and 160), NFE_x = 10 / 20 / 40 gives Ca permeate errors
  of 0.45 / 0.22 / 0.11 mM (limit 65.92 mM) and Na permeate errors of 0.27 / 0.14 / 0.07 mM
  (limit 137.47 mM).

### 2026-12-03: NFE_z study (Claude, design iterated with the author)
Author asked how NFE_zbl / NFE_zm affect closure and the outlet concentrations, then
directed the figure design: closure of every solve in one panel, and a separate figure of
the absolute successive change (mM) of each cation permeate concentration against the
mesh size, with a reference line at the 3 % ICP measurement error.
- `01_mass_balance_nfe_study.py` (Claude): `run_study` takes `z_meshes`; new
  `run_nfe_z_study` (joint NFE_zbl = NFE_zm = 5, 10, 20 over NFE_x = 1 to 160, plus
  one-at-a-time scans of NFE_zbl and NFE_zm = 5, 10, 20, 40 with the other at 10, at
  NFE_x = 10 and 40), `plot_closure` and `plot_convergence`. Successive changes are only
  taken between a mesh and its half-size neighbour, so NFE_x = 1 -> 5 is skipped.
- Na+Ca, 33 solves, all converged, closure error <= 5e-12 mol/h for every mesh.
- The converged concentrations do depend on NFE_z (the author expected they would not):
  Ca permeate at NFE_x = 160 is 65.55 / 65.95 / 66.15 mM for NFE_z = 5 / 10 / 20.
  The change halves per doubling of NFE_zm (Ca 0.42, 0.20, 0.10 mM; Na 0.29, 0.13,
  0.07 mM), so the error at NFE_zm = 10 is about 0.4 mM Ca. NFE_zbl has about 20 times
  less influence (Ca 0.019, 0.009, 0.005 mM). All changes sit below the 3 % ICP error
  (4.1 mM Na, 2.0 mM Ca).
- The successive change in NFE_x does not depend on NFE_z, and the successive change in
  NFE_z does not depend on NFE_x (curves coincide), so the errors look separable; to be
  confirmed once the author revisits the scan settings.
- Author then asked for the actual permeate concentrations on the same axes: the convergence
  figure gained two rows (Na and Ca permeate concentration) below the successive-change rows.
- Author asked to split the figure (first two rows stay as `mass_balance_nfe_z_convergence.png`),
  to test NFE_zbl and NFE_zm = 5, 10, 20, 40 against each other, to track solve time and to
  compare against an extrapolated limit. Claude: full NFE_zbl x NFE_zm grid at NFE_x = 10
  and 40 (47 solves in total, all converged), `solve_time` column (includes failed
  attempts; 3-4 solves ran in parallel on 4 cores), `extrapolated_limit` (first-order
  Richardson in each direction, additive errors) and `plot_selection`
  (`mass_balance_nfe_selection.png`: signed error against the limit with 3 % and 0.3 %
  ICP bands, and solve time). Literature pointers given to the author: Roache (1994),
  Celik et al. (2008), ASME V&V 20, NPARC Alliance V&V tutorial (not yet read in detail by
  the author; the GCI itself is not implemented, only Richardson extrapolation).
- Findings: observed order 1.00 in NFE_x, 1.02-1.10 in NFE_zm, 1.01-1.03 in NFE_zbl; the
  errors are additive over the 4 x 4 z grid (interaction residual <= 2e-5 mM); NFE_zbl
  5 -> 40 moves Ca permeate 0.03 mM and Na 0.003 mM versus 0.73 and 0.49 mM for NFE_zm;
  extrapolated limits Na 137.21 and Ca 66.31 mM, uncertain by about 0.01 mM for an assumed
  order of 0.9 to 1.1. The NFE_x and NFE_zm errors have opposite sign for Ca and
  partly cancel at coarse meshes.
- Author then asked to follow the pairs (NFE_zbl, NFE_zm) = (5, 5), (5, 10), (10, 5), (10, 10),
  (10, 20), (20, 10), (20, 20) over NFE_x in the selection figure (colour = NFE_zm, marker =
  NFE_zbl) and to drop NFE_x = 1 everywhere. Claude: `Z_PAIRS`; `NFE_X_VALUES` now
  5 to 160; the main study, the NFE_z study and the preliminary comparison were re-run
  (extrapolated limits unchanged because they never used NFE_x = 1). The ICP bands are 3 %
  and 0.3 % of the extrapolated limit (Na 4.12 mM, Ca 1.99 mM), a single value per cation;
  using each mesh's own concentration would move the band by at most 0.02 mM.
- Author then asked to merge the closure and convergence figures: `mass_balance_nfe_z_error.png`
  has (a) the closure error of every solve and (b) one curve per direction (NFE_x, NFE_zbl,
  NFE_zm) of the change in Na and Ca permeate concentration from the half-size mesh, with the
  3 % ICP error lines. One representative curve per direction is drawn; the other curves
  agree with it to within 3 % (NFE_x versus NFE_z) and 6 % (NFE_zbl, where the changes are
  only 1e-3 mM). The two earlier figures were removed.
- Author's review of the NFE_z code (with Meana-Fernandez et al., Eng. Appl. Comput. Fluid
  Mech. 13 (2019) 359, as the notation reference): `plot` renamed `plot_nfe_x_study`, `draw_*`
  renamed `plot_*`, `successive_changes` commented, `richardson_extrapolation` (the paper's
  eq. 10 with an assumed order p = `ORDER` = 1) and `predicted_conc_perm` split out of
  `extrapolated_limit` (limits unchanged: Na 137.2091, Ca 66.3105 mM), panel (a) legend names
  the fixed NFE_z, and `run_nfe_z_study` no longer repeats the pair solves at the NFE_x of the
  grid (it did, then dropped the duplicates; 60 solves either way). The NFE_z CSV is now
  sorted by mesh, then NFE_x.
- Author asked to run the finest mesh instead of building it from the additive model. Claude
  ran (NFE_x, NFE_zbl, NFE_zm) = (160, 40, 40), (80, 40, 40), (160, 40, 20) and
  (160, 20, 40) (64 solves in total, all converged, closure <= 5.5e-12 mol/h); the finest one
  took 104 s and about 2.2 GB, and two of four parallel runs were killed on the 3.9 GB
  workspace before they were run one at a time. `run_nfe_z_study` runs these four meshes and
  `extrapolated_limit` extrapolates each direction from the finest mesh. The measured finest
  mesh agrees with the additive prediction to 1e-4 mM (Na 137.2905, Ca 66.2425 mM), and the
  limits are unchanged (Na 137.2092, Ca 66.3104 mM).
- Results were produced in chunks (one process per mesh) because of the shell time limit
  and combined; the script itself runs everything serially.

### 2026-12-08: finest mesh as the reference, absolute tolerances (Claude, at the author's direction)
After discussing the NFE analysis with the advisor, the author asked to drop the Richardson
extrapolation and compare every mesh with the finest mesh instead, and to replace the 3 %
ICP error target with absolute tolerances (solver precision 1e-8, or 1e-4 if that is too tight).
- `01_mass_balance_nfe_study.py` (Claude): removed `richardson_extrapolation`,
  `extrapolated_limit`, `ORDER` and `ICP_UNCERTAINTY`; new `FINEST = (160, 40, 40)`,
  `TOLERANCES = [1e-1, 1e-2]` mM (first 1e-1 and 1e-4, changed at the author's request once
  1e-4 proved unreachable) and a small `predicted_conc_perm(df, k, nfe_x, nfe_zbl,
  nfe_zm)`. `plot_selection` plots the permeate concentration minus the one at `FINEST`
  (symlog y-axis, linear inside the tightest tolerance); `plot_successive_change` draws the
  tolerances instead of the ICP lines. The three solves that only fed the extrapolation
  ((80, 40, 40), (160, 40, 20), (160, 20, 40)) are no longer run: 61 solves instead of 64,
  660 s of solve time instead of 850 s (finest mesh 97 s).
- Author then asked to add the pairs (NFE_zbl, NFE_zm) = (20, 40), (40, 20), (40, 40) to the
  selection figure (`Z_PAIRS` now has 10 pairs; (20, 20) was already there). The finest mesh
  is now one of the pairs, so its separate run was removed. 8 new solves (NFE_x = 5, 20 and
  80) plus 3 earlier solves restored from the committed CSV gave 72 rows, all converged on the
  first attempt, closure <= 4.6e-12 mol/h. Both z = 40 pairs reach the finest mesh within
  0.017 mM (Na) and 0.033 mM (Ca) at NFE_x = 80; (20, 40) at NFE_x = 160 is within 0.0004 mM
  (Na) and 0.005 mM (Ca).
- Author then asked to redraw the concentration panel of `mass_balance_nfe_z_error.png` as the
  change that doubling an NFE brings, plotted at the NFE before doubling (so a point reads
  "from here, doubling changes the result by this much"), with the other two NFEs at a low
  and at a high set to bound the dependence on them. Claude: `successive_changes` returns the
  coarser mesh; new `plot_change` (Na and Ca as separate panels (b), (c), one colour per
  doubled NFE, others at 5 (solid) or at NFE_x = 160, NFE_z = 40 (dashed, hollow markers),
  shaded between the two, tolerance lines at 0.1 and 0.01 mM); `LOW`, `MESH_COLUMNS` and
  `SCANS` define the scans and `run_nfe_z_study` runs the 8 meshes the CSV lacked ((5,5,20),
  (5,5,40), (5,20,5), (5,40,5), (160,5,40), (160,10,40), (160,40,5), (160,40,10); 80 rows, all
  converged first attempt, closure <= 4.6e-12 mol/h). The low and high curves differ by less
  than 1 % (Na and Ca), so the errors of the three directions are independent here.
- The Richardson description above (2026-12-03) is superseded by this change; the observed
  orders of convergence quoted there remain valid.
- The CSV was cut to the 61 rows from the previous run and the two figures were re-plotted
  from it, so the solve times are those of the previous run; re-running the script refreshes them.
- Finding, for the author to decide on: with first-order convergence the NFE_x = 80 mesh
  is already 0.02 to 0.03 mM from NFE_x = 160, and the finest mesh itself is about 0.07 to
  0.08 mM from the extrapolated limit. So no plotted mesh other than the reference is within
  1e-4 mM (or 1e-8 mM) of it, Na is never within 1e-2 mM, and Ca only is for NFE_zm = 20 at
  NFE_x = 40 (opposite-sign NFE_x and NFE_zm errors cancelling). The author therefore set the
  bands to 0.1 and 0.01 mM for now.

### 2026-12-09: low / high concentration cases, relative tolerances, finest mesh (160, 80, 80) (Claude, at the author's direction)
Continuing the NFE_z study of 2026-12-08, the author asked for low and high concentration cases and
relative tolerances; after the first results the author noted that the closure error might come from
the 1e-10 diafiltrate specification, and asked to solve with the original diafiltrate and feed
concentrations that make the combined feeds 50 and 200 mM, to keep the figure case studies and
make the finest mesh (160, 80, 80), and asked how the percent y-axis of the selection figure
comes about.
- Author asked to drop the diafiltrate from the NFE_z study (feed flow 12.5 + 3.75,
  diafiltrate flow and concentrations 1e-10, so the feed concentrations are those of the
  overall feed) and to repeat it for Na + Ca at a low (50 mM) and a high (200 mM) concentration
  of each cation (Cl by electroneutrality), with the low case in the left column and the high
  case in the right column of the selection figure. Claude: `FEED_ONLY_FLOWS`, `Z_CASES`
  (two cases, so both cations are at the same concentration; the mixed cases were not run),
  a `flows` argument of `run_study`, `nfe_z_meshes` (the 80 meshes per case, now also used by
  `run_nfe_z_study`), a column per case in `plot_selection` and one `mass_balance_nfe_z_error_*`
  figure per case (the unsuffixed figure of the diafiltrate case was removed; its results stay
  in the findings above and in the git history). The main NFE_x study keeps its diafiltrate case.
  160 solves in all, all converged on the first attempt; closure is not at round-off here:
  the largest error (Cl) is 2e-10 to 1.1e-9 mol/h for every mesh of the 50 mM case and 3e-8 to
  5.2e-8 mol/h at NFE_x = 5 of the 200 mM case (below 1e-11 mol/h at the other NFE_x), i.e.
  1e-10 to 5e-9 of the inlet Cl flow, which looks like the solver's convergence tolerance
  (cause not checked); it changes the concentrations by far less than 1e-4 mM. The sums
  of solve time are 1316 s (50 mM) and 1361 s (200 mM), the finest mesh takes 106 and 111 s
  (runs were made 3 to 4 at a time, so these are upper bounds). The solver has no trouble with
  the 1e-10 diafiltrate.
- Findings: within 0.1 mM of the finest mesh, 45 of the 79 other meshes of the 50 mM case
  pass for both cations (cheapest: NFE_x = 10 with NFE_z = 5), but only 5 of the 200 mM case
  (cheapest: (80, 20, 40)); within 0.01 mM it is 6 and 1 ((160, 20, 40)). The 50 mM case is looser
  because the same absolute band is 0.27 % of its Na permeate (36.5 mM) against 0.06 % of the
  200 mM case (179.0 mM). For Na at 50 mM several meshes pass through a sign change of the
  total difference, i.e. cancellation of the NFE_x and NFE_zm errors.
- Author then asked for relative tolerances so the two concentrations can be compared:
  `TOLERANCES = [1e-3, 1e-4]` (0.1 % and 0.01 % of the finest-mesh permeate concentration;
  the second band is Claude's reading of "tolerances"), applied to the selection figure (signed
  difference in percent of the finest mesh, symlog axis linear inside 0.01 %) and to the
  doubling-change panels (percent of the finest mesh); the absolute bands of the previous
  bullets are superseded. The closure panel got a lower y limit so that its legends sit in
  empty space.
- Findings with the relative tolerances: within 0.1 % of the finest mesh 16 of the 79 other
  meshes of the 50 mM case and 9 of the 200 mM case pass for both cations (cheapest (40, 5, 10)
  at 5.3 s and (40, 5, 20) at 8.6 s, both partly through cancellation of the NFE_x and NFE_zm
  errors); within 0.01 % only (160, 20, 40) passes in each case. Reading the doubling changes
  (first order, others at the finest) the NFE needed for 0.1 % is NFE_x about 35 and NFE_zm
  about 17 (50 mM) or 35 (200 mM), NFE_zbl about 5; with tol/3 per direction NFE_x about 100,
  NFE_zm about 50 (50 mM) or 105 (200 mM). The last values are above NFE_zm = 40 of the finest
  mesh, which is therefore itself about 0.08 % (50 mM, Ca) and 0.18 % (200 mM, Ca) from the
  first-order limit in NFE_zm alone.
- Second round (same day), after the no-diafiltrate results above:
- `01_mass_balance_nfe_study.py` (Claude): removed `FEED_ONLY_FLOWS` and the `flows` argument of
  `run_study`; `DIAFILTRATE` (Na 14, Ca 3, Cl 20 mM, original flows) and `feed_for_combined`,
  which gives the feed concentrations whose flow-weighted mix with the diafiltrate is 50 or
  200 mM of each cation (Cl feed = Na + 2 Ca): Na 60.8 / 255.8, Ca 64.1 / 259.1, Cl 189.0 /
  774.0 mM. The feeds are higher than the targets because the diafiltrate is dilute. New
  `Z_FINE = 80` and `FINEST = (160, 80, 80)`; 80 is added to the NFE_zbl and NFE_zm scans, while
  `Z_PAIRS` and the z grid are unchanged (92 meshes per case instead of 80).
- Selection figure: the y-value is 100 (mesh - finest) / finest of the outlet permeate
  concentration, so a relative band is equally tall in every panel but a different number of mM
  per cation and case; each column title gives the outer (0.1 %) band in mM (50 mM: Na 0.037,
  Ca 0.023; 200 mM: Na 0.18, Ca 0.083). The y-label is now "Na / Ca difference [%]" with the
  definition and the finest mesh in a footnote (a longer label overlapped between rows).
- (160, 80, 80) takes 4 GB and over 3 minutes, more than the VM allows (3.9 GB, 180 s per call;
  (80, 80, 80) measured 2.1 GB, 96 s), so the author ran script 01 on their computer.
- Results: 184 solves (2 cases x 92 meshes), all converged; finest mesh 180 s (50 mM) and 187 s
  (200 mM), sums of solve time 2177 s and 2278 s. Closure is unchanged by the original
  diafiltrate: largest error (Cl) 1.1e-9 mol/h (50 mM) and 5.2e-8 mol/h (200 mM), so the 1e-10
  specification was not its cause (the solver tolerance is still the likely one, not checked).
  `results/mass_balance_nfe_study.csv` was re-run too: permeate concentrations are identical, only
  the solve times changed.
- Findings: within 0.1 % of the finest mesh for both cations 22 of the 91 other meshes of the
  50 mM case pass (cheapest (20, 5, 10), 2.3 s) and 13 of the 200 mM case (cheapest (40, 10, 40),
  14 s); within 0.01 % it is 2 ((160, 20, 80) and (160, 40, 80)) and 1 ((160, 40, 80)). NFE_zm
  sets the floor now that the reference has NFE_zm = 80: the Na difference of meshes with
  NFE_zm <= 20 stays at 0.07 to 1 % at every NFE_x in the 200 mM case, and the 200 mM case needs NFE_zm = 40
  where the 50 mM case passes at NFE_zm = 10 through partial cancellation of the NFE_x and NFE_zm
  errors. NFE_zbl has little effect. The reference is itself not converged (error likely
  first-order in NFE_zm), so passing the 0.01 % band is only meaningful if its own error is
  smaller; not yet checked.
- The three notes were taken as written; only the choice to apply the same 0.1 % and 0.01 %
  relative tolerances as before is Claude's.

### 2026-12-09: halved Phi and Dm/l, local parallel runs (Claude, at the author's direction)
Author asked to check whether the extremes of Phi and Dm/l change the NFE findings, starting
with all parameters halved and the selection figure duplicated with the halving in the file
name, and for options to run the NFE_z study in parallel on the author's computer.
- `01_mass_balance_nfe_study.py` (Claude): command line options `--studies main z`, `--jobs N`,
  `--mem-gb G` and `--param-scale F`. `run_study` takes `param_scale` and multiplies every entry
  of `DEFAULT_PHI` and `DEFAULT_DM_OVER_L` by it; with F != 1 the CSVs and figures get the suffix
  `_phi_dml_xF` (e.g. `mass_balance_nfe_selection_phi_dml_x0.5.png`) and the selection figure
  footnote names the factor. `run_nfe_z_study` builds one task per (case, mesh) and `run_tasks`
  runs them in separate processes, largest mesh first, at most `--jobs` at once and, if
  `--mem-gb` is given, with the estimated memory (`mesh_memory_gb` = 1.7e-4 GB x NFE_x x
  (NFE_zbl + NFE_zm), from the 2.2 GB and 2.1 GB measured for (160, 40, 40) and (80, 80, 80)) below
  the budget; the rows are returned in task order. Solve times measured in parallel are upper
  bounds. Not run end to end here (VM): checked on 5 small meshes that parallel and serial runs
  give the same permeate concentrations.
- The author suggested that the H (and S) initialization guesses might also need halving.
  Claude checked with halved parameters at (10, 10, 10) and (40, 10, 10): both cases converge on
  the first attempt with the unchanged guesses (H = 4.7 / 4.7, sieving 0.8 for Na and 0.5 for Ca;
  the ladder lowers H on failure, S is not varied). The halved sieving coefficients are lower
  (Na 0.31 and Ca 0.11 at 50 mM, against 0.73 and 0.46) and the applied pressure higher (8.0
  against 5.1 bar at 50 mM, 23.6 against 13.8 bar at 200 mM), so the guesses were left unchanged;
  failed attempts, if any on the full mesh set, show in the `attempts` column.
- Results of the author's run (`--studies z --param-scale 0.5 --jobs 4 --mem-gb 12`): 184 solves
  (2 cases x 92 meshes), all converged on the first attempt, so the H and S guesses did not need
  halving; finest mesh 209 s (50 mM) and 221 s (200 mM) with 4 solves in parallel. Outputs:
  `results/mass_balance_nfe_z_study_phi_dml_x0.5.csv`,
  `figures/mass_balance_nfe_selection_phi_dml_x0.5.png` and the two per-case error figures with the
  same suffix. Closure is at round-off (<= 5.5e-12 mol/h) for every mesh, unlike the unscaled run
  (<= 1.1e-9 and 5.2e-8 mol/h), so the closure error of the unscaled cases depends on the parameters
  and not on the solver tolerance alone (cause not checked).
- Findings: the halved permeate concentrations are Na 15.67 and Ca 5.35 mM (50 mM case, reference
  mesh) and Na 92.68 and Ca 32.48 mM (200 mM), against about 36.5 / 23.1 and 178.9 / 82.8 mM; the 0.1 %
  band is correspondingly 0.016 / 0.0054 mM and 0.093 / 0.032 mM. Within 0.1 % of the finest mesh for both
  cations 5 of the 91 other meshes of the 50 mM case pass (cheapest (40, 40, 40), 26 s) and 7 of the
  200 mM case (cheapest (80, 20, 40), 40 s), against 22 and 13 with the unscaled parameters; within
  0.01 % only (160, 40, 80) passes in each case (and (160, 20, 80) in the 50 mM case, unscaled).
  The picture is the same as before: NFE_zm sets the floor, NFE_zm <= 20 stays 0.05 to 1 % from the
  finest mesh at NFE_x = 160 (Na 0.05 and 0.33 %, Ca 0.37 and 0.67 % at NFE_zm = 20, 200 and 50 mM),
  and NFE_zbl has little effect. The halved parameters need a finer mesh (at least NFE_zm = 40 and
  NFE_x = 40 to 80). At NFE_zm = 40 the difference from NFE_zm = 80 is 0.02 to 0.2 %, so by first-order
  convergence the finest mesh is itself about 0.1 to 0.2 % from the NFE_zm limit for the 50 mM case, which is as
  large as the 0.1 % band; not checked directly.

### 2026-12-09: parameter sweep script for Phi and Dm/l (Claude, at the author's direction)
Author asked to set up the sensitivity analysis that determined Phi and Dm/l from `multi_component_analysis.py`
(branch `revise-partitioning`) for re-running in this branch: NFE_x = 40, NFE_zbl = 5, NFE_zm = 20, the
constant H and S guess initialization, parallel runs, successive solves, and a critique of the data workflow
before migrating. Claude read `multi_component_analysis.py` and `DATA_comparison_analysis.py` and listed
concerns (full-model JSON per solve, parameters recovered by string slicing of file names, silently dropped
failed solves, hand-built nested residual dicts keyed on rounded concentrations, no recorded attempts / first
successful solve accepted, MAE and MAPE weighting) and options (chains in a process pool, warm starts, tidy
CSV, resumability). The author decided: Cl Phi 0.1 and 0.05 first (0.01 later if needed), Dm/l 40 to 80 and the
existing cation Phi lists, a CSV per chain instead of model JSON, an ICP-weighted residual, and allowed making
Phi mutable.
- `multi_component_diafiltration_solute_properties.py` (Claude): `non_Donnan_partition_coefficient` is now
  `mutable=True` so the sweep can change Phi in place (used only in the two partitioning constraints; the
  property-package tests pass, and the 4 tests of `test_multi_component_diafiltration.py`).
- `build_model.py` (Claude): `ValueError` (bad solver status) added to `FAILURES`, so a failed solve moves to the
  next guess instead of stopping the run.
- `02_parameter_sweep.py` (Claude, using the data, grids, flows, Dm_Cl and initialization of the author's
  `multi_component_analysis.py`): one chain per (cation, Cl Phi, Dm/l), run in `--jobs` processes, slowest (La)
  first; the first solve uses `build_and_solve` with constant guesses, later solves change Phi, the feed
  concentration and the water flux constraint in place and fall back to the constant guesses on failure; Phi is
  stepped through the list and the concentrations swept up and down alternately; `--verify-every K` also solves
  every K-th warm start from scratch and records the relative difference of the permeate concentration; one
  CSV per chain (`results/parameter_sweep/`) with the measured permeate concentration, convergence, method
  (warm or scratch), attempts, solve time, outlet quantities and the largest closure error, so that finished
  chains are skipped on re-runs (`--overwrite` to redo). 2880 solves in all (2 Cl Phi x 5 Dm/l x 32 Phi x 9).
- Check (VM, truncated data): a Na chain of 8 solves converged; warm starts took about 2.0 s against 5.1 s from
  scratch, and the warm solutions equal the from-scratch ones (relative difference below 1e-7). Not yet run
  for the full grid.
- The ICP-OES error: the author's source (Liu et al., Ind. Eng. Chem. Res. 2025, 64, 12111) assumes a standard
  deviation proportional to the measurement (sigma = 3 %, eq 33), scaled residuals z = (y - y_hat) / (sigma y)
  (eq 34) and a weighted least-squares objective (1/n) sum z^2 per response (eq 35). With a purely
  proportional error z is the relative error divided by 0.03, so it is MAPE-like but squared (large errors count
  more); Claude's suggestion of an additional absolute floor is not in the source and is not used. The analysis
  step (MAE, MAPE, this objective and heat maps from the CSVs) is not written yet.

### 2026-12-10: parameter sweep results and analysis script (Claude, at the author's direction)
Author ran `02_parameter_sweep.py --jobs 5 --verify-every 10` (the `01` single-salt run was still going).
- Run: all 2880 solves converged (30 chains; 2850 warm starts, 30 from scratch, none of the warm starts fell
  back); mean solve time 5.7 s warm and 17.5 s from scratch (jobs ran alongside `01`, so these are upper
  bounds), 4.7 h of solve time in all; the 260 warm solves re-solved from scratch agree to 7e-10 relative
  difference in the permeate concentration (largest), so no warm start jumped to another solution; largest
  closure error 3e-8 mol/h.
- `03_parameter_sweep_analysis.py` (Claude): reads the chain CSVs, computes MAE, MAPE and the RMS of the scaled
  residual z = (measured - predicted) / (0.03 measured) per (cation, Cl Phi, Dm/l, cation Phi), writes
  `results/parameter_sweep_metrics.csv`, `results/parameter_sweep_best.csv` (best grid point per metric,
  flag for minima on the grid edge) and heat maps `figures/parameter_sweep_{mae,mape,rms_z}.png`
  (rows cation in the order Na, Ca, La and columns Cl Phi, one colour bar per cation, at the author's request so that the minima of a Cl Phi column line up in Dm/l; axis labels, column titles (bold) and colour bar labels all use 16 pt bold with the math text written in bold mathtext; the y-axis titles are bold phi_Na, phi_Ca, phi_La as in the author's `revise-partitioning` figure; the heat-map code now reuses the author's `find_minimums` and `plot_data` from `DATA_comparison_analysis.py` (same function structure with matplotlib, no seaborn dependency since seaborn is not in the author's environment or this repo; bold star-and-value annotation, black on light cells and white on dark ones; the author preferred viridis colours and the ★ symbol over the Paul Tol colours and `*` of the original; colour scale kept logarithmic because the metrics span orders of magnitude); a point with an unconverged solve would be left blank).
- Findings: best RMS z (about 1 means within the 3 % ICP error) is 2.4 for Ca (Cl Phi 0.05: Phi 0.3, Dm/l 70;
  Cl Phi 0.1: Phi 0.1, Dm/l 60), 3.3 for Na (Phi 0.6 with Cl Phi 0.05 and Phi 0.3 with Cl Phi 0.1, Dm/l 70)
  and 3.9 (Cl Phi 0.05) or 11 (Cl Phi 0.1) for La. For Na the two chloride Phi values give identical
  MAE, MAPE and RMS z (1.3840 mM, 6.935 %, 3.3323), at cation Phi 0.6 and 0.3: for a 1:1 salt only the product
  Phi_Na x Phi_Cl (0.03) acts, so the two cannot be separated from NaCl data; for Ca the products are 0.015
  and 0.01 and the best values differ slightly (MAE 0.343 and 0.314 mM). The minima lie in a diagonal valley
  (cation Phi against Dm/l), so a single grid minimum is poorly located, and the La optimum is on the lowest
  Phi (0.0001) for both Cl Phi, so the La grid needs to extend to lower Phi (or the model does not capture La);
  Dm/l is on the grid edge for several best points (see `on_edge`).
- Cl Phi 0.01 added at the author's request, for completeness (the author expects poorer Na and Ca maps, a better
  La fit, and the same Phi / Dm/l trade-off; the current default parameters are expected to stay): `CL_PHI` in
  `02_parameter_sweep.py` is now [0.1, 0.05, 0.01] (finished chains are skipped, so only the new ones run;
  `--cl-phi 0.01` runs just those). The author ran it (1440 solves: 1421 warm, 19 from scratch; largest warm vs
  scratch difference 3.9e-8 relative) and 03 now draws three columns. One solve did not converge (La, Dm/l 40,
  Phi 0.0001, flux 0.016, 46 attempts), so that grid point is blank. Best RMS z (grid edge in brackets): Na 19.9
  (Phi 0.75, Dm/l 80, edge), Ca 21.0 (Phi 0.5, Dm/l 80, edge), both much worse than at Cl Phi 0.05 and 0.1
  (3.3, 2.4), because the Cl Phi 0.01 maps keep improving beyond the Phi grid; La 3.7 (Phi 0.01, Dm/l 70, not
  on the edge), slightly better than 3.9 at Cl Phi 0.05 (edge) and 11 at 0.1, with an interior optimum and the
  same diagonal Phi against Dm/l trade-off. Cl Phi, cation Phi and Dm/l remain non-identifiable from these data,
  and the Cl Phi 0.05 / 0.1 results and the default parameters are unchanged.

### 2026-12-11: re-fit of the H and S surrogates for the initialization (Claude, at the author's direction)
Author asked to move the surrogate fits of `plot_Donnan_potentials` (`multi_component_analysis.py`, branch
`revise-partitioning`) to this branch, with the identified parameters (Phi_Cl 0.05, Phi +1 0.75, +2 0.4,
+3 0.0001, Dm/l 60), as one figure (3 rows, 1 column, shared x-axis, one legend) called
`H_and_S_fitted_surrogates_for_initialization.png`. Claude read the original (single-salt cases at 10 to 200
mM, average local H on the feed and permeate sides over the module length, overall observed sieving, fits of
y = a exp(b x) + c per valence with `curve_fit`) and asked four questions; the author chose the (40, 5, 20)
mesh, writing a CSV and (first) updating the model file, no equations on the figure, and the repo colors
(Okabe-Ito) with the o, v, ^ markers.
- `04_initialization_surrogates.py` (Claude, from `plot_Donnan_potentials`): `solve_case` solves one single-salt
  case with `build_and_solve(use_surrogates=False)` (default Phi, Dm/l and water flux, feed 16.25 m3/h,
  diafiltrate 1e-10), `calculate_average_local_variable` averages a local variable over the module length (not the inlet) as
  `get_model_averages` did, `run_solves` runs the 33 solves in `--jobs` processes and keeps
  `results/initialization_surrogate_data.csv` up to date (finished solves are skipped), `fit_surrogates` fits
  a, b, c per valence for H (feed), H (permeate) and S with the author's starting values (3, -0.1, 0.3 and
  -3, -0.1, 0.3) and writes `results/initialization_surrogate_fits.csv` with the RMSE, and `plot_surrogates`
  draws the figure (dashed fits over the measured range).
  Names and order follow the author's notes: `REGRESSION_GUESSES` (starting values) with `Y_LABELS`, helper
  `calculate_average_local_variable`, and observed sieving as the top row of the figure.
- All 33 solves converged. The default single-cation pressure rule (20 bar for these La feeds) did not converge
  for LaCl3 at 125, 150 and 175 mM within the attempts; 15 bar (125 mM) and 10 bar (150 and 175 mM)
  converge, so these three are set in `INITIAL_PRESSURES` (found by trying 5, 10, 15 and 30 bar).
- Fits (2 significant figures; RMSE of H up to 1.3 for La permeate side, below 0.004 for S): the new values
  are close to the old ones, which supports that the conservative discretization changed the surrogates
  little. S: +1 (-0.72, -0.023, 0.71), +2 (-0.34, -0.033, 0.53), +3 (-0.055, -0.012, 0.082). H feed: +1
  (6.2, -0.065, 0.44), +2 (3.1, -0.064, 0.24), +3 (2, -0.064, 0.11). H permeate: +1 (110, -0.13, 0.95), +2
  (18, -0.09, 0.48), +3 (100, -0.085, 2.2).
- `multi_component_diafiltration.py` (Claude, outside `analysis/`): the hard-coded a, b, c of the S and H
  surrogates in `_initialize` were replaced by these values (the 4 tests of `test_multi_component_diafiltration.py`
  and 17 of the property package passed), then reverted at the author's request, who wants the updated
  parameters in a separate commit. The model file is unchanged here; the values above (and the fits CSV) are
  what to put there.
- Check (VM, with the new values temporarily in the model file): initializing the 33 cases with the new
  surrogates (single attempt, default pressure) converges
  for all Ca, all La up to 100 mM and Na except 40 and 50 mM; the converged solutions equal the constant-guess
  ones (difference of S below 1e-15). Na 40 and 50 mM also fail with the old coefficients, and La 125 to
  200 mM fail at the default 20 bar start (a pressure window issue, not the surrogates; not checked with the old
  coefficients).
- `build_model.py`: the module docstring no longer says "until the surrogates are re-fit"; it says the analyses use
  `use_surrogates=False` so that their results do not depend on the surrogates, and that the solves of `04` are
  used to re-fit and check them (true whether or not the new values are in the model file yet).

## Planned / not yet done
- NFE study across Li, Co, Al single salts and Phi / Dm/l extremes; NFE_z study for the other case studies.
- Final comparison to data with the identified parameters; pressure ladder for the cases whose default start fails (Na 40 and 50 mM and La above 100 mM with the surrogates).
- Formalize the multiple-solutions check (`stop_at_first=False`, full-state comparison
  across starting pressures and guesses, as done ad hoc for Li+Co at NFE = 10) and run
  it for every case study. The NFE study itself stops at the first successful solve.
### 2026-12-11: surrogate coefficients in the model, single-salt validation figure (Claude, at the author's direction)
Author committed the `04` work and asked to put the new surrogate coefficients into the model and to
recreate `permeate_conc_data_comparison_single_salts.png` from `data_comparison_plots`
(`multi_component_analysis.py`, branch `revise-partitioning`) with the new data, using the new colors and
markers per cation but keeping the open (measured) and transparent closed (predicted) markers.
- `multi_component_diafiltration.py` (Claude, outside `analysis/`): the S and H surrogate coefficients of
  `_initialize` are the values of `results/initialization_surrogate_fits.csv` at 2 significant figures (the
  La H values are unchanged at that precision); the 4 tests of `test_multi_component_diafiltration.py` pass.
- `05_single_salt_validation.py` (Claude, from `data_comparison_plots`): the predicted permeate concentrations
  are read from the parameter sweep CSVs at the identified parameters (`DEFAULT_PHI`, `DEFAULT_DM_OVER_L`; Phi_Cl
  0.05, Dm/l 60), the measured ones from the same files, so there are no new solves. Predicted values are closed
  circles with alpha 0.6 (marker size 10 as in the original) and measured values open squares with thin error bars
  (0.8 pt lines, small caps) of 3 % of the permeate concentration (ICP-OES) and 0.93 % of the feed concentration
  (a conductivity probe error, as in the original). The author compared the alternatives Claude tried (error bars on open circles, a shaded
  band, shaded ovals behind the points) and chose the squares with thin bars, because the shape separates measured
  from predicted values and the bars are not lost inside the markers for the larger errors; for Ca, La and
  low-concentration Na the bars are still mostly inside the squares. The y = x line and the inset for the La range
  are kept; colors are the Tol bright blue, red and green of the original figure (set in the script, not in
  `figure_style`, because the author found the repo palette's yellow hard to see, first with the shaded versions and then in general). The legend follows
  the original: a circle in each cation's color, an open black square (measured) and a closed transparent black
  circle (predicted); the cations differ by color only (the author found per-cation shapes confusing).
- At the identified parameters the sweep metrics are: Na MAE 2.08 mM, MAPE 7.6 %, RMS z 3.9; Ca 0.343 mM, 5.2 %,
  2.4; La 0.037 mM, 10.0 %, 3.9. Na is predicted below the measured value at high feed (about 4 mM low at 91 mM),
  as expected since the grid-best Na point is Phi 0.6 with Dm/l 80 (MAE 1.38 mM).

