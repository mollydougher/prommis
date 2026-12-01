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
- Problem framing and the decision to apply the backward difference to the whole
  product q_r*c_{k,r}; direction to reuse existing code and style, keep code
  concise, and build and test the feature before any further analysis.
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

#### Findings (from running the previous, non-conservative unit model)
- Water balance closed to 0.0; component balances did not.
- The error equals `-sum_n (q_n - q_{n-1})(c_n - c_{n-1})` to 4+ decimals, i.e.
  it is entirely due to evaluating the substituted `c * dq/dx` term at node n
  instead of n-1 (the discrete product rule). This is the term Copilot flagged.
- Error was first order in element size: halving the element width halved it.
  Li+Co flowsheet case, Co abs. error: NFE_x=5: 15.38, 10: 7.54, 20: 3.73,
  40: 1.86, 80: 0.93 mol/h. A 0.01 mol/h tolerance via NFE_x alone would need
  O(10^3) elements.
- The diagnostic scripts that produced these numbers are not part of this
  commit; they are committed separately with the analysis.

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

#### Results
- Component balances (Li, Co, Al as applicable) close to within 1e-6 mol/h in
  all 12 solved unit-model test cases and in the two-salt flowsheet test.
- The old scheme overestimated the outflow, so regression values shift (e.g.
  at NFE_x = 10 by up to about 0.3% in retentate concentration and 0.7% in Co
  permeate concentration for the Li+Co case).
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

### 2026-12-01: initializer guess options (Claude, at the author's direction)
Design (author): `None` selects the concentration-dependent surrogates for the
sieving (S) and partition (H_feed, H_perm) coefficients; a value selects a
constant.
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
