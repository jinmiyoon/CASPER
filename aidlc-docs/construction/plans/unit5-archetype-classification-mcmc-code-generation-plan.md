# Unit 5: Archetype Classification & MCMC — Code Generation Plan

> This plan is the single source of truth for Unit 5 Code Generation. Status: **PART 1 (Planning) approved — Part 2 PAUSED by user on 2026-12-05** (to be resumed later). No code has been changed for this unit yet; the only changes so far are this plan and AI-DLC tracking docs.

## Unit Context
- **Files in scope**: `casper/interface/interface_main.py` (549 lines), `casper/interface/MCMC_interface.py` (451), `casper/interface/MLE_priors.py` (242), `casper/interface/synthetic_functions.py` (186)
- **Batch touchpoints**: `Batch.archetype_classification()`, `Batch.mcmc_determination()`, `Batch.estimate_logg()`, `Batch.generate_synthetic()`
- **Dependencies**: Units 3 (GISIC Normalization) and 4 (Temperature Calibration & Extinction) — both COMPLETE
- **Risk note**: Highest scientific-risk unit — the core Bayesian parameter estimation engine (NFR-3: `interface_main.py` is one of the three highest-risk, previously untested modules)
- **Governing rules**: `.github/instructions/casper-python-style.instructions.md` (NumPy/astropy docstrings, preserve existing comments, output equivalence, README policy); NFR-1 (output equivalence, two-tier tolerance), NFR-3, NFR-6 (Property-Based Testing, full enforcement), FR-3 (`casper/utils/not_used/` may serve as an oracle)

## Current Test Coverage (found during planning)
| File | Existing tests | Gap |
|---|---|---|
| `interface_main.py` | **None** | All 7 functions: `synth_normalize`, `archetype_classify_MC`, `mcmc_determination`, `generate_synthetic`, `estimate_logg`, `kde_param_reflection`, `generate_kde_params` — highest priority |
| `MCMC_interface.py` | `test_MCMC_interface.py`: `kde_param`, `likelihood_params`, `chi_likelihood`, `chi_ll_refine` | `interp1d_synth_flux`, `chi_likelihood_C2`, `chi_ll_refine_C2` untested |
| `MLE_priors.py` | Only indirectly (patched in `test_MCMC_interface.py`) | `teff_lnprior`, `sigma_lnprior`, `default_param_edges`, `param_edges`, `default_feh_cfe_param_edges`, `ln_chi_square_sigma` have no direct tests |
| `synthetic_functions.py` | `test_synthetic_functions.py`: `normalize_synth_spectrum`, `ln_chi_square_sigma`, `CAII_CH_CHI_LH` | `get_interp()` / `get_grav_interp()` caching untested (pickle loads; needs mocking) |
| `Batch` (4 touchpoints) | **None** | Same gap pattern as Units 3 and 4 |

## Observations from planning (need no action unless noted)
1. **Dead code candidate**: `MLE_priors.feh_cfe_param_edges()` is not called anywhere in production code or tests (only `default_feh_cfe_param_edges()` is used). Same situation as Unit 1's `io_paths.py` — **needs your decision (Decision 1 below)**.
2. **Same-name, different-meaning functions**: `MLE_priors.ln_chi_square_sigma(obs, model, sigma)` (constant-sigma Gaussian log-likelihood, used by `MCMC_interface`) and `synthetic_functions.ln_chi_square_sigma(flux, synth, xi)` (truncated log chi-square PDF, used by `CAII_CH_CHI_LH`) are two **different formulas** with one name. They must **not** be merged (would change scientific output). Plan: document the distinction in each docstring; no rename without your approval (a rename touches many call sites).
3. **No random seed anywhere** (`np.random.normal` in `archetype_classify_MC`, `np.random.rand` for walker initialisation in `mcmc_determination`, unseeded `emcee`). Adding a seed would change behavior, so it is **out of scope**; tests will control randomness by patching `np.random` / `emcee` / `Pool` instead.
4. **Pickle loads** in `synthetic_functions.get_interp()`/`get_grav_interp()` already carry `# nosec` annotations (SECURITY-03/10 scope: trusted local model files). Unit 5 will verify these annotations remain and are justified; no change expected.
5. **Latent bug (found at Step 1, `MLE_priors.default_param_edges`)**: the loop `for item in sigma_array:` has `return 0.0` in its `else`, so it returns after checking only `sigma_array[0]` (e.g. `XI_CA`); `XI_CH` / `XI_C2` are never bounds-checked there, and an empty `sigma_array` returns `None`. The docstring says all values are validated. Partially masked by `sigma_lnprior` (Beta PDF is zero above 1) but **negative** `XI_CH`/`XI_C2` pass both checks (`sigma_lnprior` uses `abs(sigma)`). A fix could change MCMC results. **Needs your decision (Decision 4).**
6. **Latent bug (found at Step 1, `MCMC_interface.chi_likelihood*`)**: `MLE_priors.param_edges(teff, feh, carbon, [XI...], bounds)` passes the `bounds` string ("default"/"final") into the **`mcmc_bounds` slot**, leaving `bounds="default"`. So the "final"-phase MCMC bounds are never applied (and would be a `str`, not a dict). Dormant today because callers use the default phase, so no output depends on it. **Needs your decision (Decision 5).**

## Open Decisions
- **Decision 1** — `MLE_priors.feh_cfe_param_edges()` (unused): **ANSWERED 2026-12-05: A) move to `casper/utils/not_used/`.**
- **Decision 2** — NFR-6 property-based tests for this unit: A) implement Hypothesis tests (priors return finite-or-`-inf`, never NaN; `MLE_priors.ln_chi_square_sigma <= 0` and `== 0` when `obs == model`; `kde_param_reflection` stays inside its reflection bounds), B) example-based only and formally record NFR-6 as not fully satisfied for Unit 5 (as for Unit 4). **ANSWERED 2026-12-05: A) implement Hypothesis tests** (user also asked whether Unit 4 did A — it did not in its final state; Unit 4 descoped to example-based, only Unit 3 has a Hypothesis test).
- **Decision 3** — Regression gate: **ANSWERED 2026-12-05: A) single-star `param_file_single_star.dat`** (as Units 2–4; 1-of-4-star coverage caveat applies).
- **Plan approval**: user approved on 2026-12-05; all three decisions are now answered, so Part 2 may start.
- **Decision 4** — `default_param_edges` sigma loop (Observation 5): **ANSWERED 2026-12-05: C) defer and log.** The bug stays in place for now (current behavior preserved). Known issue: only `sigma_array[0]` is range-checked; empty array returns `None`. When resumed, the Hypothesis test for this function must either pin today's behavior as a characterization test or wait for a separate fix decision, so it does not fail on this known issue.
- **Decision 5** — `chi_likelihood*` passing `bounds` into the `mcmc_bounds` slot (Observation 6): **ANSWERED 2026-12-05: A) fix** (pass `mcmc_bounds=` and `bounds=` correctly). **Queued, not yet applied** because development is paused. Expected to change no output (callers always use the default phase), but must be confirmed by the regression gate on resume. Note: the corrected call requires a real `mcmc_bounds` dict for the "final" phase, so resuming needs a quick check of where, if anywhere, `bounds="final"` would be supplied.

## Pause note (2026-12-05)
**REVISIT THE TWO BUGS (Observations 5-6) BEFORE RESUMING Part 2** — the user explicitly asked that they be revisited when development resumes (Decision 4 is only deferred, not resolved).
User: "Why don't we defer and log what you found and pause the development for now because it may take a while." Part 2 steps below remain unchecked. On resume: apply Decision 1 (move `feh_cfe_param_edges`), Decision 5 fix, then proceed with Steps 1–8, with Decision 4 handled as described above.

## Plan Steps

- [ ] Step 1: Business Logic Generation (review only unless a gap is found)
  - [ ] 1a. Review docstrings across the four files against NumPy/astropy style; fix gaps without removing existing comments/docstrings (ask before removing any)
  - [ ] 1b. Review testability seams (Application Design Q5): `interface_main` functions take a `Spectrum` and use module-level `Pool`/`emcee`/`np.random` — confirm they can be tested by patching, with **no production-code seam changes** unless unavoidable (if unavoidable, ask first)
  - [ ] 1c. Add the docstring cross-reference clarifying the two `ln_chi_square_sigma` functions (Observation 2); no behavior change
  - [ ] 1d. Apply Decision 1 to `MLE_priors.feh_cfe_param_edges()` (and its now-unused imports, if any)
- [ ] Step 2: Business Logic Unit Testing
  - [ ] 2a. New `casper/tests/interface/test_interface_main.py` — first tests for `interface_main.py`: `synth_normalize`, `archetype_classify_MC` (patched RNG and synthesis, asserts `LL_DICT` / `ARCH_GROUP`), `kde_param_reflection`, `generate_kde_params`, `estimate_logg`, `generate_synthetic`, and `mcmc_determination` (patched `Pool` and `emcee.EnsembleSampler` so no real sampling runs)
  - [ ] 2b. New `casper/tests/interface/test_MLE_priors.py` — direct tests for `teff_lnprior`, `sigma_lnprior`, `default_param_edges`, `param_edges`, `default_feh_cfe_param_edges`, `ln_chi_square_sigma`
  - [ ] 2c. Extend `test_MCMC_interface.py` — `interp1d_synth_flux`, `chi_likelihood_C2`, `chi_ll_refine_C2`
  - [ ] 2d. Extend `test_synthetic_functions.py` — `get_interp()`/`get_grav_interp()` load-once caching (patched `pickle.load`/`open`)
  - [ ] 2e. Add 4 `Batch` touchpoint tests to `test_batch.py`: `archetype_classification()` (also checks the table file is overwritten, not appended), `mcmc_determination()`, `estimate_logg()`, `generate_synthetic()`
  - [ ] 2f. Property-based tests per Decision 2 (Hypothesis, with the PBT-04/06/07/08 generator-quality rules applied if option A)
  - [ ] 2g. Oracle-style checks (PBT-05): where a function is untouched by this unit the oracle is the pre-unit implementation at HEAD; record results in Step 3
- [ ] Step 3: Business Logic Summary — brief summary of what changed and why (including any bugs or dead code found)
- [ ] Step 4: Documentation Generation — README update only if user-visible behavior changed (expected: **no**, internal-only per FR-5); add a CHANGELOG line for any behavior-relevant change
- [ ] Step 5: Quality gates before regression run
  - [ ] 5a. `ruff check . --config=pyproject.toml` passes with no new errors (CI lint step; `not_used/` is excluded)
  - [ ] 5b. `ruff format --check` passes
  - [ ] 5c. Full test suite passes on Python 3.11 (matches CI)
- [ ] Step 6: Regression Verification (per Decision 3)
  - [ ] 6a. Fast dev-loop check with `param_file_single_star.dat`, confirm no errors
  - [ ] 6b. Gate run vs. `regression_baseline/unit0_baseline/scatter2_*`
    - Tier 1 (deterministic): `snr.csv` and `temp_cal_table.txt` must be identical
    - Tier 2 (stochastic, 2σ tolerance): TEFF/FEH/CFE/AC/LOGG point estimates within 2σ of reported error
    - If production code in `interface_main.py` / `MCMC_interface.py` / `MLE_priors.py` / `synthetic_functions.py` changed beyond docstrings or moving dead code, also run a before/after bit-for-bit comparison of the deterministic functions (priors, likelihoods, `interp1d_synth_flux`, `normalize_synth_spectrum`) as was done for the Unit 3 maintenance fix
- [ ] Step 7: Update `aidlc-state.md` and `audit.md` **in the same interaction** as each completed step (checkbox discipline)
- [ ] Step 8: Commit — one commit for this unit (per Units Generation Q4 = A), only after Step 6 passes; push only on your instruction

## Story/Requirement Traceability
Per `unit-of-work-story-map.md`: FR-2, FR-3 (oracle use of `not_used/` originals where applicable), FR-4, NFR-1, NFR-2, NFR-3 (first tests for `interface_main.py`), NFR-6 (PBT — per Decision 2), SECURITY-03 / SECURITY-10 (pickle-load review).

## Estimated Scope
~8 steps, about 5 new/extended test files plus about 4 `Batch` tests; expected **no or minimal production-code changes** (docstrings, one dead-code move). Largest effort is mocking `Pool`/`emcee` for `mcmc_determination`.
