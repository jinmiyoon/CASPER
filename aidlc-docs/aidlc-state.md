# AI-DLC State Tracking

## Project Information
- **Project Type**: Brownfield
- **Start Date**: 2026-08-08T00:00:00Z
- **Current Stage**: CONSTRUCTION - Unit 4 complete, Unit 5 plan approved, Part 2 (generation) PAUSED by user (2 latent bugs found; see Unit 5 plan)

## ⚠️ REVISIT ON RESUME — Unit 5 open bugs (do not skip)
Development was paused on 2026-12-05 before any Unit 5 code changed. **Before starting Unit 5 Part 2, review these with the user and confirm what to do:**
1. **`MLE_priors.default_param_edges` (deferred, Decision 4 = C)** — the `for item in sigma_array` loop returns on the first element, so only `sigma_array[0]` (`XI_CA`) is range-checked; `XI_CH`/`XI_C2` are never checked there; an empty array returns `None`. Negative `XI_CH`/`XI_C2` currently pass. Fixing it may change MCMC results, so it needs an explicit decision (fix + regression gate, or keep as a documented known issue). **The user wants to revisit this when development resumes.**
2. **`MCMC_interface.chi_likelihood`, `chi_likelihood_C2`, `chi_ll_refine`, `chi_ll_refine_C2` (queued fix, Decision 5 = A)** — `param_edges(..., bounds)` passes the `"default"`/`"final"` string into the `mcmc_bounds` slot, so "final" MCMC bounds are never applied. Fix is approved but not yet applied; first check where `"final"` would be supplied and confirm via the regression gate that outputs do not change.
Details: `aidlc-docs/construction/plans/unit5-archetype-classification-mcmc-code-generation-plan.md` (Observations 5-6, Decisions 4-5, Pause note).

## Execution Plan Summary
- **Total Stages**: 9 (2 completed pre-planning + Workflow Planning + Application Design + Units Generation + Code Generation x6 units + Build and Test)
- **Stages to Execute**: Workflow Planning, Application Design, Units Generation, Code Generation (per unit x6, lightweight), Build and Test (comprehensive)
- **Stages to Skip**: User Stories (refactor-only, no user-facing feature), per-unit Functional Design / NFR Requirements / NFR Design / Infrastructure Design (hybrid rollout keeps Construction lightweight)
- **See**: `aidlc-docs/inception/plans/execution-plan.md` for full analysis and unit sequencing

## Workspace State
- **Existing Code**: Yes
- **Reverse Engineering Needed**: Yes
- **Workspace Root**: /Users/jyoon/GitHub/research_repos/CASPER

## Rollout Approach (User-Selected)
- **Mode**: Hybrid
  - INCEPTION: Full rigor (Reverse Engineering, Requirements Analysis, Application Design, Units Generation — all comprehensive/standard depth)
  - CONSTRUCTION: Lightweight per unit (skip Functional Design / NFR Requirements / NFR Design / Infrastructure Design; go straight to Code Generation, governed by `.github/instructions/casper-python-style.instructions.md`)
  - BUILD AND TEST: Comprehensive (unit + integration + regression baseline diff + property-based tests)

## Extension Configuration
| Extension | Enabled | Decided At |
|---|---|---|
| Security Baseline | Yes (scoped — most rules N/A for a local non-networked package; SECURITY-03, SECURITY-10 applicable and actionable) | Requirements Analysis |
| Property-Based Testing | Yes (full enforcement, Hypothesis framework) | Requirements Analysis |
| Resiliency Baseline | No | Requirements Analysis |

## Code Location Rules
- **Application Code**: Workspace root (NEVER in aidlc-docs/)
- **Documentation**: aidlc-docs/ only
- **Structure patterns**: See code-generation.md Critical Rules

## Stage Progress
- [x] Workspace Detection — Brownfield confirmed
- [x] Reverse Engineering — Approved by user
- [x] Requirements Analysis — Approved by user
- [x] User Stories — Skipped (refactor-only cycle, no new user-facing feature; confirmed via Requirements Analysis Q1)
- [x] Workflow Planning — Approved by user
- [x] Application Design — Approved by user
- [x] Units Generation — Approved by user
- [x] Unit 0 (pre-Construction baseline) — COMPLETE, committed (ff90389)
- [x] Unit 1: I/O & Configuration — COMPLETE, committed (d201a87). 23 new tests, 89/89 passing, regression gate passed (Tier 1 exact, Tier 2 max 1.40σ)
- [x] Unit 2: Spectrum Loading & Preprocessing — COMPLETE, committed. 40 new tests, 129/129 passing, regression gate passed on single-star run (Tier 1 exact, Tier 2 max 0.025σ; coverage caveat: 1 of 4 stars only, per user instruction)
- [x] Unit 3: GISIC Normalization — COMPLETE, committed. 16 new tests, 146/146 passing, regression gate passed on single-star run (Tier 1 exact, Tier 2 max 1.104σ; band_check bugfix applied per user decision A, larger deviation than Unit 2 is expected since this is a real behavior change)
- [x] Unit 4: Temperature Calibration & Extinction — COMPLETE, committed. No production code changes; 7 new `Batch` touchpoint tests + 2 expanded example-based tests (NFR-6 PBT candidates descoped per user decision, recorded in requirements.md/story map). 153/153 passing, regression gate passed on single-star run (Tier 1 exact, Tier 2 max 1.203σ — zero code change, so purely natural stochastic scatter)
- [x] Maintenance (post-Unit 4, outside the unit loop): CI lint/test failures fixed (commits 55e032a, 8a68051; CI run 47571606452 green). Touched Unit 1 `user_config.py` and Unit 3 `gisic/spectrum.py`, `gisic/__init__.py` with bit-identical normalization/config outputs verified; see audit.md
- [ ] Unit 5: Archetype Classification & MCMC — PLAN APPROVED (Decisions 1-5 recorded), Part 2 PAUSED by user; no code changed yet. Known deferred issue: `MLE_priors.default_param_edges` only checks `sigma_array[0]` (Decision 4 = defer). Queued fix: `chi_likelihood*` passes `bounds` into the wrong `param_edges` slot (Decision 5 = fix on resume). See `aidlc-docs/construction/plans/unit5-archetype-classification-mcmc-code-generation-plan.md`
- [ ] Unit 6: Output Generation & Plotting
- [ ] Build and Test (comprehensive)
