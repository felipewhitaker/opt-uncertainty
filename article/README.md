# `article` — Maintenance scheduling with a decision-dependent failure hazard

A small OR study comparing three maintenance strategies for an ageing
generator, head-to-head on simulated revenue:

| policy    | description                                                       |
|-----------|-------------------------------------------------------------------|
| do-nothing | never maintain                                                    |
| nominal   | plan with the failure hazard, trust scenario means (ρ = 0 MILP)   |
| robust    | plan against a joint ambiguity set over scenarios AND failures (ρ > 0) |

The headline quantities: **value of planning** (nominal − do-nothing) and
**robustness premium** (nominal − robust), both from paired simulations.

---

## Layout (11 files → 9)

```
article/
├── data.py            scenarios, hazard, age profiles, crew calendar, Solution
├── hydrate.py         OPTIONAL: ONS 2025 generation + CCEE 2025 PLD loader
├── simulate.py        Monte Carlo realizations (multi-failure, cached hazard)
├── backtest.py        THE experiment: 3 policies, common random numbers
├── reporting.py       CSV persistence (long format)
├── visualization.py   three-panel figure for any model's solution
├── main.py            CLI
└── models/
    ├── robust.py      KL-ball worst case (exponential tilt + bisection)
    └── multistage.py  nominal MILP (ρ=0) / robust planner (ρ>0)
```

## Getting started

```bash
uv sync --all-extras                      # see pyproject.toml

uv run python -m article.main --check            # rolling(ρ=0) must equal the MILP
uv run python -m article.main                    # nominal MILP + figure
uv run python -m article.main --rho 0.05         # robust planner + figure
uv run python -m article.main --nsim 1000 --outdir results    # THE comparison
```

---

## Design decisions

### 1. The three policies and why the comparison is clean

The simulator's world is *exactly* the nominal planner's model: age is a deterministic function of the window list (window starts reset it; failures do NOT reset age — a corrective repair restores function, not the preventive schedule), scenarios are drawn from the module's generator, and failures follow the true linear hazard. Consequently the nominal MILP is optimal **in expectation**, and the robust policy's average shortfall is a pure **robustness premium** — nothing is entangled with model mismatch. The do-nothing row sets the scale: value of planning = nominal − do-nothing.

### 2. One model module, two regimes (`models/multistage.py`)

Both regimes plan the full 4-week horizon with ≤ 1 window per week:
- **ρ = 0, nominal MILP.** Age uses the exact big-M incremental recursion keyed on window *starts* (age = 0 at a start hour, +1 every hour thereafter — aligned with `age_profile_multi` and the simulator). Objective: E_sc[downtime] + crew + Σ_t λ_t·L̄_t.
- **ρ > 0, robust planner.** Coordinate refinement from the empty plan: sweep weeks, try every start slot and skip holding other weeks fixed, score the COMPLETE plan with a **joint DD-DRO objective**, accept strict improvements only → monotone descent, guaranteed termination. At ρ = 0 the joint objective reduces exactly to the MILP objective, so the MILP is the global benchmark and `--check` verifies the implementation.

### 3. The joint ambiguity set is one object, not two (`models/robust.py`)

The robust planner's ball lives on the **product** of (a) the uniform scenario distribution π over (g, p) paths and (b) the plan-conditioned failure distribution λ(plan): points j = (scenario, failure hour), nominal probabilities π_sc·λ_t, losses ℓ_j = downtime_sc(plan) + L_sc[t]. The worst case over KL(q ‖ π⊗λ) ≤ ρ is the exponential tilt q ∝ p·exp(b·ℓ) (found by bisection; corner mass if the ball swallows it) — the same routine the single-week DRO used, now on an N_SCEN × (T_TOT+1) vector. Exogenous and endogenous robustness are handled simultaneously; no variant comparison (per project decision).

### 4. Simulator: multi-failure, cached, CRN-disciplined (`simulate.py`)

Per-hour Bernoulli(λ_t) draws (several failures per week possible, seed-dependent; ≥ OUTAGE hours apart); age is precomputable per policy (failures don't touch it), so the hazard vector is computed once and memoized per window tuple. Exactly one uniform per hour under every policy keeps common-random-number streams aligned → paired deltas have minimal variance. Planners' Σ λ_t·L̄_t remains the linearized expectation of this process (over-counts overlapping outages mildly — documented, harmless for relative comparisons).

### 5. Statistics the claims rest on

Paired per-simulation profit differences vs. the **nominal** reference, common random numbers (seeds `[BASE_SEED, i]` shared across policies). The backtest table shows all three policies with mean/std/p5 profit, E[fails] (may exceed WEEKS), crew, and paired Δ vs. nominal.

### 6. Crew calendar, optional hydration, in-place mutation

Unchanged from v3.1: `configure_calendar(datetime)` anchors hour 0 to real weekdays (default after hydration: first data hour; 2025-01-01 is a Wednesday); scenario arrays are mutated **in place** (shapes fixed at import); `hydrate.py` is opt-in — without `--hydrate` nothing external is touched. Delete `hydrate.py` + the `--hydrate` CLI block to remove it; no other file cares.

---

## Deliberate simplifications (know them before they bite)

- One window per week (cadence constraint); failures keep being drawn during windows and outages (revenue is zero there anyway).
- Equipment ages on the calendar during outages/windows until the next reset.
- LAM0, K, CREW_COST are placeholders. **Check the three policies produce distinct schedules** before believing any table: if ρ=0.05 barely moves the windows, raise ρ; if everyone maintains every week or nobody does, adjust K / CREW_COST (the data.py calibration note explains the knobs).
- Hydrated mode (real ONS MW × CCEE R$/MWh) makes outage losses dwarf CREW_COST=150 until rescaled; the hydration report prints the numbers.

## Maintenance-refactor log

- **v4:** project narrowed to the 3-policy comparison per decision review. Simulator reverted to cached-hazard form (repairs do not reset age — decision); robust planner generalized to the joint scenario × failure KL ball (single object, no variants); refinement warm-start enumerator removed (refine from empty plan); endogeneity, single-week linear/dddro models and the registry removed (tilt machinery kept in `models/robust.py`); new `--check` = rolling(ρ=0) ≡ MILP; backtest reports paired Δ vs. nominal with do-nothing shown; MILP start-based age reset (v3.2 fix) retained.
- **v3.1–v3.2:** hydration path, data-anchored calendar, multi-failure simulator, MILP age-semantics alignment.
- **v1–v2:** dead-code removal, memoization, typing fixes, pyproject.
