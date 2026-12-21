# Algorithmic Collusion under Lagged Economies of Density

This repository contains the code and raw results that reproduce the article:

> Thangavel, S. *Algorithmic Collusion under Lagged Economies of Density: Exact Forgiveness Thresholds for Decentralized Q-Learning.* 

The model is a logit pricing duopoly in which a firm's unit cost falls with its own sales volume k periods earlier: c_t = c0 − β ln(q_{t−k}/q_HH). The code does four things:

- It computes the exact forgiveness thresholds β\*(L,k) and β̄_pun for L-period punishment strategies over the full set of reachable histories.
- It verifies them with an independent automaton checker.
- It computes exact basins of attraction.
- It runs model-based decentralized Q-learning with explicit seeds.

The theory and analysis code is in Python, and the learners are in C. No Mathematica is needed.

## Requirements

- Python ≥ 3.9 with `numpy`, `scipy` and `matplotlib` (`pip install -r requirements.txt`).
- A C compiler (`gcc` or `clang`) and `make`.

## Quick start

```bash
pip install -r requirements.txt
make                      # builds the C learners into bin/
./run_all.sh              # every table into results/, all six figures into figures/ (about 85 minutes on two cores)
LDC_QUICK=1 ./run_all.sh  # smoke test with 1/20 of the learning runs (noisy)
```

Each script can also be run on its own, for example `python3 experiments/02_threshold_structure.py`.

## Contents

```
ldc/
  model.py         logit duopoly, density cost, memory-one strategies, best responses, exact basins
  thresholds.py    closed forms beta*(L,k) and beta_pun over the full history set (Lemmas 4.2, 4.3),
                   explicit enumeration of the reachable automaton, independent automaton checker
  learning.py      exploration-adjusted WSLS thresholds and calls to the C learners
  autstate.py      sigma_L on the product-automaton state: exploration-adjusted thresholds
  robustness.py    automaton checker under alternative cost specifications and price grids
src/               C sources of the model-based sample-batch learners (optional explicit seed argument)
experiments/       one script per result (below)
figures/           make_figures.py and Figures 1-6 (vector PDF and 300-dpi PNG)
results/           reference outputs, including raw seed-level results in JSON
```

## Mapping to the article

| Script | Article result | Runtime (2 cores) |
|---|---|---|
| `01_wsls_thresholds.py` | Table 1 | < 1 min |
| `02_threshold_structure.py` | Theorem 4.1 and Lemma 4.2 vs enumeration and the automaton checker; Table 2; Propositions 4.5–4.8 and Corollaries 4.9–4.10 over 144 configurations; minimum punishment length (§4.6) | ~10 min |
| `03_price_war_threshold.py` | Lemma 4.3, Observation 1, the 576-cell price-war count, and checker agreement in 336 cells | ~15 min |
| `04_asymmetric_firms.py` | Table 3, Lemma 4.12 on the pricing games | < 1 min |
| `05_three_price_thresholds.py` | Table 4 (full automaton, deviations to any price) | ~5 min |
| `06_lemma4_random_games.py` | Lemma 4.12 on 30,000 random games | < 1 min |
| `13_seed_replication.py` | Tables 6, 7, 9 and Figure 4 (10 or 5 explicit seeds × 600 runs; raw results in `results/seed_replication.json`) | ~40 min |
| `14_exact_basins.py` | Exact basins under sequential and inertia updating (§5) | ~5 min |
| `15_async_control.py` | Asynchrony in the control cells (§5.2) | ~3 min |
| `10_time_at_high_price.py` | Table 10; grim-trigger shares (§5.4) | ~5 min |
| `11_memory_two.py` | Table 11 (10 explicit seeds × 200 runs; raw results in `results/memory_two.json`) | ~4 min |
| `16_memory_two_exact_basins.py` | Table 12: exact basins over all 2^16 memory-two strategies, k ∈ {0,1,2}; thresholds of σ_L encoded on finite memory (§5.6; raw results in `results/memory_two_exact.json`) | ~4 min |
| `17_lag_tracking_learners.py` | Memory-two learner with the lag buffer in its state, k ∈ {0,1,2} (§5.6; 10 explicit seeds × 200 runs; raw results in `results/lag_tracking_learners*.json`) | ~8 min |
| `12_three_price_learning.py` | Table 13 (10 explicit seeds × 400 runs; raw results in `results/three_price_learning.json`) | ~5 min |
| `18_automaton_state_basins.py` | §5.7: σ_L thresholds on the product-automaton state (ε = 0 equals Table 2) and exact basins over all 2^20–2^22 strategies on that state, L ≤ 3, k ≤ 2 (raw results in `results/automaton_state_basins.json`) | ~35 min |
| `22_automaton_state_learners.py` | §5.7: batch learner on the automaton state, L = 1 and L = 2 (10 explicit seeds × 200 runs; `results/automaton_state_learners.json`) | ~8 min |
| `19_learner_gap.py` | §5.1: learner vs exact best responses vs neutral prior; error rates by state (10 seeds × 600 runs; `results/learner_gap.json`) | ~8 min |
| `20_async_mechanism.py` | Table 8: oracle decomposition of the asynchronous rise (5 seeds × 600 runs; `results/async_mechanism.json`) | ~20 min |
| `21_cost_robustness.py` | Table 16 and §7: thresholds under alternative cost specifications and a re-solved price grid (`results/cost_robustness.json`) | ~15 min |
| `07`–`09` `*_single_stream.py` | First-version learning tables (one parameter-derived stream per cell), kept for comparison | ~10 min each |
| `figures/make_figures.py` | All six figures, from code and the stored JSON results (`python3 figures/make_figures.py [n ...]` for selected figures): 1 method overview and σ_L automaton (diagram); 2 threshold against lag (closed forms); 3 learner against exact best responses and oracles (`learner_gap.json`, `async_mechanism.json`); 4 batch size (`seed_replication.json`); 5 basins against β by lag (`automaton_state_basins.json`); 6 robustness to the cost specification (`cost_robustness.json`) | ~1 min |

A 600-run memory-one cell at K = 20,000 takes about 5 seconds.

## Reproduction check

On 20 December 2026, `./run_all.sh` was run from a clean unzip of this repository on a two-core Intel Xeon (2.30 GHz) VM with 8 GB RAM. It finished in 85 minutes with exit code 0. All 31 reference outputs in `results/` (text tables and JSON) were reproduced byte for byte, and all six figures were pixel-identical. Every learner takes an explicit seed, so reruns are deterministic on the same compiler and platform.

## Revision note (theory)

The first version enumerated only the histories left by a single deviation from steady cooperation. That set is incomplete for k ≥ L + 2, and outside Assumption R for the price-war constraint. `ldc/thresholds.py` now does three things:

- It builds the reachable product automaton (phase × last-k action profiles) by breadth-first search over all action profiles.
- It uses the closed-form worst-case histories, which match explicit enumeration exactly.
- It provides `spe_threshold`, which tests every one-shot deviation at every reachable state without using any closed form.

`beta_star_single_cycle` reproduces the first-version formula, so the correction can be inspected.

## Learner

The learners are model-based sample-batch decentralized Q-learning (Arslan & Yüksel, 2017):

- Within a batch of K periods, policies are fixed and played ε-greedily.
- Each firm estimates rewards and transitions and solves the estimated MDP by value iteration.
- A firm keeps its policy if that policy is greedy in every state. Otherwise it switches to the greedy policy with probability 1 − η (η = 0.1).

The defaults are δ = 0.95, ε = 0.05, K = 20,000 and 60 batches.

Random numbers come from xorshift64. When the optional final seed argument is given, the generator is initialized from a fixed hash of the seed and the cost mode, followed by 64 warm-up draws, and the seed is not derived from β. Without it, the stream is derived from the parameters (the first version's behavior).

### Simulator arguments

| Binary | Arguments |
|---|---|
| `dqm2` | beta lag delta eps K batches runs pL pH tol eta a mu [seed] |
| `dqasync` / `dqgt` | beta lag delta eps K batches runs pL pH a mu jitter async [seed] |
| `dqm_m2t` | beta lag delta eps K batches runs pL pH [seed] |
| `dqm_m2r` | beta lag delta eps K batches runs pL pH seed |
| `dq3` | beta lag delta eps K batches runs a mu pN pM seed (seed not mixed with beta) |
| `dqmk` | M lag beta delta eps K batches runs pL pH a mu seed (memory M ∈ {1,2,3}, lag ≤ M) |
| `m2basins` | beta lag delta eps pL pH a mu (exact memory-two basins, lag ∈ {0,1,2}; set `M2_VERBOSE=1` to list every equilibrium) |
| `dqaut` | L B lag beta delta eps K batches runs pL pH a mu seed (state = σ_L phase × last B profiles; lag ≤ B ≤ 3) |
| `autbasins` | L B lag beta delta eps pL pH a mu (exact basins on the reachable automaton state, at most 24 states) |
| `dqdiag` | as `dqm2` plus a final mode: 0 learner (identical draws to `dqm2`), 1 exact best responses, 2 neutral prior |
| `dqasyncdiag` | as `dqasync` plus a final mode: 0 learner (identical draws), 1–3 exact best responses to the rival's current, time-weighted or visit-weighted play |

`lag` is 0 for static costs and 1 for a one-period lag. `dqm2`, `dqasync`, `dqgt`, `dqm_m2t`, `dqm_m2r` and `dq3` support only k ∈ {0, 1}. `dqmk` and `m2basins` take the lag k as the number of periods; their state holds the last M (or two) action profiles, so the lag buffer is part of the state.

## Execution environment

The reference outputs were produced on a two-core Intel Xeon (2.30 GHz) virtual machine with 8 GB RAM, running Ubuntu 24.04, Python 3.13 (NumPy 2.5.3, SciPy 1.18.1, Matplotlib 3.11.2) and GCC 13.3.

## License

MIT (see `LICENSE`). This covers the code and the raw results in `results/`.
