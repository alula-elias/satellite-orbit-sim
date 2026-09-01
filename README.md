# Satellite Orbit Simulation & Uncertainty Analysis

A from-scratch Python implementation of satellite orbital dynamics — built up in layers from basic Newtonian gravity to numerical integration, perturbation modelling, and (upcoming) Monte Carlo uncertainty quantification, mirroring core flight dynamics and mission analysis workflows.

**Status:** 
 In progress — Stages 1–2 of 6 complete

---

## Aim

To implement and validate the physics and numerical methods used in real astrodynamics, culminating in a Monte Carlo analysis of how position uncertainty grows over time — the same kind of analysis flight dynamics teams use for orbit determination confidence and conjunction assessment (collision risk screening).

---

## Progress

### Stage 1 — Two-Body Problem
Implemented Newtonian gravity (`physics.py`) and a semi-implicit Euler integrator. Simulated both circular and elliptical orbits, animated the results, and validated simulated orbital periods against Kepler's third law.

**Result:**
- Circular orbit: 0.003% error vs. analytical period
- Elliptical orbit: 0.005% error vs. analytical period (semi-major axis derived via the vis-viva equation)

`physics.py` · `stage1_two_body.py`

### Stage 2 — Numerical Integration (RK4)
Implemented 4th-order Runge-Kutta (RK4) integration and compared it against two Euler variants — explicit (naive) Euler and the semi-implicit Euler from Stage 1 — over 50 orbits, using orbital energy conservation as the validation metric (energy should stay constant in an undisturbed two-body orbit; any drift is purely integrator error).

**Result:**
| Integrator | Energy drift after 50 orbits |
|---|---|
| Explicit Euler | 31.34% |
| Semi-implicit Euler | -0.0001% |
| RK4 | -0.0000% |

Visualized as a side-by-side animation: explicit Euler's orbit visibly spirals outward as it gains energy, while RK4 retraces a stable, unchanging orbit.

`stage2_rk4.py`

### Stage 3 — J2 Perturbation
Extended the force model to 3D and added Earth's J2 oblateness perturbation, simulating an ISS-inclination (51.6°) orbit. Validated by comparing the simulated nodal regression (RAAN drift) rate against the standard analytical approximation from astrodynamics.

**Result:**
- Simulated RAAN drift: -4.78290 deg/day
- Analytical RAAN drift: -4.75901 deg/day
- Error: 0.502%

`stage3_j2.py`

### Stage 4 — Hohmann Transfer
Simulated a Hohmann transfer manoeuvre — the minimum-fuel method for moving between two circular orbits using two burns and a coasting ellipse — from a 500 km altitude orbit to a 20,000 km altitude orbit. Validated by comparing the simulated radius and speed reached at the end of the transfer ellipse against the analytical (vis-viva) prediction.

**Result:**
- Burn 1 (departure): 1977.30 m/s
- Burn 2 (arrival): 1388.12 m/s
- Total delta-v: 3365.43 m/s
- Transfer time: 10,662.7 s (2.96 hours)
- Radius error at arrival: 0.0000%
- Speed error at arrival: 0.0000%

`stage4_hohmann.py`

### Stage 5 — Consolidation 
Refactored the stage-specific integrators from Stages 1–3 into a single, general-purpose `propagate()` function (plus a memory-efficient `propagate_final_state_only()` variant for Stage 6's Monte Carlo runs). Validated as a regression test: rerunning Stage 1's and Stage 2's exact scenarios through the new consolidated function.

**Result:**
- Kepler's third law regression: 0.003% error (matches Stage 1 exactly)
- Energy conservation regression: -0.0000% drift over 50 orbits (matches Stage 2 exactly)

`stage5_consolidation.py`

### Stage 6 — Monte Carlo Uncertainty Analysis
The project centrepiece: propagated 200 slightly perturbed initial states (100 m position, 0.05 m/s velocity uncertainty, per axis) forward over 10 orbits using the Stage 5 consolidated propagator, to quantify how position uncertainty compounds over time. Validated via a zero-noise sanity check and a monotonic-growth check, rather than an external analytical formula.

**Result:**
- Zero-noise sanity check: 0.000000 m spread (confirms no artificial dispersion bug)
- Growth: monotonic and approximately **linear**, from 175 m at t=0 to 21,492 m after 10 orbits — consistent with a small, fixed velocity uncertainty producing a fixed period difference that accumulates evenly, orbit after orbit

This mirrors the core question behind orbit determination confidence and conjunction assessment in real flight dynamics operations: a satellite's position can't be trusted indefinitely from a single old estimate, since a realistic ~100 m/0.05 m/s initial uncertainty compounds to over 21 km of position uncertainty within just 10 orbits (under 16 hours).

`stage6_montecarlo.py`

---

## Repository Structure

```
satellite-orbit-sim/
├── physics.py                 # Core gravity model: two-body Newtonian gravity,
│                               # J2 perturbation, and combined total_acceleration()
├── stage1_two_body.py         # Stage 1: semi-implicit Euler, Kepler validation
├── stage2_rk4.py               # Stage 2: RK4 integrator, three-way integrator comparison
├── stage3_j2.py                 # Stage 3: J2 perturbation, RAAN drift validation
├── stage4_hohmann.py           # Stage 4: Hohmann transfer, delta-v and transfer time
├── stage5_consolidation.py     # Stage 5: consolidated propagate() function for Stage 6
├── stage6_montecarlo.py        # Stage 6: Monte Carlo uncertainty analysis (capstone)
├── analysis.ipynb              # Full project narrative: methodology, code, plots, results
├── README.md
└── .gitignore
```

---

## Running the Simulations

```bash
git clone https://github.com/alula-elias/satellite-orbit-sim.git
cd satellite-orbit-sim
python -m venv venv
venv\Scripts\activate       # Windows
pip install numpy scipy matplotlib

python stage1_two_body.py
python stage2_rk4.py
```

---

## Notebook

The full project narrative — methodology, code, plots, and results for each stage — is available in [`analysis.ipynb`](analysis.ipynb).

---

## Purpose

This project is built to demonstrate the process of applying the physics and numerical methods underlying operational astrodynamics from scratch, replicating the kind of work done in mission analysis and flight dynamics, with every stage validated against analytical ground truth rather than assumed correct.
