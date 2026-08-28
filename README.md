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

### Stage 5 — Consolidation *(upcoming)*
Refactor into a reusable simulation function, ready to be re-run many times with varied initial conditions.

### Stage 6 — Monte Carlo Uncertainty Analysis *(upcoming)*
Run hundreds of simulations with small variations in initial conditions to visualize how position uncertainty compounds over time — directly applicable to orbit determination confidence and conjunction assessment.

---

## Repository Structure

```
satellite-orbit-sim/
├── physics.py           # Reusable gravity model (two-body Newtonian)
├── stage1_two_body.py   # Stage 1: Euler integration, Kepler validation
├── stage2_rk4.py        # Stage 2: RK4 integration, integrator comparison
├── stage3_j2.py        # Stage 3: j2 pertubation validated against RAAN drift
└── README.md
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
