"""
stage5_consolidation.py

Stage 5: consolidate the simulation logic built across Stages 1-4 into
a single, general-purpose propagation function. This is infrastructure
work, not new physics -- its job is to give Stage 6's Monte Carlo
analysis one clean function it can call hundreds of times with varied
initial conditions, rather than duplicating stage-specific setup code.

Validation here is a regression test: the consolidated function must
reproduce the already-validated results from Stage 1 (Kepler's third
law) and Stage 2 (energy conservation) before it's trusted for
Stage 6.
"""

import numpy as np
import matplotlib.pyplot as plt
from physics import MU_EARTH, EARTH_RADIUS, total_acceleration


def propagate(initial_position, initial_velocity, dt, t_final, include_j2=False):
    """
    General-purpose RK4 orbit propagator.

    This is the single function used by every stage from here on,
    replacing simulate_orbit (Stage 1), simulate_orbit_rk4 (Stage 2),
    and simulate_orbit_rk4_3d (Stage 3) with one consolidated version.
    It always works in 3D (2D cases simply keep z = 0 throughout) and
    optionally includes the J2 perturbation.

    Parameters
    ----------
    initial_position : array-like, shape (3,)
        Starting [x, y, z] position, meters. For a planar case, pass
        z = 0.
    initial_velocity : array-like, shape (3,)
        Starting [vx, vy, vz] velocity, m/s.
    dt : float
        Time step size, seconds.
    t_final : float
        Total simulated duration, seconds. (Specifying duration
        directly, rather than a step count, makes this function easier
        to call consistently across many varied Monte Carlo runs in
        Stage 6.)
    include_j2 : bool, optional
        Whether to include the J2 perturbation. Defaults to False,
        matching the pure two-body assumption used in Stages 1, 2, 4.

    Returns
    -------
    times : np.ndarray, shape (num_steps,)
    positions : np.ndarray, shape (num_steps, 3)
    velocities : np.ndarray, shape (num_steps, 3)
    """
    num_steps = int(t_final / dt)

    position = np.array(initial_position, dtype=float)
    velocity = np.array(initial_velocity, dtype=float)

    times = np.arange(num_steps) * dt
    positions = np.zeros((num_steps, 3))
    velocities = np.zeros((num_steps, 3))

    def derivatives(pos, vel):
        return vel, total_acceleration(pos, include_j2=include_j2)

    for i in range(num_steps):
        positions[i] = position
        velocities[i] = velocity

        k1_v, k1_a = derivatives(position, velocity)
        k2_v, k2_a = derivatives(position + k1_v * dt / 2, velocity + k1_a * dt / 2)
        k3_v, k3_a = derivatives(position + k2_v * dt / 2, velocity + k2_a * dt / 2)
        k4_v, k4_a = derivatives(position + k3_v * dt, velocity + k3_a * dt)

        position = position + (dt / 6) * (k1_v + 2 * k2_v + 2 * k3_v + k4_v)
        velocity = velocity + (dt / 6) * (k1_a + 2 * k2_a + 2 * k3_a + k4_a)

    return times, positions, velocities


def propagate_final_state_only(initial_position, initial_velocity, dt, t_final, include_j2=False):
    """
    Same RK4 propagation as propagate(), but returns only the final
    position and velocity rather than the full history.

    Stage 6 will call this hundreds of times per Monte Carlo run; not
    storing the full trajectory for every run saves a large amount of
    memory when only the final dispersion (spread of end states)
    actually matters.

    Parameters and returns match propagate(), except only the final
    state is returned: (final_position, final_velocity).
    """
    num_steps = int(t_final / dt)

    position = np.array(initial_position, dtype=float)
    velocity = np.array(initial_velocity, dtype=float)

    def derivatives(pos, vel):
        return vel, total_acceleration(pos, include_j2=include_j2)

    for _ in range(num_steps):
        k1_v, k1_a = derivatives(position, velocity)
        k2_v, k2_a = derivatives(position + k1_v * dt / 2, velocity + k1_a * dt / 2)
        k3_v, k3_a = derivatives(position + k2_v * dt / 2, velocity + k2_a * dt / 2)
        k4_v, k4_a = derivatives(position + k3_v * dt, velocity + k3_a * dt)

        position = position + (dt / 6) * (k1_v + 2 * k2_v + 2 * k3_v + k4_v)
        velocity = velocity + (dt / 6) * (k1_a + 2 * k2_a + 2 * k3_a + k4_a)

    return position, velocity


def orbital_energy(position, velocity, mu=MU_EARTH):
    """Specific orbital energy -- see Stage 2 for full explanation."""
    r = np.linalg.norm(position)
    v = np.linalg.norm(velocity)
    return 0.5 * v**2 - mu / r


if __name__ == "__main__":

    # Regression test 1: reproduce Stage 1's Kepler validation
    # using the new consolidated propagate() function.
    altitude = 500e3
    r0 = EARTH_RADIUS + altitude
    v_circular = np.sqrt(MU_EARTH / r0)

    T_analytical = 2 * np.pi * np.sqrt(r0**3 / MU_EARTH)
    dt = 1

    times, positions, velocities = propagate(
        [r0, 0, 0], [0, v_circular, 0], dt, T_analytical * 1.05, include_j2=False
    )

    # Measure period via the same y=0 crossing method as Stage 1
    y_values = positions[:, 1]
    crossing_index = None
    for i in range(10, len(y_values) - 1):
        if y_values[i] < 0 and y_values[i + 1] >= 0:
            crossing_index = i
            break
    T_simulated = crossing_index * dt
    error_pct = abs(T_simulated - T_analytical) / T_analytical * 100

    print("Regression test 1: Kepler's third law (should match Stage 1's ~0.003%)")
    print(f"  Simulated period:  {T_simulated:.2f} s")
    print(f"  Analytical period: {T_analytical:.2f} s")
    print(f"  Error:             {error_pct:.3f}%\n")

    # Regression test 2: reproduce Stage 2's energy conservation
    # result using the new consolidated propagate() function.
    num_orbits = 50
    t_final_long = T_analytical * num_orbits

    _, positions_long, velocities_long = propagate(
        [r0, 0, 0], [0, v_circular, 0], dt, t_final_long, include_j2=False
    )

    energies = np.array([
        orbital_energy(positions_long[i], velocities_long[i])
        for i in range(len(positions_long))
    ])
    energy_drift_pct = (energies - energies[0]) / abs(energies[0]) * 100

    print("Regression test 2: energy conservation over 50 orbits (should match Stage 2's ~0.0000%)")
    print(f"  Final energy drift: {energy_drift_pct[-1]:.4f}%\n")

    # Plot: confirm the orbit still looks correct
    plt.figure(figsize=(5, 5))
    plt.plot(positions[:, 0], positions[:, 1])
    plt.scatter([0], [0], color='blue', label='Earth')
    plt.gca().set_aspect('equal')
    plt.title('Stage 5: Consolidated Propagator — Sanity Check Orbit')
    plt.xlabel('x (m)')
    plt.ylabel('y (m)')
    plt.legend()
    plt.show()

    if error_pct < 0.01 and abs(energy_drift_pct[-1]) < 0.01:
        print("PASSED: consolidated propagator matches prior stage-specific results.")
    else:
        print("WARNING: consolidated propagator results differ from prior stages -- investigate.")
