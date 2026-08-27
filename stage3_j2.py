"""
stage3_j2.py

Stage 3: add Earth's J2 oblateness perturbation to the force model and
simulate an inclined orbit in 3D. Validates the result by comparing the
simulated nodal regression rate (drift of the orbital plane's
orientation, RAAN) against the standard analytical approximation
formula from astrodynamics.
"""

import numpy as np
import matplotlib.pyplot as plt
from physics import MU_EARTH, EARTH_RADIUS, J2_EARTH, total_acceleration


def simulate_orbit_rk4_3d(initial_position, initial_velocity, dt, num_steps, include_j2=True):
    """
    Simulate a 3D orbit using RK4 integration, with or without J2.

    Same RK4 structure as Stage 2, generalized to 3D and using
    total_acceleration (two-body + optional J2) instead of the
    pure two-body function.

    Parameters
    ----------
    initial_position : array-like, shape (3,)
        Starting [x, y, z] position, meters.
    initial_velocity : array-like, shape (3,)
        Starting [vx, vy, vz] velocity, m/s.
    dt : float
        Time step size, seconds.
    num_steps : int
        Number of steps to simulate.
    include_j2 : bool, optional
        Whether to include the J2 perturbation. Set False to generate
        an unperturbed baseline for comparison.

    Returns
    -------
    positions : np.ndarray, shape (num_steps, 3)
    velocities : np.ndarray, shape (num_steps, 3)
        Returned alongside positions since RAAN calculation (below)
        needs both position and velocity at each step.
    """
    position = np.array(initial_position, dtype=float)
    velocity = np.array(initial_velocity, dtype=float)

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

    return positions, velocities


def compute_raan(position, velocity):
    """
    Compute the Right Ascension of the Ascending Node (RAAN) from a
    single position/velocity state.

    RAAN describes the orientation of the orbital plane around Earth's
    polar (z) axis — the angle, measured eastward, from a reference
    direction to the point where the orbit crosses the equatorial
    plane heading northward (the "ascending node").

    Parameters
    ----------
    position : np.ndarray, shape (3,)
    velocity : np.ndarray, shape (3,)

    Returns
    -------
    float
        RAAN in radians.
    """
    # Specific angular momentum vector: h = r x v. This vector is
    # normal (perpendicular) to the orbital plane — its direction
    # fully defines the plane's orientation.
    h = np.cross(position, velocity)

    # The node vector points toward the ascending node: it's the
    # intersection of the orbital plane with the equatorial (x-y)
    # plane, found via the cross product of "up" (z-axis) and h.
    z_axis = np.array([0, 0, 1])
    n = np.cross(z_axis, h)

    raan = np.arctan2(n[1], n[0])
    return raan


def analytical_raan_drift_rate(a, e, i, mu=MU_EARTH, j2=J2_EARTH, r_earth=EARTH_RADIUS):
    """
    Standard first-order analytical approximation for the secular
    (steadily-accumulating) RAAN drift rate caused by J2.

    This is the independent "ground truth" formula Stage 3 validates
    against — playing the same role Kepler's third law played in
    Stage 1.

    Parameters
    ----------
    a : float
        Semi-major axis, meters.
    e : float
        Eccentricity (0 for circular).
    i : float
        Inclination, radians.
    mu, j2, r_earth : float, optional
        Standard constants, default to Earth's values.

    Returns
    -------
    float
        RAAN drift rate, radians/second.
    """
    n = np.sqrt(mu / a**3)  # mean motion
    p = a * (1 - e**2)  # semi-latus rectum
    raan_dot = -1.5 * n * j2 * (r_earth / p) ** 2 * np.cos(i)
    return raan_dot


if __name__ == "__main__":

    # Set up an inclined circular orbit 
    # Inclination must be non-zero (not equatorial) for J2's nodal
    # regression to be observable at all.
    altitude = 500e3
    r0 = EARTH_RADIUS + altitude
    inclination = np.radians(51.6)  # ISS-like inclination, a realistic choice

    v_circular = np.sqrt(MU_EARTH / r0)

    # Initial position on the ascending node (on the equator), initial
    # velocity tilted by the inclination angle.
    initial_position = [r0, 0, 0]
    initial_velocity = [
        0,
        v_circular * np.cos(inclination),
        v_circular * np.sin(inclination),
    ]

    dt = 1
    T_orbit = 2 * np.pi * np.sqrt(r0**3 / MU_EARTH)
    num_orbits = 200  # need many orbits for RAAN drift to accumulate visibly
    num_steps = int(T_orbit * num_orbits / dt)

    print(f"Simulating {num_orbits} orbits with J2 perturbation...")
    positions, velocities = simulate_orbit_rk4_3d(
        initial_position, initial_velocity, dt, num_steps, include_j2=True
    )

    # Measure RAAN drift over time 
    # Sample RAAN once per orbit (not every step) — RAAN is only
    # meaningfully defined/stable once per orbit, and this keeps the
    # calculation fast.
    steps_per_orbit = int(T_orbit / dt)
    sample_indices = np.arange(0, num_steps, steps_per_orbit)

    raan_history = np.array([
        compute_raan(positions[i], velocities[i]) for i in sample_indices
    ])

    # Unwrap in case RAAN crosses the -pi/pi boundary
    raan_history_unwrapped = np.unwrap(raan_history)
    time_days = sample_indices * dt / 86400

    # Simulated drift rate: linear fit (slope) of RAAN vs time
    simulated_raan_dot = np.polyfit(sample_indices * dt, raan_history_unwrapped, 1)[0]

    #  Analytical comparison 
    analytical_raan_dot = analytical_raan_drift_rate(r0, 0, inclination)

    error_pct = abs(simulated_raan_dot - analytical_raan_dot) / abs(analytical_raan_dot) * 100

    print(f"Simulated RAAN drift rate:  {np.degrees(simulated_raan_dot) * 86400:.5f} deg/day")
    print(f"Analytical RAAN drift rate: {np.degrees(analytical_raan_dot) * 86400:.5f} deg/day")
    print(f"Error: {error_pct:.3f}%")

    # Plot RAAN drift over time 
    plt.figure(figsize=(8, 5))
    plt.plot(time_days, np.degrees(raan_history_unwrapped), label='Simulated RAAN')
    plt.plot(
        time_days,
        np.degrees(raan_history_unwrapped[0] + analytical_raan_dot * sample_indices * dt),
        '--', label='Analytical prediction', color='red'
    )
    plt.xlabel('Time (days)')
    plt.ylabel('RAAN (degrees)')
    plt.title('Stage 3: J2-Induced Nodal Regression')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.show()

    # 3D plot of the orbit, showing the inclined plane
    fig = plt.figure(figsize=(7, 7))
    ax = fig.add_subplot(111, projection='3d')
    ax.plot(positions[:steps_per_orbit, 0], positions[:steps_per_orbit, 1], positions[:steps_per_orbit, 2])
    ax.scatter([0], [0], [0], color='blue', s=100, label='Earth')
    ax.set_xlabel('x (m)')
    ax.set_ylabel('y (m)')
    ax.set_zlabel('z (m)')
    ax.set_title('Stage 3: Inclined Orbit (One Revolution)')
    ax.legend()
    plt.show()