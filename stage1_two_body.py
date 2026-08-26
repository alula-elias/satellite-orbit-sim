"""
stage1_two_body.py

Stage 1: simulate a satellite orbiting Earth using two-body Newtonian
gravity and a basic Euler integrator. Validates the result against
Kepler's third law to confirm the physics is implemented correctly,
for both a circular and an elliptical orbit.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from physics import gravitational_acceleration, MU_EARTH


def simulate_orbit(initial_position, initial_velocity, dt, num_steps):
    """
    Simulate an orbit using semi-implicit Euler integration.

    Parameters
    ----------
    initial_position : array-like, shape (2,)
        Starting [x, y] position, meters.
    initial_velocity : array-like, shape (2,)
        Starting [vx, vy] velocity, m/s.
    dt : float
        Time step size, seconds.
    num_steps : int
        Number of steps to simulate.

    Returns
    -------
    positions : np.ndarray, shape (num_steps, 2)
        Position history over the simulation.
    """
    position = np.array(initial_position, dtype=float)
    velocity = np.array(initial_velocity, dtype=float)

    positions = np.zeros((num_steps, 2))

    for i in range(num_steps):
        positions[i] = position

        acceleration = gravitational_acceleration(position)

        # Semi-implicit Euler: update velocity first, then use the
        # *new* velocity to update position. More stable for orbital
        # motion than plain (explicit) Euler, which tends to gain
        # energy and spiral outward over time.
        velocity = velocity + acceleration * dt
        position = position + velocity * dt

    return positions


def measure_period(positions, dt):
    """
    Measure the orbital period from simulated position data by finding
    the first time the satellite crosses y=0 travelling upward again
    (i.e. completes one full revolution).

    Parameters
    ----------
    positions : np.ndarray, shape (num_steps, 2)
        Position history from simulate_orbit.
    dt : float
        Time step size used in the simulation, seconds.

    Returns
    -------
    float or None
        Simulated period in seconds, or None if a full orbit wasn't
        completed within the simulated time.
    """
    y_values = positions[:, 1]

    # Skip the first few steps (near y=0 at start) to avoid a false trigger
    for i in range(10, len(y_values) - 1):
        if y_values[i] < 0 and y_values[i + 1] >= 0:
            return i * dt

    return None


def animate_orbit(positions, title, frame_skip=20):
    """
    Animate a satellite's orbit path around Earth.

    Parameters
    ----------
    positions : np.ndarray, shape (num_steps, 2)
        Position history from simulate_orbit.
    title : str
        Plot title, used to distinguish circular vs elliptical runs.
    frame_skip : int, optional
        Only render every Nth simulated step, to keep the animation
        smooth and fast rather than stepping through every second.
    """
    max_extent = np.max(np.abs(positions)) * 1.2

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.set_xlim(-max_extent, max_extent)
    ax.set_ylim(-max_extent, max_extent)
    ax.set_aspect('equal')
    ax.scatter([0], [0], color='blue', s=100, label='Earth')
    ax.set_xlabel('x (m)')
    ax.set_ylabel('y (m)')
    ax.set_title(title)

    trail_line, = ax.plot([], [], color='gray', alpha=0.5)  # faded trail
    satellite_dot, = ax.plot([], [], 'o', color='red', label='Satellite')
    ax.legend()

    frame_indices = list(range(0, len(positions), frame_skip))

    def update(frame_num):
        i = frame_indices[frame_num]
        trail_line.set_data(positions[:i, 0], positions[:i, 1])
        satellite_dot.set_data([positions[i, 0]], [positions[i, 1]])
        return trail_line, satellite_dot

    ani = animation.FuncAnimation(
        fig, update, frames=len(frame_indices), interval=20, blit=True
    )
    plt.show()

    # Keep a reference alive so the animation isn't garbage collected
    # before it finishes displaying (a common matplotlib gotcha).
    return ani


# ----------------------------------------------------------------
# The code below only runs when this file is executed directly
# (e.g. `python stage1_two_body.py`), NOT when another file does
# `from stage1_two_body import simulate_orbit`. Without this guard,
# importing this file would re-trigger all of Stage 1's animations
# and print statements as an unwanted side effect.
# ----------------------------------------------------------------
if __name__ == "__main__":

    # ---- Shared setup ----
    altitude = 500e3  # 500 km above Earth's surface
    earth_radius = 6.371e6  # meters
    r0 = earth_radius + altitude
    initial_position = [r0, 0]
    dt = 1  # seconds

    v_circular = np.sqrt(MU_EARTH / r0)

    # ==========================================================
    # Circular orbit
    # ==========================================================
    T_analytical_circular = 2 * np.pi * np.sqrt(r0**3 / MU_EARTH)
    num_steps_circular = int(T_analytical_circular * 1.05 / dt)

    positions_circular = simulate_orbit(
        initial_position, [0, v_circular], dt, num_steps_circular
    )

    anim_circular = animate_orbit(positions_circular, "Stage 1: Circular Orbit")

    T_sim_circular = measure_period(positions_circular, dt)
    if T_sim_circular is not None:
        error_circular = abs(T_sim_circular - T_analytical_circular) / T_analytical_circular * 100
        print("Circular orbit:")
        print(f"  Simulated period:   {T_sim_circular:.2f} s")
        print(f"  Analytical period:  {T_analytical_circular:.2f} s")
        print(f"  Error:              {error_circular:.3f}%")
    else:
        print("Circular orbit did not complete a full revolution in the simulated time.")

    # ==========================================================
    # Elliptical orbit (20% faster than circular velocity)
    # ==========================================================
    v0_ellipse = v_circular * 1.2
    initial_velocity_ellipse = [0, v0_ellipse]

    # Vis-viva equation rearranged to find semi-major axis 'a' from
    # current speed and distance: v^2 = mu * (2/r - 1/a)
    a_ellipse = 1 / (2 / r0 - v0_ellipse**2 / MU_EARTH)

    # Kepler's third law using the ellipse's actual semi-major axis
    # (NOT r0 — an ellipse's period depends on its semi-major axis,
    # which is larger than the starting distance r0 once speed increases).
    T_analytical_ellipse = 2 * np.pi * np.sqrt(a_ellipse**3 / MU_EARTH)
    num_steps_ellipse = int(T_analytical_ellipse * 1.05 / dt)

    positions_ellipse = simulate_orbit(
        initial_position, initial_velocity_ellipse, dt, num_steps_ellipse
    )

    anim_ellipse = animate_orbit(positions_ellipse, "Stage 1: Elliptical Orbit")

    T_sim_ellipse = measure_period(positions_ellipse, dt)
    if T_sim_ellipse is not None:
        error_ellipse = abs(T_sim_ellipse - T_analytical_ellipse) / T_analytical_ellipse * 100
        print("Elliptical orbit:")
        print(f"  Simulated period:   {T_sim_ellipse:.2f} s")
        print(f"  Analytical period:  {T_analytical_ellipse:.2f} s")
        print(f"  Error:              {error_ellipse:.3f}%")
    else:
        print("Elliptical orbit did not complete a full revolution in the simulated time.")