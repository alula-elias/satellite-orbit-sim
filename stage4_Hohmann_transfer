"""
stage4_hohmann.py

Stage 4: simulate a Hohmann transfer -- the minimum-fuel manoeuvre for
moving a satellite between two circular orbits using two burns and a
coasting ellipse in between. Validates the simulated delta-v and
transfer time against the closed-form analytical formulas.
"""

import numpy as np
import matplotlib.pyplot as plt
from physics import gravitational_acceleration, MU_EARTH
from stage2_rk4 import simulate_orbit_rk4


def hohmann_transfer_parameters(r1, r2, mu=MU_EARTH):
    """
    Compute the analytical delta-v and transfer time for a Hohmann
    transfer between two circular orbits.

    Parameters
    ----------
    r1 : float
        Initial circular orbit radius, meters.
    r2 : float
        Target circular orbit radius, meters.
    mu : float, optional
        Gravitational parameter, defaults to Earth's.

    Returns
    -------
    dict with keys:
        dv1 : float
            Speed change required at the first burn (departure), m/s.
        dv2 : float
            Speed change required at the second burn (arrival), m/s.
        dv_total : float
            Total delta-v (fuel cost), m/s.
        transfer_time : float
            Time to coast along the transfer ellipse, seconds
            (half the ellipse's orbital period).
        a_transfer : float
            Semi-major axis of the transfer ellipse, meters.
    """
    v1_circular = np.sqrt(mu / r1)
    v2_circular = np.sqrt(mu / r2)

    a_transfer = (r1 + r2) / 2

    # Vis-viva equation: speed on the transfer ellipse at radius r1
    # (periapsis, where the first burn happens) and at r2 (apoapsis,
    # where the second burn happens).
    v_transfer_at_r1 = np.sqrt(mu * (2 / r1 - 1 / a_transfer))
    v_transfer_at_r2 = np.sqrt(mu * (2 / r2 - 1 / a_transfer))

    dv1 = v_transfer_at_r1 - v1_circular
    dv2 = v2_circular - v_transfer_at_r2
    dv_total = abs(dv1) + abs(dv2)

    transfer_time = np.pi * np.sqrt(a_transfer**3 / mu)  # half the ellipse's period

    return {
        "dv1": dv1,
        "dv2": dv2,
        "dv_total": dv_total,
        "transfer_time": transfer_time,
        "a_transfer": a_transfer,
    }


if __name__ == "__main__":

    earth_radius = 6.371e6

    # Example: LEO (500 km altitude) to a higher orbit (e.g. 20,000 km
    # altitude) -- a large, clearly visible transfer for plotting.
    r1 = earth_radius + 500e3
    r2 = earth_radius + 20000e3

    params = hohmann_transfer_parameters(r1, r2)

    print(f"Burn 1 (departure):  {params['dv1']:.2f} m/s")
    print(f"Burn 2 (arrival):    {params['dv2']:.2f} m/s")
    print(f"Total delta-v:       {params['dv_total']:.2f} m/s")
    print(f"Transfer time:       {params['transfer_time']:.1f} s "
          f"({params['transfer_time'] / 3600:.2f} hours)")

    # ==========================================================
    # Simulate the full manoeuvre: circular orbit at r1, burn,
    # coast along the transfer ellipse, burn again, circular at r2.
    # ==========================================================
    dt = 1

    v1_circular = np.sqrt(MU_EARTH / r1)
    initial_position = [r1, 0]
    initial_velocity = [0, v1_circular]

    # ---- Phase 1: circular orbit at r1, for context in the plot ----
    T1 = 2 * np.pi * np.sqrt(r1**3 / MU_EARTH)
    num_steps_phase1 = int(T1 / dt)
    positions_phase1 = simulate_orbit_rk4(initial_position, initial_velocity, dt, num_steps_phase1)

    # ---- Burn 1: apply dv1 in the direction of current motion ----
    velocity_after_burn1 = [0, v1_circular + params["dv1"]]

    # ---- Phase 2: coast along the transfer ellipse for half its period ----
    num_steps_transfer = int(params["transfer_time"] / dt)
    positions_transfer = simulate_orbit_rk4(
        initial_position, velocity_after_burn1, dt, num_steps_transfer
    )

    # State at end of transfer (should be at apoapsis, radius ~ r2)
    final_position = positions_transfer[-1]
    r_reached = np.linalg.norm(final_position)

    # Velocity at end of transfer, estimated via finite difference of
    # the last two simulated points (direction and magnitude needed
    # to figure out how to apply the second burn correctly).
    velocity_before_burn2 = (positions_transfer[-1] - positions_transfer[-2]) / dt
    speed_before_burn2 = np.linalg.norm(velocity_before_burn2)

    error_radius_pct = abs(r_reached - r2) / r2 * 100
    error_speed_pct = abs(speed_before_burn2 - np.sqrt(MU_EARTH * (2 / r2 - 1 / params["a_transfer"]))) \
        / np.sqrt(MU_EARTH * (2 / r2 - 1 / params["a_transfer"])) * 100

    print(f"\nRadius reached at end of transfer: {r_reached:.1f} m "
          f"(target {r2:.1f} m, error {error_radius_pct:.4f}%)")
    print(f"Speed reached at end of transfer:  {speed_before_burn2:.2f} m/s "
          f"(error {error_speed_pct:.4f}%)")

    # ---- Burn 2: circularize -- boost speed in the current direction ----
    direction_unit = velocity_before_burn2 / speed_before_burn2
    v2_circular = np.sqrt(MU_EARTH / r2)
    velocity_after_burn2 = direction_unit * v2_circular

    # ---- Phase 3: new circular orbit at r2, for context in the plot ----
    T2 = 2 * np.pi * np.sqrt(r2**3 / MU_EARTH)
    num_steps_phase3 = int(T2 / dt)
    positions_phase3 = simulate_orbit_rk4(
        final_position, velocity_after_burn2, dt, num_steps_phase3
    )

    # ---- Plot the full manoeuvre ----
    plt.figure(figsize=(8, 8))
    plt.plot(positions_phase1[:, 0], positions_phase1[:, 1], color='blue', label='Initial circular orbit')
    plt.plot(positions_transfer[:, 0], positions_transfer[:, 1], color='orange', label='Transfer ellipse')
    plt.plot(positions_phase3[:, 0], positions_phase3[:, 1], color='green', label='Final circular orbit')
    plt.scatter([0], [0], color='black', s=100, label='Earth')
    plt.scatter(*initial_position, color='blue', marker='^', s=80, zorder=5, label='Burn 1')
    plt.scatter(*final_position, color='red', marker='^', s=80, zorder=5, label='Burn 2')
    plt.gca().set_aspect('equal')
    plt.xlabel('x (m)')
    plt.ylabel('y (m)')
    plt.title('Stage 4: Hohmann Transfer')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.show()