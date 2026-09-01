"""
stage6_montecarlo.py

Stage 6 (capstone): Monte Carlo uncertainty analysis. Rather than
propagating a single "true" trajectory, this stage propagates hundreds
of slightly perturbed initial states in parallel, to show how small
uncertainty in a satellite's starting position/velocity compounds into
much larger position uncertainty over time -- the same fundamental
question real flight dynamics teams answer for orbit determination
confidence and conjunction assessment.
"""

import numpy as np
import matplotlib.pyplot as plt
from physics import MU_EARTH, EARTH_RADIUS
from stage5_consolidation import propagate


def run_monte_carlo(
    nominal_position,
    nominal_velocity,
    position_std,
    velocity_std,
    dt,
    t_final,
    n_samples,
    snapshot_times,
    include_j2=False,
    random_seed=42,
):
    """
    Run a Monte Carlo ensemble of orbit propagations from perturbed
    initial conditions, recording each sample's position at a set of
    snapshot times.

    Parameters
    ----------
    nominal_position : array-like, shape (3,)
        The "true"/reference starting position, meters.
    nominal_velocity : array-like, shape (3,)
        The "true"/reference starting velocity, m/s.
    position_std : float
        Standard deviation of the injected position uncertainty,
        applied independently to each axis, meters. Represents
        realistic orbit determination position uncertainty.
    velocity_std : float
        Standard deviation of the injected velocity uncertainty,
        applied independently to each axis, m/s.
    dt : float
        Integration time step, seconds.
    t_final : float
        Total propagation duration, seconds.
    n_samples : int
        Number of Monte Carlo samples (perturbed trajectories) to run.
    snapshot_times : array-like
        Times (seconds) at which to record each sample's position.
    include_j2 : bool, optional
        Whether to include J2 perturbation in the propagation.
    random_seed : int, optional
        Seed for reproducibility -- important so results (and any plot
        exported for the README) don't change on every rerun.

    Returns
    -------
    nominal_positions_at_snapshots : np.ndarray, shape (n_snapshots, 3)
        The unperturbed reference trajectory's position at each
        snapshot time, for comparison.
    sample_positions : np.ndarray, shape (n_samples, n_snapshots, 3)
        Every sample's position at each snapshot time.
    """
    rng = np.random.default_rng(random_seed)

    # Reference (nominal) trajectory, no perturbation -- used as the
    # center point for measuring how far the cloud has spread.
    times, nominal_traj, _ = propagate(
        nominal_position, nominal_velocity, dt, t_final, include_j2=include_j2
    )
    snapshot_indices = [np.argmin(np.abs(times - t)) for t in snapshot_times]
    nominal_positions_at_snapshots = nominal_traj[snapshot_indices]

    n_snapshots = len(snapshot_times)
    sample_positions = np.zeros((n_samples, n_snapshots, 3))

    for sample_idx in range(n_samples):
        perturbed_position = np.array(nominal_position) + rng.normal(0, position_std, size=3)
        perturbed_velocity = np.array(nominal_velocity) + rng.normal(0, velocity_std, size=3)

        _, sample_traj, _ = propagate(
            perturbed_position, perturbed_velocity, dt, t_final, include_j2=include_j2
        )
        sample_positions[sample_idx] = sample_traj[snapshot_indices]

    return nominal_positions_at_snapshots, sample_positions


def uncertainty_radius(sample_positions, nominal_position):
    """
    Compute a single scalar "uncertainty radius" at each snapshot: the
    RMS distance of the sample cloud from the nominal trajectory,
    combining spread in all three axes.

    Parameters
    ----------
    sample_positions : np.ndarray, shape (n_samples, 3)
        All samples' positions at one snapshot time.
    nominal_position : np.ndarray, shape (3,)
        The nominal (unperturbed) position at that same snapshot time.

    Returns
    -------
    float
        RMS spread, meters.
    """
    deviations = sample_positions - nominal_position
    distances = np.linalg.norm(deviations, axis=1)
    return np.sqrt(np.mean(distances**2))


if __name__ == "__main__":

    # ---- Nominal orbit: same 500 km circular reference used throughout ----
    r0 = EARTH_RADIUS + 500e3
    v_circular = np.sqrt(MU_EARTH / r0)
    nominal_position = [r0, 0, 0]
    nominal_velocity = [0, v_circular, 0]

    T_orbit = 2 * np.pi * np.sqrt(r0**3 / MU_EARTH)
    dt = 5  # slightly coarser than earlier stages, needed to keep the many-sample run practical

    num_orbits_total = 10
    t_final = T_orbit * num_orbits_total
    snapshot_times = np.linspace(0, t_final, 6)  # 6 evenly spaced snapshots

    # Realistic-ish injected uncertainty: a few hundred meters of
    # position uncertainty, a few cm/s of velocity uncertainty --
    # representative of the kind of precision a tracking system might
    # realistically have.
    position_std = 100  # meters
    velocity_std = 0.05  # m/s

    n_samples = 200

    print(f"Running {n_samples} Monte Carlo samples over {num_orbits_total} orbits...")

    # ---- Sanity check: zero injected noise should give zero spread ----
    nominal_check, samples_zero_noise = run_monte_carlo(
        nominal_position, nominal_velocity, 0, 0, dt, t_final, 5, snapshot_times
    )
    zero_noise_spread = uncertainty_radius(samples_zero_noise[:, -1, :], nominal_check[-1])
    print(f"\nSanity check (zero injected noise): spread = {zero_noise_spread:.6f} m "
          f"(should be ~0)\n")

    # ---- Real run ----
    nominal_positions, sample_positions = run_monte_carlo(
        nominal_position, nominal_velocity, position_std, velocity_std,
        dt, t_final, n_samples, snapshot_times
    )

    spreads = np.array([
        uncertainty_radius(sample_positions[:, i, :], nominal_positions[i])
        for i in range(len(snapshot_times))
    ])

    print("Position uncertainty growth:")
    for t, spread in zip(snapshot_times, spreads):
        print(f"  t = {t / 3600:7.2f} hours ({t / T_orbit:5.1f} orbits): spread = {spread:8.1f} m")

    is_monotonic = np.all(np.diff(spreads) >= 0)
    print(f"\nMonotonically increasing: {is_monotonic}")

    # ---- Plot 1: uncertainty growth curve (the key result) ----
    plt.figure(figsize=(8, 5))
    plt.plot(snapshot_times / 3600, spreads / 1000, marker='o')
    plt.xlabel('Time (hours)')
    plt.ylabel('Position uncertainty, RMS (km)')
    plt.title('Stage 6: Growth of Position Uncertainty Over Time')
    plt.grid(alpha=0.3)
    plt.show()

    # ---- Plot 2: the actual position clouds at a few snapshots, projected onto x-y ----
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    snapshot_plot_indices = [0, len(snapshot_times) // 2, len(snapshot_times) - 1]

    for ax, idx in zip(axes, snapshot_plot_indices):
        deviations = (sample_positions[:, idx, :] - nominal_positions[idx]) / 1000  # km
        ax.scatter(deviations[:, 0], deviations[:, 1], s=10, alpha=0.5)
        ax.scatter([0], [0], color='red', marker='x', s=100, label='Nominal')
        ax.set_aspect('equal')
        ax.set_title(f't = {snapshot_times[idx] / 3600:.1f} hours')
        ax.set_xlabel('Along x (km, relative to nominal)')
        ax.set_ylabel('Along y (km, relative to nominal)')
        ax.legend()

    plt.suptitle('Stage 6: Position Uncertainty Cloud Growth')
    plt.tight_layout()
    plt.show()
