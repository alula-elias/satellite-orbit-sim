"""
Reusable physics functions for orbital simulations.
Currently implements two-body Newtonian gravity. Will be extended
in later stages (e.g. J2 perturbation) without changing this
function's interface, so other stages can keep using it unchanged.
"""

import numpy as np

# Earth's standard gravitational parameter (mu = G * M_earth), in m^3/s^2.
# Using this single combined constant is standard practice in orbital
# mechanics — it's known to much higher precision than G and M separately.
MU_EARTH = 3.986004418e14


def gravitational_acceleration(position, mu=MU_EARTH):
    """
    Compute gravitational acceleration on a satellite due to a central body.

    Parameters
    ----------
    position : np.ndarray, shape (2,)
        [x, y] position of the satellite relative to the central body's
        center, in meters.
    mu : float, optional
        Standard gravitational parameter of the central body (m^3/s^2).
        Defaults to Earth's value.

    Returns
    -------
    np.ndarray, shape (2,)
        [ax, ay] acceleration vector, in m/s^2.
    """
    r = np.linalg.norm(position)

    # Inverse-square law: acceleration points toward the central body,
    # magnitude falls off with 1/r^2. The negative sign and dividing
    # by r once more (giving r^3 total) turns 'position' into a unit
    # vector pointing inward, scaled by the 1/r^2 magnitude.
    acceleration = -mu * position / r**3

    return acceleration