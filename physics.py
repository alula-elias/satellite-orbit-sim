"""
Reusable physics functions for orbital simulations.
Currently implements two-body Newtonian gravity. Will be extended
in later stages (e.g. J2 perturbation) without changing this
function's interface, so other stages can keep using it unchanged.
"""

import numpy as np

# Earth's standard gravitational parameter (mu = G * M_earth), in m^3/s^2.
# Using this single combined constant as it's known to much higher precision than G and M separately.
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

EARTH_RADIUS = 6.371e6



# Earth's J2 coefficient: the dominant term describing Earth's
# oblateness (equatorial bulge / polar flattening). Dimensionless.
J2_EARTH = 1.08263e-3


def gravitational_acceleration_3d(position, mu=MU_EARTH):
    """
    Two-body Newtonian gravitational acceleration, generalized to 3D.

    Identical physics to gravitational_acceleration, just written to
    accept a 3-element [x, y, z] vector instead of 2-element [x, y].
    Needed because J2's effect depends on z (distance from the
    equatorial plane), which doesn't exist in a purely 2D model.

    Parameters
    ----------
    position : np.ndarray, shape (3,)
        [x, y, z] position relative to Earth's center, meters.
    mu : float, optional
        Gravitational parameter, defaults to Earth's.

    Returns
    -------
    np.ndarray, shape (3,)
        [ax, ay, az] two-body acceleration, m/s^2.
    """
    r = np.linalg.norm(position)
    return -mu * position / r**3


def j2_acceleration(position, mu=MU_EARTH, j2=J2_EARTH, r_earth=EARTH_RADIUS):
    """
    Additional acceleration due to Earth's J2 oblateness perturbation.

    This is added on top of the two-body acceleration, not used alone.
    It captures how Earth's equatorial bulge distorts gravity away from
    a perfect inverse-square, radial force — the distortion depends on
    how close the satellite is to the equatorial plane (via z) as well
    as its distance from Earth's center.

    Parameters
    ----------
    position : np.ndarray, shape (3,)
        [x, y, z] position relative to Earth's center, meters.
    mu : float, optional
        Gravitational parameter, defaults to Earth's.
    j2 : float, optional
        Earth's J2 coefficient, defaults to J2_EARTH.
    r_earth : float, optional
        Earth's equatorial radius, defaults to EARTH_RADIUS.

    Returns
    -------
    np.ndarray, shape (3,)
        [ax, ay, az] J2 perturbation acceleration, m/s^2.
    """
    x, y, z = position
    r = np.linalg.norm(position)

    # Common scaling factor: shrinks rapidly with distance (1/r^4),
    # which is why J2 matters far more for low orbits than high ones.
    factor = 1.5 * j2 * mu * r_earth**2 / r**4

    z2_r2 = (z / r) ** 2

    ax = factor * (x / r) * (5 * z2_r2 - 1)
    ay = factor * (y / r) * (5 * z2_r2 - 1)
    az = factor * (z / r) * (5 * z2_r2 - 3)

    return np.array([ax, ay, az])


def total_acceleration(position, mu=MU_EARTH, include_j2=True):
    """
    Combined two-body + J2 acceleration (3D).

    This is the function Stage 3's integrator should call — it bundles
    both effects together so the RK4 loop doesn't need to know about
    J2 specifically, just "the current total acceleration."

    Parameters
    ----------
    position : np.ndarray, shape (3,)
        [x, y, z] position relative to Earth's center, meters.
    mu : float, optional
        Gravitational parameter, defaults to Earth's.
    include_j2 : bool, optional
        If False, returns pure two-body acceleration only — useful for
        generating an unperturbed baseline to compare against.

    Returns
    -------
    np.ndarray, shape (3,)
        Total acceleration vector, m/s^2.
    """
    accel = gravitational_acceleration_3d(position, mu)
    if include_j2:
        accel = accel + j2_acceleration(position, mu)
    return accel