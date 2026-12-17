import numpy as np


def sample_line(n_points, shape_params, rng):
    """Sample uniformly along a centered line segment on the x-axis.

    Shape parameters:
        length (float): Length of the segment.
    """
    length = shape_params["length"]

    points = np.zeros((n_points, 3))
    points[:, 0] = rng.uniform(-length / 2, length / 2, n_points)

    return points


def sample_circle(n_points, shape_params, rng):
    """Sample uniformly along a centered circle in the xy-plane.

    Shape parameters:
        radius (float): Radius of the circle.
    """
    radius = shape_params["radius"]
    phi = rng.uniform(0, 2 * np.pi, n_points)

    return radius * np.column_stack((np.cos(phi), np.sin(phi), np.zeros(n_points)))


def sample_disk(n_points, shape_params, rng):
    """Sample uniformly over a solid disk in the xy-plane.

    Shape parameters:
        radius (float): Radius of the disk.
    """
    radius = shape_params["radius"]

    phi = rng.uniform(0, 2 * np.pi, n_points)

    # Square root correction to ensure uniform area sampling.
    rho = radius * np.sqrt(rng.uniform(0, 1, n_points))

    return np.column_stack((rho * np.cos(phi), rho * np.sin(phi), np.zeros(n_points)))


def sample_ball(n_points, shape_params, rng):
    """Sample uniformly over a ball in R^3.

    Shape parameters:
        radius (float): Radius of the ball.
    """
    radius = shape_params["radius"]

    azimuthal = rng.uniform(0, 2 * np.pi, n_points)

    # Corrections to ensure uniform area sampling.
    polar = np.arccos(1 - 2 * rng.uniform(0, 1, n_points))
    r = radius * (rng.uniform(0, 1, n_points)) ** (1 / 3)

    return np.column_stack((r * np.cos(azimuthal) * np.sin(polar), r * np.sin(azimuthal) * np.sin(polar), r * np.cos(polar)))


def sample_sphere(n_points, shape_params, rng):
    """Sample uniformly over the surface of a sphere in R^3.

    Shape parameters:
        radius (float): Radius of the sphere.
    """
    radius = shape_params["radius"]

    azimuthal = rng.uniform(0, 2 * np.pi, n_points)
    polar = np.arccos(1 - 2 * rng.random(n_points))

    x = radius * np.cos(azimuthal) * np.sin(polar)
    y = radius * np.sin(azimuthal) * np.sin(polar)
    z = radius * np.cos(polar)

    return np.column_stack((x, y, z))


def sample_cube(n_points, shape_params, rng):
    """Sample uniformly inside a cube in R^3.

    Shape parameters:
        side_length (float): Side length of the cube.
    """
    side_length = shape_params["side_length"]

    return rng.uniform(-side_length / 2, side_length / 2, (n_points, 3))


def sample_potato(n_points, shape_params, rng):
    """Sample uniformly inside a perturbed ball (ball elongated along z).

    Shape parameters:
        radius (float): Radius of the original ball.
        elongation (float): Stretching factor along z.
    """
    radius = shape_params["radius"]
    elongation = shape_params["elongation"]

    # Sample uniformly inside a ball
    points = sample_ball(n_points, {"radius": radius}, rng)

    # Stretch along z
    points[:, 2] *= elongation

    return points


def sample_torus(n_points, shape_params, rng):
    """Sample uniformly from the surface of a torus.

    Shape parameters:
        R (float): Distance from the center.
        r (float): Radius of the tube (r < R).
    """
    R = shape_params["R"]
    r = shape_params["r"]

    # Rejection sampling.
    phi_accepted = np.array([])
    while phi_accepted.size < n_points:
        # Oversample by the inverse acceptance rate (R + r) / R.
        m = int(np.ceil((n_points - phi_accepted.size) * (R + r) / R * 1.2)) + 5
        phi = rng.uniform(0, 2 * np.pi, m)
        u = rng.uniform(0, R + r, m)
        phi_accepted = np.concatenate((phi_accepted, phi[u <= R + r * np.cos(phi)]))

    phi = phi_accepted[:n_points]
    theta = rng.uniform(0, 2 * np.pi, n_points)
    rho = R + r * np.cos(phi)

    return np.column_stack((rho * np.cos(theta), rho * np.sin(theta), r * np.sin(phi)))


def sample_annulus(n_points, shape_params, rng):
    """Sample uniformly from an annulus.

    Shape parameters:
        R (float): Maximum distance from the center.
        r (float): Minimum distance from the center.
    """
    R = shape_params["R"]
    r = shape_params["r"]

    phi = rng.uniform(0, 2 * np.pi, n_points)

    # Correction to ensure uniform area sampling.
    u = rng.uniform(0, 1, n_points)
    rho = np.sqrt(u * R**2 + (1 - u) * r**2)

    return np.column_stack((rho * np.cos(phi), rho * np.sin(phi), np.zeros(n_points)))


def sample_pyramid(n_points, shape_params, rng):
    """Sample uniformly inside a pyramid with a triangular base.

    A point on the pyramid can be written as: x = p + t(q - p),
    where p is the apex, t ∈ [0,1], and q is a point on the base with vertices a,b,c.

    Shape parameters:
        apex (array-like, shape (3,)): Apex coordinates.
        base (array-like, shape (3, 3)): Base triangle vertices.
    """
    p = np.asarray(shape_params["apex"], dtype=float)
    a, b, c = np.asarray(shape_params["base"], dtype=float)

    # Uniform point in the base triangle.
    u1 = rng.uniform(0, 1, n_points)
    u2 = rng.uniform(0, 1, n_points)
    # If (u1+u2) > 1, q is outside of the base, reflect.
    flip = u1 + u2 > 1
    u1[flip], u2[flip] = 1 - u1[flip], 1 - u2[flip]
    q = a + u1[:, None] * (b - a) + u2[:, None] * (c - a)

    # Scale toward the apex (correction to ensure uniform sampling).
    t = rng.uniform(0, 1, n_points) ** (1 / 3)

    return p + t[:, None] * (q - p)


def sample_ellipsoid(n_points, shape_params, rng):
    """Sample uniformly from the surface of an ellipsoid (elongated along z).

    The surface is x = a sinθ cosφ, y = a sinθ sinφ, z = c cosθ, with c > a.

    Method: with u = cosθ, the area density is proportional to f(u) = sqrt(c² - b²u²) on [-1, 1], where b² = c² - a².
    u is drawn by rejection sampling from a uniform proposal (envelope height c, since f(0) = c is the maximum). φ is uniform on [0, 2π).

    Shape parameters:
        equatorial_radius (float): Equatorial semi-axis a (the original sphere's radius).
        polar_radius (float): Polar semi-axis c along z (must be > equatorial_radius).
    """
    a = shape_params["equatorial_radius"]
    c = shape_params["polar_radius"]
    b = np.sqrt(c**2 - a**2)

    # Acceptance rate = area under f / rectangle area = (a + (c²/b)·arcsin(b/c)) / (2c).
    acc_rate = (a + (c**2 / b) * np.arcsin(b / c)) / (2 * c)

    # Rejection sampling for u = cosθ.
    accepted = np.empty(0)
    while accepted.size < n_points:
        m = int(np.ceil((n_points - accepted.size) / acc_rate * 1.2)) + 5
        u = rng.uniform(-1, 1, m)
        v = rng.uniform(0, c, m)
        accepted = np.concatenate((accepted, u[v <= np.sqrt(c**2 - b**2 * u**2)]))

    u = accepted[:n_points]
    phi = rng.uniform(0, 2 * np.pi, n_points)

    r = a * np.sqrt(1 - u**2)
    return np.column_stack((r * np.cos(phi), r * np.sin(phi), c * u))


def sample_mobius_strip(n_points, shape_params, rng):
    """Sample uniformly from the surface of a Mobius strip.

    Shape parameters:
        radius (float): The radius of the Mobius strip.
        half_width (float): Half-width of the strip (should be half_width < radius).
    """
    R = shape_params["radius"]
    r = shape_params["half_width"]

    # Envelope constant (maximum value of the density).
    C = r * np.sqrt((R + r) ** 2 + r**2 / 4)

    # Rejection sampling.
    accepted = []
    while len(accepted) < n_points:
        u = rng.uniform(-1, 1)
        t = rng.uniform(0, 2 * np.pi)
        v = rng.uniform(0, C)

        rho = R + u * r * np.cos(t / 2)
        if v <= r * np.sqrt(rho**2 + (u * r / 2) ** 2):
            accepted.append((rho * np.cos(t), rho * np.sin(t), u * r * np.sin(t / 2)))

    return np.array(accepted)


def sample_cylinder(n_points, shape_params, rng):
    """Sample uniformly from a solid cylinder, axis along z.

    Shape parameters:
        radius (float): Radius of the cylinder.
        height (float): Height of the cylinder (z in [-height/2, height/2]).
    """
    height = shape_params["height"]

    points = sample_disk(n_points, shape_params, rng)
    points[:, 2] = rng.uniform(-height / 2, height / 2, n_points)

    return points


def sample_figure_eight(n_points, shape_params, rng):
    """Sample uniformly from a figure-eight curve in R^3.

    Curve: gamma(t) = (s * sin t, s * sin t cos t, 0), where s is the scale.

    Shape parameters:
        scale (float): Scale of the curve.
    """
    a = shape_params["scale"]

    # Envelope: max speed of gamma is a * sqrt(2), at t = 0.
    C = a * np.sqrt(2)

    accepted = []
    while len(accepted) < n_points:
        t = rng.uniform(0, 2 * np.pi)
        v = rng.uniform(0, C)

        speed = a * np.sqrt(np.cos(t) ** 2 + np.cos(2 * t) ** 2)
        if v <= speed:
            accepted.append((a * np.sin(t), a * np.sin(t) * np.cos(t), 0.0))

    return np.array(accepted)


def sample_hollow_sphere(n_points, shape_params, rng):
    """Sample uniformly over a sphere that has a hole at the north pole.

    Shape parameters:
        radius (float): Radius of the sphere.
        alpha (float): Angular radius of the hole in radians, measured from the +z axis.
            Must be in [0, pi). alpha = 0 gives the full sphere.
    """
    radius = shape_params["radius"]
    alpha = shape_params["alpha"]

    azimuthal = rng.uniform(0, 2 * np.pi, n_points)
    u = rng.uniform(0, 1, n_points)
    polar = np.arccos(np.cos(alpha) - u * (1 + np.cos(alpha)))

    x = radius * np.cos(azimuthal) * np.sin(polar)
    y = radius * np.sin(azimuthal) * np.sin(polar)
    z = radius * np.cos(polar)

    return np.column_stack((x, y, z))


SAMPLERS = {
    "line": sample_line,
    "circle": sample_circle,
    "disk": sample_disk,
    "ball": sample_ball,
    "sphere": sample_sphere,
    "cube": sample_cube,
    "potato": sample_potato,
    "torus": sample_torus,
    "annulus": sample_annulus,
    "pyramid": sample_pyramid,
    "ellipsoid": sample_ellipsoid,
    "mobius_strip": sample_mobius_strip,
    "cylinder": sample_cylinder,
    "figure_eight": sample_figure_eight,
    "hollow_sphere": sample_hollow_sphere,
}


def sample_shape(shape, n_points, shape_params, rng, noise_std=0.0):
    """Generate a uniformly sampled point cloud in R^3, optionally with Gaussian noise.

    Parameters
    ----------
    shape : str
        Shape identifier registered in SAMPLERS.
    n_points : int
        Number of points to generate.
    shape_params : dict
        Geometric parameters defining the shape.
    rng : np.random.Generator
        Random number generator used for sampling.
    noise_std: float
        Noise relative to the RMS distance of the points from their centroid.

    Returns
    -------
    np.ndarray
        Point cloud of shape (n_points, 3).

    Notes
    -----
    Sampling is uniform with respect to the intrinsic geometric measure (length, area or volume).

    No rotation or translation (for now).
    """
    points = SAMPLERS[shape](n_points, shape_params, rng)

    if noise_std > 0:
        rms = np.sqrt(np.mean(np.sum((points - points.mean(axis=0)) ** 2, axis=1)))
        points = points + rng.normal(0, noise_std * rms, points.shape)

    return points
