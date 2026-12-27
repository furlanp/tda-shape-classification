from itertools import combinations

import numpy as np
from scipy.special import ellipe, j1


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


def sample_solid_ellipsoid(n_points, shape_params, rng):
    """Sample uniformly from a solid ellipsoid (elongated along z).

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

    if not (0 < a < c):
        raise ValueError("Parameters must satisfy: 0 < a < c.")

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


def sample_punctured_sphere(n_points, shape_params, rng):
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


def sample_cube_surface(n_points, shape_params, rng):
    """Sample uniformly from a cube's surface.

    Shape parameters:
        side_length (float): Side length of the cube.
    """
    l = shape_params["side_length"]

    # Sample from a full cube, then overwrite one of the coordinates.
    points = rng.uniform(-l / 2, l / 2, (n_points, 3))
    face_idx = rng.integers(0, 6, size=n_points)
    axis = face_idx // 2
    sign = 2 * (face_idx % 2) - 1
    points[np.arange(n_points), axis] = sign * l / 2
    return points


def sample_pyramid_surface(n_points, shape_params, rng):
    """Sample uniformly from a pyramid's surface.

    A point on the pyramid can be written as: x = p + t(q - p),
    where p is the apex, t ∈ [0,1], and q is a point on the base with vertices a,b,c.

    Shape parameters:
        apex (array-like, shape (3,)): Apex coordinates.
        base (array-like, shape (3, 3)): Base triangle vertices.
    """
    p = np.asarray(shape_params["apex"], dtype=float)
    a, b, c = np.asarray(shape_params["base"], dtype=float)

    faces = np.array(list(combinations((p, a, b, c), 3)))  # (4, 3 vertices, 3 coords)

    e1 = faces[:, 1] - faces[:, 0]
    e2 = faces[:, 2] - faces[:, 0]
    areas = 0.5 * np.linalg.norm(np.cross(e1, e2), axis=1)  # n_points

    idx = rng.choice(4, size=n_points, p=areas / areas.sum())  # face idx

    u = rng.uniform(0, 1, (n_points, 2))
    flip = np.sum(u, axis=1) > 1
    u[flip] = 1 - u[flip]

    return faces[idx, 0] + u[:, :1] * e1[idx] + u[:, 1:] * e2[idx]  # :1 for broadcasting


def sample_cylinder_surface(n_points, shape_params, rng):
    """Sample uniformly from the surface of a solid cylinder with axis along z.

    Shape parameters:
        radius (float): Radius of the cylinder.
        height (float): Height of the cylinder (z in [-height/2, height/2]).
    """
    radius = shape_params["radius"]
    height = shape_params["height"]

    areas = np.array([radius, radius, 2 * height])
    idx = rng.choice(3, size=n_points, p=areas / areas.sum())

    points = sample_disk(n_points, shape_params, rng)

    on_cap = idx < 2
    on_side = idx == 2

    points[on_side, :2] *= radius / np.linalg.norm(points[on_side, :2], axis=1, keepdims=True)
    points[on_side, 2] = rng.uniform(-height / 2, height / 2, on_side.sum())

    points[on_cap, 2] = height / 2 * (2 * idx[on_cap] - 1)

    return points


def sample_square_outline(n_points, shape_params, rng):
    """Sample uniformly from a square's outline.

    Shape parameters:
        side_length (float): Side length of the square.
    """
    l = shape_params["side_length"]

    points = np.zeros((n_points, 3), dtype=float)
    points[:, :2] = rng.uniform(-l / 2, l / 2, size=(n_points, 2))

    side_idx = rng.integers(0, 4, size=n_points)
    axis = side_idx // 2
    sign = 2 * (side_idx % 2) - 1
    points[np.arange(n_points), axis] = sign * l / 2
    return points


def sample_open_tube(n_points, shape_params, rng):
    """Sample uniformly from the side of a solid cylinder with axis along z.

    Shape parameters:
        radius (float): Radius of the cylinder.
        height (float): Height of the cylinder (z in [-height/2, height/2]).
    """
    height = shape_params["height"]

    points = sample_circle(n_points, shape_params, rng)
    points[:, 2] = rng.uniform(-height / 2, height / 2, size=n_points)

    return points


def sample_solid_torus(n_points, shape_params, rng):
    """Sample uniformly from a solid torus.

    Shape parameters:
        R (float): Distance from the center.
        r (float): Radius of the tube (r < R).
    """
    R = shape_params["R"]
    r = shape_params["r"]

    # Rejection sampling.
    phi_accepted = np.array([])
    rho_accepted = np.array([])
    while phi_accepted.size < n_points:
        # Oversample by the inverse acceptance rate (R + r) / R.
        m = int(np.ceil((n_points - phi_accepted.size) * (R + r) / R * 1.2)) + 5
        phi = rng.uniform(0, 2 * np.pi, m)
        rho = r * rng.uniform(0, 1, m) ** 0.5
        u = rng.uniform(0, R + r, m)

        accepted = u <= R + rho * np.cos(phi)
        phi_accepted = np.concatenate((phi_accepted, phi[accepted]))
        rho_accepted = np.concatenate((rho_accepted, rho[accepted]))

    phi = phi_accepted[:n_points]
    rho = rho_accepted[:n_points]
    theta = rng.uniform(0, 2 * np.pi, n_points)

    return np.column_stack(((R + rho * np.cos(phi)) * np.cos(theta), (R + rho * np.cos(phi)) * np.sin(theta), rho * np.sin(phi)))


def sample_disk_two_holes(n_points, shape_params, rng):
    """Sample uniformly from a disk with two holes.

    The holes are put on the x-axis in the following configuration:
    -r                                                  r
    |-- δ --|---- 2r₁ ----|-- δ --|---- 2r₂ ----|-- δ --|

    Shape parameters:
        r (float): Radius of the disk.
        r1 (float): Radius of the left hole.
        r2 (float): Radius of the right hole.
    """
    r = shape_params["r"]
    r1 = shape_params["r1"]
    r2 = shape_params["r2"]

    if not (r1 > 0 and r2 > 0 and r1 + r2 < r):
        raise ValueError("Parameters must satisfy: r1 > 0, r2 > 0, r1 + r2 < r.")

    delta = 2 * (r - r1 - r2) / 3
    c1 = -r + r1 + delta
    c2 = r - r2 - delta

    acc_rate = np.pi * (r**2 - r1**2 - r2**2) / (4 * r**2)

    points = np.zeros((n_points, 3), dtype=float)
    n_accepted = 0

    while n_accepted < n_points:
        m = int(np.ceil((n_points - n_accepted) / acc_rate * 1.2)) + 5

        x = rng.uniform(-r, r, m)
        y = rng.uniform(-r, r, m)

        d0_sq = x**2 + y**2
        d1_sq = y**2 + (x - c1) ** 2
        d2_sq = y**2 + (x - c2) ** 2

        accepted = (d0_sq <= r**2) & (d1_sq > r1**2) & (d2_sq > r2**2)

        k = min(np.count_nonzero(accepted), n_points - n_accepted)

        points[n_accepted : n_accepted + k, 0] = x[accepted][:k]
        points[n_accepted : n_accepted + k, 1] = y[accepted][:k]

        n_accepted += k

    return points


def sample_punctured_torus(n_points, shape_params, rng):
    """Sample uniformly from the surface of a punctured torus.

    Shape parameters:
        R (float): Major radius of the torus.
        r (float): Radius of the tube (r < R).
        alpha (float): Angular radius of the removed patch (0 < alpha < π).
        phi0 (float): Position of the patch around the tube.
    """
    R = shape_params["R"]
    r = shape_params["r"]
    alpha = shape_params["alpha"]
    phi0 = shape_params["phi0"]

    if not (0 < r < R):
        raise ValueError("Radii must satisfy: 0 < r < R.")

    if not (0 < alpha < np.pi):
        raise ValueError("alpha parameter must satisfy: 0 < alpha < pi.")

    if not (0 <= phi0 < 2 * np.pi):
        raise ValueError("phi0 parameter must satisfy: 0 <= phi0 < 2pi.")

    area_torus = 4 * np.pi**2 * R * r
    area_hole = np.pi * R * r * alpha**2 + 2 * np.pi * r**2 * alpha * j1(alpha) * np.cos(phi0)
    acc_rate = R / (R + r) * (1 - area_hole / area_torus)

    # Rejection sampling.
    phi_accepted = np.array([])
    theta_accepted = np.array([])

    while phi_accepted.size < n_points:
        m = int(np.ceil((n_points - phi_accepted.size) / acc_rate * 1.2)) + 5
        phi = rng.uniform(0, 2 * np.pi, m)
        theta = rng.uniform(0, 2 * np.pi, m)
        u = rng.uniform(0, R + r, m)

        dphi = (phi - phi0 + np.pi) % (2 * np.pi) - np.pi
        dtheta = (theta + np.pi) % (2 * np.pi) - np.pi

        accepted = (u <= R + r * np.cos(phi)) & (dphi**2 + dtheta**2 > alpha**2)

        phi_accepted = np.concatenate((phi_accepted, phi[accepted]))
        theta_accepted = np.concatenate((theta_accepted, theta[accepted]))

    phi = phi_accepted[:n_points]
    theta = theta_accepted[:n_points]
    rho = R + r * np.cos(phi)

    return np.column_stack((rho * np.cos(theta), rho * np.sin(theta), r * np.sin(phi)))


def sample_elliptical_torus(n_points, shape_params, rng):
    """Sample uniformly from the surface of an elliptical torus.

    Shape parameters:
        R (float): Major radius of the torus.
        r (float): Radius of the tube (r < R).
        a (float): Horizontal semi-axis of the tube.
        b (float): Vertical semi-axis of the tube.

    """
    R = shape_params["R"]
    a = shape_params["a"]
    b = shape_params["b"]

    if not (0 < a < R and b > 0):
        raise ValueError("Parameters must satisfy: 0 < a < R and b > 0.")

    s = max(a, b)
    t = min(a, b)

    M = (R + a) * s
    perimeter = 4 * s * ellipe(1 - (t / s) ** 2)

    acc_rate = R * perimeter / (2 * np.pi * M)

    phi_accepted = np.array([])
    theta_accepted = np.array([])

    while phi_accepted.size < n_points:
        m = int(np.ceil((n_points - phi_accepted.size) / acc_rate * 1.2)) + 5

        phi = rng.uniform(0, 2 * np.pi, m)
        theta = rng.uniform(0, 2 * np.pi, m)
        u = rng.uniform(0, M, m)

        accepted = u <= (R + a * np.cos(phi)) * np.sqrt(a**2 * np.sin(phi) ** 2 + b**2 * np.cos(phi) ** 2)

        phi_accepted = np.concatenate((phi_accepted, phi[accepted]))
        theta_accepted = np.concatenate((theta_accepted, theta[accepted]))

    phi = phi_accepted[:n_points]
    theta = theta_accepted[:n_points]
    rho = R + a * np.cos(phi)

    return np.column_stack((rho * np.cos(theta), rho * np.sin(theta), b * np.sin(phi)))


def sample_square_torus(n_points, shape_params, rng):
    """Sample uniformly from the surface of a square torus.

    Shape parameters:
        L (float): Outer square side length.
        l (float): Inner side side length.
        h (float): Thickness in the z direction.
    """
    L = shape_params["L"]
    l = shape_params["l"]
    h = shape_params["h"]

    if not (0 < l < L and h > 0):
        raise ValueError("Parameters must satisfy: 0 < l < L and h > 0.")

    faces = []

    # Top and bottom faces.
    for z in [-h / 2, h / 2]:
        for side in [(-L / 2, -l / 2), (l / 2, L / 2)]:
            faces.append(((-L / 2, L / 2), side, (z, z)))
            faces.append((side, (-l / 2, l / 2), (z, z)))

    # Outer and inner walls.
    for d in [L, l]:
        for s in [-d / 2, d / 2]:
            faces.append(((s, s), (-d / 2, d / 2), (-h / 2, h / 2)))
            faces.append(((-d / 2, d / 2), (s, s), (-h / 2, h / 2)))

    faces = np.array(faces)

    # Compute individual face areas.
    lengths = faces[:, :, 1] - faces[:, :, 0]
    dx, dy, dz = lengths.T

    areas = dx * dy + dx * dz + dy * dz
    probabilities = areas / areas.sum()

    # Select faces with probability proportional to area.
    indices = rng.choice(len(faces), size=n_points, p=probabilities)

    # Sample uniformly on the selected faces.
    return rng.uniform(faces[indices, :, 0], faces[indices, :, 1])


def sample_sphere_two_loops(n_points, shape_params, rng):
    """Sample a sphere with two attached loops.

    Shape parameters:
        R (float): Radius of the sphere.
        r1 (float): Radius of the left loop.
        r2 (float): Radius of the right loop.
    """
    R = shape_params["R"]
    r1 = shape_params["r1"]
    r2 = shape_params["r2"]

    if not (R > 0 and r1 > 0 and r2 > 0):
        raise ValueError("All radii must be positive.")

    area = 4 * np.pi * R**2
    length1 = 2 * np.pi * r1
    length2 = 2 * np.pi * r2
    length = length1 + length2

    # Estimate a common characteristic spacing.
    d = (length + np.sqrt(length**2 + 4 * n_points * area)) / (2 * n_points)

    if n_points > 100:
        min_loop_points = max(30, round(0.1 * n_points))
    else:
        min_loop_points = round(0.1 * n_points)

    n1 = max(min_loop_points, round(length1 / d))
    n2 = max(min_loop_points, round(length2 / d))
    n_sphere = n_points - n1 - n2

    # Sample the sphere uniformly.
    theta = rng.uniform(0, 2 * np.pi, n_sphere)
    z = rng.uniform(-R, R, n_sphere)

    rho = np.sqrt(R**2 - z**2)

    sphere = np.column_stack((rho * np.cos(theta), rho * np.sin(theta), z))

    # Sample the left loop uniformly.
    phi1 = rng.uniform(0, 2 * np.pi, n1)
    c1 = -R - r1

    loop1 = np.column_stack((c1 + r1 * np.cos(phi1), r1 * np.sin(phi1), np.zeros(n1)))

    # Sample the right loop uniformly.
    phi2 = rng.uniform(0, 2 * np.pi, n2)
    c2 = R + r2

    loop2 = np.column_stack((c2 + r2 * np.cos(phi2), r2 * np.sin(phi2), np.zeros(n2)))

    return np.vstack((sphere, loop1, loop2))


SAMPLERS = {
    "line": sample_line,
    "circle": sample_circle,
    "disk": sample_disk,
    "ball": sample_ball,
    "sphere": sample_sphere,
    "cube": sample_cube,
    "solid_ellipsoid": sample_solid_ellipsoid,
    "torus": sample_torus,
    "annulus": sample_annulus,
    "pyramid": sample_pyramid,
    "ellipsoid": sample_ellipsoid,
    "mobius_strip": sample_mobius_strip,
    "cylinder": sample_cylinder,
    "figure_eight": sample_figure_eight,
    "punctured_sphere": sample_punctured_sphere,
    "cube_surface": sample_cube_surface,
    "pyramid_surface": sample_pyramid_surface,
    "cylinder_surface": sample_cylinder_surface,
    "square_outline": sample_square_outline,
    "open_tube": sample_open_tube,
    "solid_torus": sample_solid_torus,
    "disk_two_holes": sample_disk_two_holes,
    "punctured_torus": sample_punctured_torus,
    "elliptical_torus": sample_elliptical_torus,
    "square_torus": sample_square_torus,
    "sphere_two_loops": sample_sphere_two_loops,
}

BETTI_NUMBERS = {
    "line": (1, 0, 0),
    "circle": (1, 1, 0),
    "disk": (1, 0, 0),
    "ball": (1, 0, 0),
    "sphere": (1, 0, 1),
    "cube": (1, 0, 0),
    "solid_ellipsoid": (1, 0, 0),
    "torus": (1, 2, 1),
    "annulus": (1, 1, 0),
    "pyramid": (1, 0, 0),
    "ellipsoid": (1, 0, 1),
    "mobius_strip": (1, 1, 0),
    "cylinder": (1, 0, 0),
    "figure_eight": (1, 2, 0),
    "punctured_sphere": (1, 0, 0),
    "cube_surface": (1, 0, 1),
    "pyramid_surface": (1, 0, 1),
    "cylinder_surface": (1, 0, 1),
    "square_outline": (1, 1, 0),
    "open_tube": (1, 1, 0),
    "solid_torus": (1, 1, 0),
    "disk_two_holes": (1, 2, 0),
    "punctured_torus": (1, 2, 0),
    "elliptical_torus": (1, 2, 1),
    "square_torus": (1, 2, 1),
    "sphere_two_loops": (1, 2, 1),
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
