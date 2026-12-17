
using LinearAlgebra, Random

const Point3 = NTuple{3,Float64}


# Turn a 3-element vector into a tuple (the lab format).
tup(v) = (Float64(v[1]), Float64(v[2]), Float64(v[3]))

# A uniformly random direction = a random point on the unit sphere.
# Trick: a vector of 3 Gaussian numbers points in a uniformly random direction.
function randdir(rng)
    v = randn(rng, 3)
    return v ./ norm(v)
end

# Rejection sampling: propose random points, keep only the accepted ones,
# until we have n of them.
function rejection_sample(n, propose, accept)
    pts = Point3[]
    while length(pts) < n
        p = propose()
        accept(p) && push!(pts, tup(p))
    end
    return pts
end

# A uniform random point inside the triangle ABC.
function sample_triangle(rng, A, B, C)
    u, v = rand(rng), rand(rng)
    if u + v > 1            # fold points from the "wrong half" back in
        u, v = 1 - u, 1 - v
    end
    return A .+ u .* (B .- A) .+ v .* (C .- A)
end

# Uniform points on a surface made of triangles.
# Bigger triangles get proportionally more points.
function sample_triangles(rng, n, triangles)
    areas = [norm(cross(B .- A, C .- A)) / 2 for (A, B, C) in triangles]
    cumulative = cumsum(areas)
    pts = Point3[]
    for _ in 1:n
        i = searchsortedfirst(cumulative, rand(rng) * cumulative[end])
        A, B, C = triangles[i]
        push!(pts, tup(sample_triangle(rng, A, B, C)))
    end
    return pts
end


"Line segment along the x-axis (1D, long and thin)."
function sample_segment(n; len=2.0, rng=Random.default_rng())
    return [(len * (rand(rng) - 0.5), 0.0, 0.0) for _ in 1:n]
end

"Flat disc in the xy-plane. thickness > 0 gives a thin solid coin."
function sample_disk(n; radius=1.0, thickness=0.0, rng=Random.default_rng())
    pts = Point3[]
    for _ in 1:n
        ρ = radius * sqrt(rand(rng))      # sqrt: otherwise points crowd the centre
        θ = 2π * rand(rng)
        z = thickness * (rand(rng) - 0.5)
        push!(pts, (ρ * cos(θ), ρ * sin(θ), z))
    end
    return pts
end

"Sphere = only the SURFACE of a ball (2D, hollow)."
function sample_sphere(n; radius=1.0, rng=Random.default_rng())
    return [tup(radius .* randdir(rng)) for _ in 1:n]
end

"Ball = a SOLID sphere (3D, filled)."
function sample_ball(n; radius=1.0, rng=Random.default_rng())
    # cube root: outer shells have more volume, so they need more points
    return [tup(radius * cbrt(rand(rng)) .* randdir(rng)) for _ in 1:n]
end

"Cube centred at the origin. solid=false samples only its 6 faces."
function sample_cube(n; side=2.0, solid=true, rng=Random.default_rng())
    h = side / 2
    if solid
        return [tup(side .* (rand(rng, 3) .- 0.5)) for _ in 1:n]
    end
    pts = Point3[]
    for _ in 1:n
        p = side .* (rand(rng, 3) .- 0.5)  # random point in the cube...
        k = rand(rng, 1:3)                 # ...then push one coordinate
        p[k] = rand(rng, Bool) ? h : -h    # onto a face (all faces have equal area)
        push!(pts, tup(p))
    end
    return pts
end

"Square pyramid: base side `base`, height `height`. solid=false samples its 5 faces."
function sample_pyramid(n; base=2.0, height=2.0, solid=true, rng=Random.default_rng())
    h = base / 2
    shift = height / 4                     # moves the centre of mass to the origin
    if solid
        propose() = [base * (rand(rng) - 0.5), base * (rand(rng) - 0.5), height * rand(rng)]
        # at height z the cross-section is a square of half-side h * (1 - z/height)
        inside(p) = max(abs(p[1]), abs(p[2])) <= h * (1 - p[3] / height)
        pts = rejection_sample(n, propose, inside)
    else
        c1, c2, c3, c4 = [h, h, 0.0], [-h, h, 0.0], [-h, -h, 0.0], [h, -h, 0.0]
        apex = [0.0, 0.0, height]
        triangles = [(c1, c2, c3), (c1, c3, c4),                        # base
                     (c1, c2, apex), (c2, c3, apex), (c3, c4, apex), (c4, c1, apex)]
        pts = sample_triangles(rng, n, triangles)
    end
    return [(x, y, z - shift) for (x, y, z) in pts]
end

"""
Torus around the z-axis. R = distance from the centre to the middle of the tube,
r = radius of the tube. solid=false (default) = only the surface, like an inner tube.
"""
function sample_torus(n; R=1.0, r=0.35, solid=false, rng=Random.default_rng())
    if solid
        propose() = [(R + r) * (2rand(rng) - 1), (R + r) * (2rand(rng) - 1), r * (2rand(rng) - 1)]
        inside(p) = (hypot(p[1], p[2]) - R)^2 + p[3]^2 <= r^2
        return rejection_sample(n, propose, inside)
    end
    pts = Point3[]
    while length(pts) < n
        θ, φ = 2π * rand(rng), 2π * rand(rng)  # θ: around the big hole, φ: around the tube
        # the outer side of the torus has more area than the inner side,
        # so we keep a point with probability proportional to its distance from the axis
        if rand(rng) <= (R + r * cos(φ)) / (R + r)
            push!(pts, ((R + r * cos(φ)) * cos(θ), (R + r * cos(φ)) * sin(θ), r * sin(φ)))
        end
    end
    return pts
end

"Ellipsoid with semi-axes a, b, c. solid=true (default) = filled; false = only the surface."
function sample_ellipsoid(n; a=1.0, b=0.7, c=0.45, solid=true, rng=Random.default_rng())
    if solid
        # stretching a uniform ball keeps the points uniform
        return [tup([a, b, c] .* (cbrt(rand(rng)) .* randdir(rng))) for _ in 1:n]
    end
    # stretching a sphere does NOT keep the points uniform (they crowd at the
    # flat parts), so we correct with rejection based on the local stretch
    gmax = max(b * c, a * c, a * b)
    pts = Point3[]
    while length(pts) < n
        u = randdir(rng)
        g = sqrt((b * c * u[1])^2 + (a * c * u[2])^2 + (a * b * u[3])^2)
        rand(rng) * gmax <= g && push!(pts, (a * u[1], b * u[2], c * u[3]))
    end
    return pts
end

"""
Perturbed 3-disc ("potato"): a solid ball whose radius changes smoothly with direction.
bumpiness = how strong the bumps are (0 = perfect ball, keep it below 0.5).
Use the same rng seed to get the same potato again.
"""
function sample_potato(n; radius=1.0, bumpiness=0.25, nbumps=4, rng=Random.default_rng())
    # random smooth bumps: a few sine waves in random directions
    dirs = [randdir(rng) for _ in 1:nbumps]
    freqs = 1.5 .+ 1.5 .* rand(rng, nbumps)
    phases = 2π .* rand(rng, nbumps)
    bump(d) = sum(sin(freqs[i] * dot(dirs[i], d) + phases[i]) for i in 1:nbumps) / nbumps
    surface_radius(d) = radius * (1 + bumpiness * bump(d))   # radius in direction d

    rmax = radius * (1 + bumpiness)
    propose() = rmax .* (2 .* rand(rng, 3) .- 1)
    inside(p) = norm(p) <= surface_radius(p ./ norm(p))
    return rejection_sample(n, propose, inside)
end

# All shapes in one place, so we can loop over them (name => function).
const SHAPES = [
    "segment"   => sample_segment,
    "disk"      => sample_disk,
    "sphere"    => sample_sphere,
    "ball"      => sample_ball,
    "cube"      => sample_cube,
    "pyramid"   => sample_pyramid,
    "torus"     => sample_torus,
    "potato"    => sample_potato,
    "ellipsoid" => sample_ellipsoid,
]

"Move every point by a small random amount (Gaussian noise of size σ)."
add_noise(pts, σ; rng=Random.default_rng()) = [tup(collect(p) .+ σ .* randn(rng, 3)) for p in pts]

"A uniformly random rotation matrix (3×3)."
function random_rotation(; rng=Random.default_rng())
    F = qr(randn(rng, 3, 3))
    Q = Matrix(F.Q) * Diagonal(sign.(diag(F.R)))
    if det(Q) < 0              # det = -1 would be a mirror image, not a rotation
        Q[:, 1] .*= -1
    end
    return Q
end

rotate(pts, Q) = [tup(Q * collect(p)) for p in pts]
translate(pts, t) = [tup(collect(p) .+ t) for p in pts]
