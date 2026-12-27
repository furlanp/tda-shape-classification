
include(joinpath(@__DIR__, "persistence.jl"))

const ROOT = joinpath(@__DIR__, "..")

"Read a CSV with one point per line (x,y,z) into the lab format: a Vector of tuples."
read_cloud(path) = [Tuple(parse.(Float64, split(line, ","))) for line in eachline(path) if !isempty(strip(line))]

"Write a cloud as CSV, one point per line."
function write_cloud(path, pts)
    open(path, "w") do io
        for p in pts
            println(io, join(p, ","))
        end
    end
end

# Correct Betti numbers of his shapes (names as in his sampler.py)
const EXPECTED_HIS = Dict(
    "line" => [1, 0, 0], "circle" => [1, 1, 0], "disk" => [1, 0, 0], "ball" => [1, 0, 0],
    "sphere" => [1, 0, 1], "cube" => [1, 0, 0], "solid_ellipsoid" => [1, 0, 0], "torus" => [1, 2, 1],
    "annulus" => [1, 1, 0], "pyramid" => [1, 0, 0], "ellipsoid" => [1, 0, 1],
    "mobius_strip" => [1, 1, 0], "cylinder" => [1, 0, 0], "figure_eight" => [1, 2, 0],
    "punctured_sphere" => [1, 0, 0])

# ---------------------------------------------------------------------------
# furl clouds through my pipeline
# ---------------------------------------------------------------------------
println("A. furl clouds through my pipeline: old fixed cutoffs vs the combined rule")
indir = joinpath(ROOT, "data", "python")
isdir(indir) || error("No folder data/python. Run  python src/cross_export.py  first.")
outdir = joinpath(ROOT, "shape_plots", "julia", "cross")
mkpath(outdir)
n_ok = 0
files = sort(filter(f -> endswith(f, ".csv"), readdir(indir)))
for file in files
    name = replace(file, ".csv" => "")
    pts = read_cloud(joinpath(indir, file))
    b_fixed = betti_numbers(rips_persistence(pts))
    b, bars, r_cover = betti_robust(pts)
    expected = get(EXPECTED_HIS, name, nothing)
    global n_ok += (b == expected)
    println("   ", rpad(name, 15), "fixed ", rpad(string(b_fixed), 16), "combined ", rpad(string(b), 12),
            "expected ", expected, b == expected ? "   OK" : "   WRONG")
    savefig(plot_persistence(bars; title="$name (furlan cloud, rescaled)", r_max=1.0), joinpath(outdir, "his_$name.png"))
end
println("   combined rule: $n_ok of $(length(files)) correct. Pictures in shape_plots/julia/cross/")

# ---------------------------------------------------------------------------
# My clouds -> CSV for the Python side
# ---------------------------------------------------------------------------
println("\nB. Saving my clouds to data/julia/ for  python src/cross_test.py")
datadir = joinpath(ROOT, "data", "julia")
mkpath(datadir)
rng = MersenneTwister(2)
my = [("segment",       sample_segment(1000; rng=rng)),
        ("disk",          sample_disk(1000; rng=rng)),
        ("sphere",        sample_sphere(1000; rng=rng)),
        ("ball",          sample_ball(1000; rng=rng)),
        ("cube_surface",  sample_cube(1000; solid=false, rng=rng)),
        ("torus_surface", sample_torus(1000; rng=rng)),
        ("solid_torus",   sample_torus(1000; solid=true, rng=rng)),
        ("potato",        sample_potato(1000; rng=rng)),
        ("pyramid",       sample_pyramid(1000; rng=rng)),
        ("ellipsoid",     sample_ellipsoid(1000; rng=rng))]
for (name, pts) in my
    write_cloud(joinpath(datadir, "$name.csv"), pts)
end
println("   saved $(length(my)) clouds")
