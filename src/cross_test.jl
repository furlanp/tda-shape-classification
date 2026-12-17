# cross_test.jl: cross-test between the Julia and the Python pipelines.
#
#   Part A: his point clouds (data/python/*.csv, made by cross_export.py)
#           -> our pipeline (Ripserer, threshold 0.6, fixed cutoffs) -> Betti numbers + pictures
#   Part B: our point clouds -> data/julia/*.csv, to be read by cross_test.py
#
# Run from the repo root, AFTER  python src/cross_export.py :
#     julia --project=. src/cross_test.jl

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
    "sphere" => [1, 0, 1], "cube" => [1, 0, 0], "potato" => [1, 0, 0], "torus" => [1, 2, 1],
    "annulus" => [1, 1, 0], "pyramid" => [1, 0, 0], "ellipsoid" => [1, 0, 1],
    "mobius_strip" => [1, 1, 0], "cylinder" => [1, 0, 0], "figure_eight" => [1, 2, 0],
    "hollow_sphere" => [1, 0, 0])

# ---------------------------------------------------------------------------
# Part A: his clouds through our pipeline
# ---------------------------------------------------------------------------
println("A. His clouds through our pipeline (threshold 0.6, cutoffs 0.3 / 0.4 / 0.2)")
indir = joinpath(ROOT, "data", "python")
isdir(indir) || error("No folder data/python. Run  python src/cross_export.py  first.")
outdir = joinpath(ROOT, "shape_plots", "julia", "cross")
mkpath(outdir)
n_ok = 0
files = sort(filter(f -> endswith(f, ".csv"), readdir(indir)))
for file in files
    name = replace(file, ".csv" => "")
    pts = read_cloud(joinpath(indir, file))
    bars = rips_persistence(pts)
    b = betti_numbers(bars)
    expected = get(EXPECTED_HIS, name, nothing)
    global n_ok += (b == expected)
    println("   ", rpad(name, 15), "Betti = ", b, "   expected ", expected, b == expected ? "   OK" : "   WRONG")
    savefig(plot_persistence(bars; title="$name (his cloud)"), joinpath(outdir, "his_$name.png"))
end
println("   $n_ok of $(length(files)) correct. Pictures in shape_plots/julia/cross/")

# ---------------------------------------------------------------------------
# Part B: our clouds -> CSV for the Python side
# ---------------------------------------------------------------------------
println("\nB. Saving our clouds to data/julia/ for  python src/cross_test.py")
datadir = joinpath(ROOT, "data", "julia")
mkpath(datadir)
rng = MersenneTwister(2)
ours = [("segment",       sample_segment(1000; rng=rng)),
        ("disk",          sample_disk(1000; rng=rng)),
        ("sphere",        sample_sphere(1000; rng=rng)),
        ("ball",          sample_ball(1000; rng=rng)),
        ("cube_surface",  sample_cube(1000; solid=false, rng=rng)),
        ("torus_surface", sample_torus(1000; rng=rng)),
        ("solid_torus",   sample_torus(1000; solid=true, rng=rng)),
        ("potato",        sample_potato(1000; rng=rng)),
        ("pyramid",       sample_pyramid(1000; rng=rng)),
        ("ellipsoid",     sample_ellipsoid(1000; rng=rng))]
for (name, pts) in ours
    write_cloud(joinpath(datadir, "$name.csv"), pts)
end
println("   saved $(length(ours)) clouds")
