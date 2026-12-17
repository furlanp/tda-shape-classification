
include(joinpath(@__DIR__, "shape_sampling.jl"))
using Plots, Random

"3D scatter plot of a point cloud, with equal axes so shapes are not distorted."
function plot_cloud(pts, title=""; markersize=1.5)
    xs, ys, zs = getindex.(pts, 1), getindex.(pts, 2), getindex.(pts, 3)
    m = maximum(abs, vcat(xs, ys, zs))
    return scatter(xs, ys, zs; markersize=markersize, markerstrokewidth=0, label="",
                   title=title, xlims=(-m, m), ylims=(-m, m), zlims=(-m, m))
end


if abspath(PROGRAM_FILE) == @__FILE__
    rng = MersenneTwister(42)          
    plots = [plot_cloud(f(800; rng=rng), name) for (name, f) in SHAPES]
    fig = plot(plots...; layout=(3, 3), size=(1100, 1000))
    outdir = joinpath(@__DIR__, "..", "shape_plots", "julia") 
    mkpath(outdir)
    out = joinpath(outdir, "all_shapes.png")
    savefig(fig, out)
    println("Saved ", out)
end

