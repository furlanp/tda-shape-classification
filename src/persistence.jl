
include(joinpath(@__DIR__, "shape_sampling.jl"))
using Ripserer, PersistenceDiagrams, Plots, LinearAlgebra, Random

const Bars = Dict{Int, Vector{Tuple{Float64, Float64}}}

"""
Persistence of a point cloud with Ripserer.
dim_max   = highest homology dimension (2 = also look for cavities).
threshold = largest r to compute. Bars still alive at r = threshold get death = Inf.
            Smaller threshold = much faster. `nothing` = no limit.
Coefficients are Z2 (Ripserer's default), like in our hand calculations.
"""
function rips_persistence(pts; dim_max=2, threshold=0.6)
    diagrams = threshold === nothing ? ripserer(pts; dim_max=dim_max) :
                                       ripserer(pts; dim_max=dim_max, threshold=threshold)
    bars = Bars()
    for (k, diagram) in enumerate(diagrams)            # diagrams[1] is dimension 0
        bars[k - 1] = sort([(Float64(birth(i)), Float64(death(i))) for i in diagram])
    end
    return bars
end


"""
Betti numbers of the SHAPE = number of long bars per dimension. Short bars are noise.
min_persistence = cutoff per dimension [H0, H1, H2].
The defaults were tested on our shapes (size about 2, 1000 points, threshold 0.6), where
noise bars stayed below 0.22 / 0.30 / 0.11 and real bars were longer than 0.47 / 0.26 in H1 / H2.
Re-check them if you change the size or the number of points (e.g. for the 4D data).
"""
function betti_numbers(bars; min_persistence=[0.3, 0.4, 0.2])
    dims = sort(collect(keys(bars)))
    return [count(bar -> bar[2] - bar[1] >= min_persistence[k + 1], bars[k]) for k in dims]
end

"Betti numbers of the Rips complex at ONE scale r = bars alive at r."
betti_at(bars, r) = [count(bar -> bar[1] <= r < bar[2], bars[k]) for k in sort(collect(keys(bars)))]


const DIM_COLORS = [:red, :orange, :blue]    # Lab 10 colours: red = H0, orange = H1; blue = H2

"""
Barcode. Per dimension, only the max_bars longest bars are drawn, and none shorter than
hide_shorter_than (H0 alone has hundreds of short noise bars that would hide the rest).
"""
function plot_barcode(bars; title="Barcode", hide_shorter_than=0.05, max_bars=10, r_max=0.6)
    top = r_max       # infinite bars = still alive at the threshold, so draw them up to it
    p = plot(; title=title, xlabel="r", yticks=false, legend=:bottomright, xlims=(0, 1.02 * top))
    row = 0
    for k in sort(collect(keys(bars)))
        shown = [bar for bar in bars[k] if bar[2] - bar[1] >= hide_shorter_than]
        sort!(shown, by = bar -> bar[2] - bar[1], rev = true)
        shown = shown[1:min(max_bars, length(shown))]
        for (i, (b, d)) in enumerate(shown)
            row += 1
            lab = i == 1 ? "H$k" : ""
            if isfinite(d)
                plot!(p, [b, d], [row, row]; color=DIM_COLORS[k + 1], linewidth=2, label=lab)
            else                                       # infinite bar = arrow (Lab 10)
                plot!(p, [b, top], [row, row]; color=DIM_COLORS[k + 1], linewidth=2, label=lab, arrow=true)
            end
        end
    end
    return p
end

"Persistence diagram: one dot (birth, death) per bar. Infinite bars sit on the top line."
function plot_diagram(bars; title="Persistence diagram", r_max=0.6)
    top = r_max       # infinite bars are drawn on the line death = r_max
    p = plot([0, top], [0, top]; color=:gray, linestyle=:dash, label="", title=title,
             xlabel="birth", ylabel="death", xlims=(0, top), ylims=(0, 1.05 * top), aspect_ratio=:equal)
    for k in sort(collect(keys(bars)))
        isempty(bars[k]) && continue
        xs = [b for (b, d) in bars[k]]
        ys = [isfinite(d) ? d : top for (b, d) in bars[k]]
        scatter!(p, xs, ys; color=DIM_COLORS[k + 1], label="H$k", markerstrokewidth=0)
    end
    hline!(p, [top]; color=:black, linestyle=:dot, label="infinite")
    return p
end

"Barcode and persistence diagram side by side. r_max = the threshold used in rips_persistence."
function plot_persistence(bars; title="", hide_shorter_than=0.05, max_bars=10, r_max=0.6)
    return plot(plot_barcode(bars; title="Barcode: $title", hide_shorter_than=hide_shorter_than,
                             max_bars=max_bars, r_max=r_max),
                plot_diagram(bars; title="Diagram: $title", r_max=r_max); layout=(1, 2), size=(1100, 450))
end


"Delete every point closer than ρ to the cloud's centre (the brief's 'remove a ball' idea)."
function remove_ball(pts, ρ)
    c = sum(collect(Float64, p) for p in pts) ./ length(pts)
    return [p for p in pts if norm(collect(Float64, p) .- c) >= ρ]
end


if abspath(PROGRAM_FILE) == @__FILE__
    println("Betti numbers of the shapes, 1000 points each (the segment is the slowest)")
    rng = MersenneTwister(1)
    tests = [("segment",       sample_segment(1000; rng=rng),             [1, 0, 0]),
             ("disk",          sample_disk(1000; rng=rng),                [1, 0, 0]),
             ("sphere",        sample_sphere(1000; rng=rng),              [1, 0, 1]),
             ("ball",          sample_ball(1000; rng=rng),                [1, 0, 0]),
             ("cube surface",  sample_cube(1000; solid=false, rng=rng),   [1, 0, 1]),
             ("torus surface", sample_torus(1000; rng=rng),               [1, 2, 1]),
             ("solid torus",   sample_torus(1000; solid=true, rng=rng),   [1, 1, 0])]
    outdir = joinpath(@__DIR__, "..", "shape_plots", "julia")
    # repo/shape_plots/julia
    mkpath(outdir)
    for (name, pts, expected) in tests
        bars = rips_persistence(pts)
        b = betti_numbers(bars)
        println("   ", rpad(name, 15), "Betti = ", b, "   expected ", expected, b == expected ? "   OK" : "   CHECK")
        savefig(plot_persistence(bars; title=name),
                joinpath(outdir, "persistence_$(replace(name, " " => "_")).png"))
    end
    println("\nPictures saved in shape_plots/julia/")
end
