
include(joinpath(@__DIR__, "shape_sampling.jl"))
using Ripserer, PersistenceDiagrams, Plots, LinearAlgebra, Random

const Bars = Dict{Int, Vector{Tuple{Float64, Float64}}}

"""
Persistence of a point cloud with Ripserer.
dim_max   = highest homology dimension (2 = also look for cavities).
threshold = largest r to compute. Bars still alive at r = threshold get death = Inf.
            Smaller threshold = much faster. `nothing` = no limit.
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
The defaults were tested on my shapes (size about 2, 1000 points, threshold 0.6), where
noise bars stayed below 0.22 / 0.30 / 0.11 and real bars were longer than 0.47 / 0.26 in H1 / H2.
Re-check them if you change the size or the number of points (e.g. for the 4D data).
"""
function betti_numbers(bars; min_persistence=[0.3, 0.4, 0.2])
    dims = sort(collect(keys(bars)))
    return [count(bar -> bar[2] - bar[1] >= min_persistence[k + 1], bars[k]) for k in dims]
end


"Move the centre of the cloud to 0 and scale it so the farthest point is at distance 1."
function normalize_cloud(pts)
    P = [collect(Float64, p) for p in pts]
    c = sum(P) ./ length(P)
    Q = [p .- c for p in P]
    s = maximum(norm.(Q))
    return [Tuple(q ./ s) for q in Q]
end

"""
Farthest-point sampling: keep n_sub evenly spread points (the same greedy method as
ripser's n_perm in Python). Start with point 1, then repeatedly add the point that is
farthest from everything chosen so far.
Returns (chosen points, r_cover), where r_cover = largest distance from any original point
to the chosen ones. It measures how dense the sampling is, i.e. the size of the noise.
"""
function farthest_point_sample(pts, n_sub)
    n = length(pts)
    P = [collect(Float64, p) for p in pts]
    m = min(n_sub, n)
    chosen = [1]
    dist = [norm(P[j] .- P[1]) for j in 1:n]      # distance to the nearest chosen point
    for _ in 2:m
        i = argmax(dist)
        push!(chosen, i)
        dist .= min.(dist, [norm(P[j] .- P[i]) for j in 1:n])
    end
    return pts[chosen], maximum(dist)
end

"""
Counting rule of the combined method.
b0: the largest jump in the sorted H0 deaths (Inf counted as thresh). A real gap between
    pieces was always at least 4x longer than the next bar; noise jumps stayed below 3.3x.
b1: H1 bars longer than k[1] * r_cover.     b2: H2 bars longer than k[2] * r_cover.
(Longest noise / shortest real bar in units of r_cover: H1 2.9 / 4.7, H2 1.3 / 2.4.)
"""
function betti_combined(bars, r_cover; k=(3.7, 1.6), thresh=1.0, top=10)
    d0 = sort([min(d, thresh) for (b, d) in bars[0]]; rev=true)
    d0 = d0[1:min(top, length(d0))]
    b0 = length(d0) <= 1 ? length(d0) : argmax([d0[i] / max(d0[i+1], 1e-12) for i in 1:length(d0)-1])
    b1 = count(bar -> bar[2] - bar[1] > k[1] * r_cover, get(bars, 1, Tuple{Float64,Float64}[]))
    b2 = count(bar -> bar[2] - bar[1] > k[2] * r_cover, get(bars, 2, Tuple{Float64,Float64}[]))
    return [b0, b1, b2]
end

"""
Robust Betti numbers: rescale, thin to n_sub even points, persistence up to r = thresh, count.
Returns (betti, bars, r_cover). The bars belong to the rescaled, thinned cloud.
"""
function betti_robust(pts; n_sub=500, thresh=1.0)
    sub, r_cover = farthest_point_sample(normalize_cloud(pts), n_sub)
    bars = rips_persistence(sub; dim_max=2, threshold=thresh)
    return betti_combined(bars, r_cover; thresh=thresh), bars, r_cover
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
    outdir = joinpath(@__DIR__, "..", "shape_plots", "julia")   # repo/shape_plots/julia
    mkpath(outdir)
    println("   ", rpad("shape", 15), rpad("fixed cutoffs", 16), rpad("combined rule", 16), "expected")
    for (name, pts, expected) in tests
        b_fixed = betti_numbers(rips_persistence(pts))
        b, bars, r_cover = betti_robust(pts)
        println("   ", rpad(name, 15), rpad(string(b_fixed), 16), rpad(string(b), 16), expected,
                b == expected ? "   OK" : "   CHECK")
        savefig(plot_persistence(bars; title="$name (rescaled)", r_max=1.0),
                joinpath(outdir, "persistence_$(replace(name, " " => "_")).png"))
    end
    println("\nPictures saved in shape_plots/julia/")
end
