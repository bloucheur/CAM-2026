include(joinpath(@__DIR__, "..", "src", "MeteoFrance.jl"))
include(joinpath(@__DIR__, "..", "src", "plots.jl"))

const OUT = abspath(joinpath(@__DIR__, "..", "data", "processed", "meteofrance"))
const RES = abspath(joinpath(@__DIR__, "..", "results"))
mkpath(RES)

const START = DateTime(2018, 6, 1)
const STOP = DateTime(2018, 6, 8)
const RANK = 8

D = load_matrix(OUT, START, STOP; variable=:t)
comp = [count(!ismissing, @view D.M[i, :]) / size(D.M, 2) for i in 1:size(D.M, 1)]
keep = findall(>(0.99), comp)
Msub = D.M[keep, :]
good_t = [t for t in 1:size(Msub, 2) if all(!ismissing, @view Msub[:, t])]
G = Float64.(Msub[:, good_t])
lat = D.lat[keep]; lon = D.lon[keep]; elev = D.elev[keep]
times = D.timestamps[good_t]
m, n = size(G)
println("ground-truth block: $m stations × $n timesteps")

Lu = spatial_laplacian(lat, lon, elev; k=5, p=2.0)
Lw = path_laplacian(n; bandwidth=1)
U0 = svd_init(G, RANK)

methods = [
    ("IDW", H -> impute(H, IDW(; k=5, p=2.0, max_distance_km=200.0); lat=lat, lon=lon)),
    ("PCA", H -> impute(H, PCA(; k=RANK))),
    ("LMaFiT", H -> impute(H, LMaFit(; r=RANK, maxiter=300))),
    ("SoftImpute", H -> impute(H, SoftImpute(; max_rank=RANK, max_iters=100))),
    ("RTRMC", H -> impute(H, RTRMC(; r=RANK, lambda=0.01, maxiter=150, tol=1e-5, U0=U0))),
    ("GR-RTRMC", H -> impute(H, GRRTRMC(; r=RANK, lambda=0.01, lambda_u=10.0, lambda_w=0.5,
                                        laplacian_u=Lu, laplacian_w=Lw, cg_tol=1e-9,
                                        maxiter=150, tol=1e-5, U0=U0))),
]

function run_scenario(G, mask)
    H = holed(G, mask)
    out = Dict{String,Any}()
    rm_ = Dict{String,Float64}()
    tm_ = Dict{String,Float64}()
    for (name, f) in methods
        t = @elapsed est = f(H)
        out[name] = est
        rm_[name] = rmse(G, est, mask)
        tm_[name] = t
        println("  $name: RMSE=$(round(rm_[name], digits=3)) °C  time=$(round(t, digits=2)) s")
    end
    return out, rm_, tm_
end

println("Block scenario:")
bmask = block_mask(G; n_blocks=30, min_len=60, max_len=160, seed=43)
bout, brm, btm = run_scenario(G, bmask)

println("Spread scenario:")
smask = spread_mask(G; frac=0.1, seed=44)
sout, srm, stm = run_scenario(G, smask)

order = [n for (n, _) in methods]
table = DataFrame(
    method=order,
    block_rmse=[round(brm[k], digits=3) for k in order],
    block_time_s=[round(btm[k], digits=2) for k in order],
    spread_rmse=[round(srm[k], digits=3) for k in order],
    spread_time_s=[round(stm[k], digits=2) for k in order],
)
println("\n", table)
CSV.write(joinpath(RES, "table.csv"), table)

r = argmax(vec(sum(bmask, dims=2)))
cols = findall(bmask[r, :])
lo = max(1, minimum(cols) - 60); hi = min(n, maximum(cols) + 60)
win = lo:hi
truth = G[r, win] .- 273.15
imps = Dict(name => (bout[name][r, win] .- 273.15) for name in order)
p = plot_overlay(collect(times[win]), truth, imps,
                 (times[first(cols)], times[last(cols)]);
                 title="Météo-France temperature imputation (station $(D.ids[keep[r]]))",
                 method_order=order)
save_overlay(p, joinpath(RES, "overlay.pdf"))
println("wrote ", joinpath(RES, "table.csv"), " and ", joinpath(RES, "overlay.pdf"))
