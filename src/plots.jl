using RCall
using Dates
using DataFrames

const _PLOT_R = abspath(joinpath(@__DIR__, "plots.R"))
const _RINIT = Ref(false)

function ensure_r_env()
    _RINIT[] && return
    R"source($_PLOT_R)"
    _RINIT[] = true
    return
end

_epoch(dt::DateTime) = Dates.datetime2unix(dt)

function plot_overlay(timestamps, truth, imputations, mask_range;
                      title=nothing, ylab="Temperature (°C)", method_order=nothing)
    ensure_r_env()
    n = length(timestamps)
    ts = _epoch.(timestamps)
    rt = collect(Float64, ts)
    rv = Float64[ismissing(v) ? NaN : Float64(v) for v in truth]
    rs = fill("truth", n)
    ms, me = mask_range
    inm = [ms <= t <= me for t in timestamps]
    names = method_order === nothing ? collect(keys(imputations)) : method_order
    for nm in names
        v = imputations[nm]
        for i in 1:n
            inm[i] || continue
            push!(rt, ts[i])
            push!(rv, ismissing(v[i]) ? NaN : Float64(v[i]))
            push!(rs, String(nm))
        end
    end
    df = DataFrame(timestamp=rt, value=rv, series=rs)
    @rput df
    R"""df$timestamp <- as.POSIXct(df$timestamp, origin="1970-01-01", tz="UTC")"""
    mse = _epoch(ms); mee = _epoch(me)
    ttl = title === nothing ? R"NULL" : title
    return R"""plot_imputation_overlay(df,
        as.POSIXct($mse, origin="1970-01-01", tz="UTC"),
        as.POSIXct($mee, origin="1970-01-01", tz="UTC"),
        title=$ttl, ylab=$ylab)"""
end

function save_overlay(p, path; width_in=7.0, height_in=3.8, dpi=300)
    ensure_r_env()
    mkpath(dirname(abspath(path)))
    R"save_plot($p, $path, width_in=$width_in, height_in=$height_in, dpi=$dpi)"
    return abspath(path)
end
