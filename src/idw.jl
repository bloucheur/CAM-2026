struct IDW <: Imputor
    k::Int
    p::Float64
    max_distance_km::Float64
    max_elevation_diff_m::Float64
    verbose::Bool
end

function IDW(; k::Int=5, p::Real=2.0, max_distance_km::Real=Inf,
             max_elevation_diff_m::Real=Inf, verbose::Bool=false)
    return IDW(k, Float64(p), Float64(max_distance_km), Float64(max_elevation_diff_m), verbose)
end

function _haversine_km(lat1::Real, lon1::Real, lat2::Real, lon2::Real)
    R = 6371.0
    φ1 = deg2rad(lat1); φ2 = deg2rad(lat2)
    Δφ = deg2rad(lat2 - lat1); Δλ = deg2rad(lon2 - lon1)
    a = sin(Δφ / 2)^2 + cos(φ1) * cos(φ2) * sin(Δλ / 2)^2
    return R * 2 * atan(sqrt(a), sqrt(1 - a))
end

function impute!(data::AbstractMatrix{Union{T,Missing}}, meth::IDW;
                 lat::Union{Nothing,AbstractVector{<:Real}}=nothing,
                 lon::Union{Nothing,AbstractVector{<:Real}}=nothing,
                 elevation::Union{Nothing,AbstractVector{<:Real}}=nothing,
                 distance::Union{Nothing,AbstractMatrix{<:Real}}=nothing,
                 dims=nothing) where {T<:Real}
    n, Tcols = size(data)
    local D::Matrix{Float64}
    if distance !== nothing
        D = Matrix{Float64}(distance)
        @inbounds for i in 1:n
            D[i, i] = 0.0
        end
    else
        (lat !== nothing && lon !== nothing) ||
            throw(ArgumentError("IDW needs a `distance` matrix or both `lat` and `lon`"))
        D = Matrix{Float64}(undef, n, n)
        @inbounds for i in 1:n, j in 1:n
            D[i, j] = i == j ? 0.0 : _haversine_km(lat[i], lon[i], lat[j], lon[j])
        end
    end

    use_elev = isfinite(meth.max_elevation_diff_m) && elevation !== nothing
    neighbour_order = Vector{Vector{Int}}(undef, n)
    for i in 1:n
        cands = Int[]
        for j in 1:n
            j == i && continue
            isfinite(D[i, j]) || continue
            D[i, j] <= meth.max_distance_km || continue
            if use_elev && abs(elevation[j] - elevation[i]) > meth.max_elevation_diff_m
                continue
            end
            push!(cands, j)
        end
        sort!(cands; by=j -> D[i, j])
        neighbour_order[i] = cands
    end

    eps_km = 1e-6
    @inbounds for t in 1:Tcols, i in 1:n
        ismissing(data[i, t]) || continue
        wsum = 0.0; vtot = 0.0; used = 0
        for j in neighbour_order[i]
            used >= meth.k && break
            v = data[j, t]
            ismissing(v) && continue
            w = 1.0 / ((D[i, j] + eps_km)^meth.p)
            wsum += w; vtot += w * Float64(v); used += 1
        end
        used > 0 && (data[i, t] = vtot / wsum)
    end
    return data
end

impute!(data::AbstractMatrix{Missing}, meth::IDW; kwargs...) = data

function impute(data::AbstractMatrix{Union{T,Missing}}, meth::IDW; kwargs...) where {T<:Real}
    return impute!(trycopy(data), meth; kwargs...)
end
