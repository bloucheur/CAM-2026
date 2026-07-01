struct SoftImpute <: Imputor
    shrinkage_value::Union{Float64,Nothing}
    convergence_threshold::Float64
    max_iters::Int
    max_rank::Union{Int,Nothing}
    verbose::Bool
end

function SoftImpute(; shrinkage_value=nothing, convergence_threshold=1e-3,
                    max_iters=100, max_rank=nothing, verbose=false)
    return SoftImpute(shrinkage_value, convergence_threshold, max_iters, max_rank, verbose)
end

function _si_svd_step(X, tau, max_rank)
    if max_rank === nothing
        U, s, V = svd(X)
    else
        U, s, V = tsvd(X, max_rank)
    end
    st = max.(s .- tau, 0.0)
    rk = count(>(0), st)
    rk == 0 && return zeros(size(X)), 0
    return U[:, 1:rk] * Diagonal(st[1:rk]) * V[:, 1:rk]', rk
end

function impute!(data::AbstractMatrix{Union{T,Missing}}, meth::SoftImpute; dims=nothing) where {T<:Real}
    miss = ismissing.(data)
    X = zeros(Float64, size(data))
    @inbounds for i in findall(.!miss)
        X[i] = Float64(data[i])
    end
    s1 = maximum(tsvd(X, 1)[2])
    tau = meth.shrinkage_value === nothing ? s1 / 50.0 : meth.shrinkage_value
    for it in 1:meth.max_iters
        Xr, rk = _si_svd_step(X, tau, meth.max_rank)
        d = norm(Xr[miss] .- X[miss])
        on = norm(X[miss])
        X[miss] .= Xr[miss]
        meth.verbose && println("[SoftImpute] iter $it rank=$rk")
        on > 0 && d / on < meth.convergence_threshold && break
    end
    @inbounds for idx in CartesianIndices(data)
        ismissing(data[idx]) && (data[idx] = X[idx])
    end
    return data
end

impute!(data::AbstractMatrix{Missing}, meth::SoftImpute; kwargs...) = data
