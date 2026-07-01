struct LMaFit <: Imputor
    r::Int
    lambda::Float64
    tol::Float64
    maxiter::Int
    verbose::Bool
end

LMaFit(; r=3, lambda=1e-2, tol=1e-5, maxiter=500, verbose=false) =
    LMaFit(r, lambda, tol, maxiter, verbose)

function impute!(data::AbstractMatrix{Union{T,Missing}}, meth::LMaFit; dims=nothing) where {T<:Real}
    m, n = size(data)
    r = clamp(meth.r, 1, min(m, n))
    λ = meth.lambda
    obs = .!ismissing.(data)
    rows = [findall(@view obs[i, :]) for i in 1:m]
    cols = [findall(@view obs[:, j]) for j in 1:n]
    vals = [ismissing(data[i]) ? 0.0 : Float64(data[i]) for i in CartesianIndices(data)]

    μ = mean(vals[i] for i in findall(obs))
    Z = fill(μ, m, n)
    @inbounds for i in findall(obs)
        Z[i] = vals[i]
    end
    F = svd(Z)
    s = sqrt.(F.S[1:r])
    X = F.U[:, 1:r] .* s'
    Y = s .* F.Vt[1:r, :]

    prev = Inf
    for it in 1:meth.maxiter
        @inbounds for i in 1:m
            J = rows[i]; isempty(J) && continue
            Yj = Y[:, J]
            X[i, :] = (Yj * Yj' + λ * I) \ (Yj * vals[CartesianIndex.(i, J)])
        end
        @inbounds for j in 1:n
            Ii = cols[j]; isempty(Ii) && continue
            Xi = X[Ii, :]
            Y[:, j] = (Xi' * Xi + λ * I) \ (Xi' * vals[CartesianIndex.(Ii, j)])
        end
        res = 0.0
        @inbounds for i in 1:m, j in rows[i]
            d = dot(@view(X[i, :]), @view(Y[:, j])) - vals[CartesianIndex(i, j)]
            res += d * d
        end
        res = sqrt(res)
        meth.verbose && println("[LMaFit] iter $it res=$res")
        abs(prev - res) <= meth.tol * max(1.0, prev) && break
        prev = res
    end

    P = X * Y
    @inbounds for idx in CartesianIndices(data)
        ismissing(data[idx]) && (data[idx] = P[idx])
    end
    return data
end

impute!(data::AbstractMatrix{Missing}, meth::LMaFit; kwargs...) = data
