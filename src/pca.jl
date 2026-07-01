struct PCA <: Imputor
    k::Int
    verbose::Bool
end

PCA(; k=2, verbose=false) = PCA(k, verbose)

function impute!(data::AbstractMatrix{Union{T,Missing}}, meth::PCA; dims=nothing) where {T<:Real}
    m, n = size(data)
    meth.k > n && error("[PCA] k=$(meth.k) > n=$(n)")
    data_T = permutedims(data)

    gmean = mean(Float64(data[i]) for i in findall(!ismissing, data))
    filled = Matrix{Float64}(undef, n, m)
    for s in 1:m
        col = @view data_T[:, s]
        obs = findall(!ismissing, col)
        μ = isempty(obs) ? gmean : mean(Float64(col[t]) for t in obs)
        for t in 1:n
            filled[t, s] = ismissing(col[t]) ? μ : Float64(col[t])
        end
    end

    F = filled .- mean(filled, dims=1)
    U, _, _ = svd(F' * F)
    P = F * U[:, 1:meth.k]

    for t in findall(col -> any(ismissing, col), eachcol(data_T))
        known_idx = findall(!ismissing, data_T[:, t])
        missing_idx = findall(ismissing, data_T[:, t])
        isempty(known_idx) && continue
        y_t = Float64.(data_T[known_idx, t])
        x_t = y_t .- mean(y_t)
        y_hat = zeros(length(missing_idx))
        for kk in 1:meth.k
            p_k_common = P[known_idx, kk]
            p_k_missing = P[missing_idx, kk]
            h_tk = cor(x_t, p_k_common) * std(x_t) / std(p_k_common)
            y_hat .+= h_tk .* p_k_missing
        end
        data_T[missing_idx, t] .= y_hat .+ mean(y_t)
    end

    data .= permutedims(data_T)
    return data
end

impute!(data::AbstractMatrix{Missing}, meth::PCA; kwargs...) = data
