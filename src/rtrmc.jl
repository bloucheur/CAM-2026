struct RTRMC <: Imputor
    r::Int
    lambda::Float64
    maxiter::Int
    tol::Float64
    verbose::Bool
    U0::Union{Matrix{Float64},Nothing}
end

function RTRMC(; r=3, lambda=0.01, maxiter=1000, tol=1e-6, verbose=false, U0=nothing)
    return RTRMC(r, lambda, maxiter, tol, verbose, U0)
end

function _compute_indexed_product(U::Matrix{Float64}, W::Matrix{Float64}, I::Vector{Int}, J::Vector{Int})
    r = size(U, 2)
    n = length(I)
    ret = zeros(n)
    @inbounds for idx = 1:n
        i, j = I[idx], J[idx]
        dotprod = 0.0
        for k = 1:r
            dotprod += U[i, k] * W[k, j]
        end
        ret[idx] = dotprod
    end
    return ret
end

function _compute_lsqfit(U::Matrix{Float64}, problem::Dict, Chat_sqrt::SparseMatrixCSC{Float64,Int64})
    m = problem["m"]; n = problem["n"]; r = problem["r"]
    i = problem["i"]; j = problem["j"]; k = problem["k"]
    lambda = problem["lambda"]; C = problem["C"]

    col_indices = [findnz(problem["data_sparse"][:, col])[1] for col = 1:n]
    achol = Vector{Matrix{Float64}}(undef, n)
    lambda_sq = lambda^2

    @inbounds for iter = 1:n
        k_c = col_indices[iter]
        if isempty(k_c)
            achol[iter] = sqrt(lambda_sq) * Matrix{Float64}(I, r, r)
            continue
        end
        scaledUi = Chat_sqrt[k_c, iter] .* U[k_c, :]
        AtAi = scaledUi' * scaledUi
        AtAi[diagind(AtAi)] .+= lambda_sq
        achol[iter] = Matrix(cholesky!(Hermitian(AtAi)).U)
    end

    rhs = U' * sparse(i, j, C .^ 2 .* k, m, n)
    W = zeros(r, n)
    @inbounds for iter = 1:n
        AC = achol[iter]
        W[:, iter] = AC \ (AC' \ rhs[:, iter])
    end
    return W, achol, col_indices
end

function _compute_hessian(U::Matrix{Float64}, H::Matrix{Float64}, W::Matrix{Float64},
                          achol::Vector{Matrix{Float64}}, col_indices::Vector{Vector{Int64}},
                          problem::Dict, Chat_sqrt::SparseMatrixCSC{Float64,Int64})
    m = problem["m"]; n = problem["n"]; r = problem["r"]
    i = problem["i"]; j = problem["j"]; k = problem["k"]
    lambda = problem["lambda"]; Chat = problem["Chat"]

    UW = _compute_indexed_product(U, W, i, j)
    RU = Chat .* (UW .- k) .- lambda^2 .* k
    HW = _compute_indexed_product(H, W, i, j)
    Qg = H' * sparse(i, j, RU, m, n) .+ U' * sparse(i, j, Chat .* HW, m, n)

    dW = zeros(r, n)
    @inbounds for iter = 1:n
        AC = achol[iter]
        dW[:, iter] = -(AC \ (AC' \ Qg[:, iter]))
    end
    return dW
end

mutable struct _RTRMCStorage{T,V}
    problem::Dict
    U::T
    W::Union{T,Nothing}
    UW::Union{V,Nothing}
    RU::Union{V,Nothing}
    sqlaWWt::Union{T,Nothing}
    achol::Union{Vector{Matrix{Float64}},Nothing}
    col_indices::Union{Vector{Vector{Int64}},Nothing}
    Chat_sqrt::SparseMatrixCSC{Float64,Int64}
    C::V
end

function _RTRMCStorage(problem::Dict)
    m = problem["m"]; r = problem["r"]
    i = problem["i"]; j = problem["j"]; Chat = problem["Chat"]
    C = ones(length(problem["k"]))
    Chat_sqrt = sparse(i, j, sqrt.(Chat))
    return _RTRMCStorage(problem, zeros(m, r), nothing, nothing, nothing, nothing,
                         nothing, nothing, Chat_sqrt, C)
end

function _update_point!(store::_RTRMCStorage, U::Matrix{Float64})
    if store.U !== U && !isequal(store.U, U)
        store.U = copy(U)
        W, achol, col_indices = _compute_lsqfit(U, store.problem, store.Chat_sqrt)
        store.W = W
        store.achol = achol
        store.col_indices = col_indices
        store.UW = _compute_indexed_product(U, W, store.problem["i"], store.problem["j"])
        store.RU = nothing
        store.sqlaWWt = nothing
        return true
    end
    return false
end

function (store::_RTRMCStorage)(::Val{:Cost}, M, U::Matrix{Float64})
    _update_point!(store, U)
    lambda = store.problem["lambda"]
    k_vec = store.problem["k"]
    diff = store.UW .- k_vec
    term1 = 0.5 * sum(store.C .* diff .^ 2)
    term2 = 0.5 * lambda^2 * sum(store.W .^ 2)
    term3 = -0.5 * lambda^2 * sum(store.UW .^ 2)
    return (term1 + term2 + term3) / store.problem["nnz"]
end

function (store::_RTRMCStorage)(::Val{:Gradient}, M, U::Matrix{Float64})
    _update_point!(store, U)
    if store.sqlaWWt === nothing
        lambda = store.problem["lambda"]
        X = store.problem["k"]; Chat = store.problem["Chat"]
        store.sqlaWWt = lambda^2 .* (store.W * store.W')
        store.RU = Chat .* (store.UW .- X) .- lambda^2 .* X
    end
    i = store.problem["i"]; j = store.problem["j"]
    m = store.problem["m"]; n = store.problem["n"]
    grad = sparse(i, j, store.RU, m, n) * store.W' .+ U * store.sqlaWWt
    return grad ./ store.problem["nnz"]
end

function (store::_RTRMCStorage)(::Val{:Hessian}, M, U::Matrix{Float64}, H::Matrix{Float64})
    _update_point!(store, U)
    if store.RU === nothing
        store(Val(:Gradient), M, U)
    end
    dW = _compute_hessian(U, H, store.W, store.achol, store.col_indices,
                          store.problem, store.Chat_sqrt)
    UdW = _compute_indexed_product(U, dW, store.problem["i"], store.problem["j"])
    HW = _compute_indexed_product(H, store.W, store.problem["i"], store.problem["j"])
    lambda = store.problem["lambda"]; Chat = store.problem["Chat"]
    i = store.problem["i"]; j = store.problem["j"]
    m = store.problem["m"]; n = store.problem["n"]
    hess = sparse(i, j, Chat .* (HW .+ UdW), m, n) * store.W'
    hess = hess .- U * (U' * hess)
    hess = hess .+ sparse(i, j, store.RU, m, n) * dW'
    hess = hess .+ H * store.sqlaWWt
    hess = hess .+ U * (lambda^2 * (store.W * dW'))
    return hess ./ store.problem["nnz"]
end

function impute!(data::AbstractMatrix{Union{T,Missing}}, meth::RTRMC; dims=nothing) where {T<:Real}
    m, n = size(data)
    mask = .!ismissing.(data)
    i, j, _ = findnz(sparse(mask))
    k = [Float64(data[ii, jj]) for (ii, jj) in zip(i, j)]
    data_sparse = sparse(i, j, k, m, n)

    problem = Dict("m" => m, "n" => n, "lambda" => meth.lambda, "r" => meth.r,
                   "mask" => mask, "i" => i, "j" => j, "k" => k,
                   "nnz" => length(k), "data_sparse" => data_sparse)
    C = ones(length(k))
    problem["Chat"] = C .^ 2 .- meth.lambda^2
    problem["C"] = C

    store = _RTRMCStorage(problem)
    M = Manifolds.Grassmann(m, meth.r)
    cost(M, U) = store(Val(:Cost), M, U)
    gradient!(M, U) = store(Val(:Gradient), M, U)
    hessian!(M, U, H) = store(Val(:Hessian), M, U, H)

    if meth.U0 !== nothing
        size(meth.U0) == (m, meth.r) || throw(ArgumentError("U0 must be $(m)×$(meth.r)"))
        M_i = Matrix(qr(meth.U0).Q)[:, 1:meth.r]
    else
        M_i = rand(M)
    end

    solv = Manopt.trust_regions(M, cost, gradient!, hessian!, M_i;
        stopping_criterion=Manopt.StopAfterIteration(meth.maxiter) |
                           Manopt.StopWhenGradientNormLess(meth.tol),
        return_objective=true)

    U = Manopt.get_solver_result(solv)
    recons = U * store.W
    for idx in CartesianIndices(data)
        ismissing(data[idx]) && (data[idx] = recons[idx])
    end
    return data
end

impute!(data::AbstractMatrix{Missing}, meth::RTRMC; kwargs...) = data

function impute(data::AbstractMatrix{Union{T,Missing}}, meth::RTRMC; kwargs...) where {T<:Real}
    return impute!(copy(data), meth; kwargs...)
end
