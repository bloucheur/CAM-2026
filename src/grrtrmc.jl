struct GRRTRMC <: Imputor
    r::Int
    lambda::Float64
    lambda_u::Float64
    lambda_w::Float64
    laplacian_u::Union{AbstractMatrix{Float64},Nothing}
    laplacian_w::Union{AbstractMatrix{Float64},Nothing}
    maxiter::Int
    tol::Float64
    cg_tol::Float64
    cg_maxiter::Int
    verbose::Bool
    U0::Union{Matrix{Float64},Nothing}
end

function GRRTRMC(; r=3, lambda=0.01, lambda_u=0.0, lambda_w=0.0,
                 laplacian_u=nothing, laplacian_w=nothing,
                 maxiter=1000, tol=1e-6, cg_tol=1e-10, cg_maxiter=200,
                 verbose=false, U0=nothing)
    return GRRTRMC(r, lambda, lambda_u, lambda_w, laplacian_u, laplacian_w,
                   maxiter, tol, cg_tol, cg_maxiter, verbose, U0)
end

function _gr_build_achol(U::Matrix{Float64}, problem::Dict, Chat_sqrt::SparseMatrixCSC{Float64,Int64})
    n = problem["n"]; r = problem["r"]; lambda = problem["lambda"]
    col_indices = [findnz(problem["data_sparse"][:, c])[1] for c in 1:n]
    achol = Vector{Matrix{Float64}}(undef, n)
    lambda_sq = lambda^2
    @inbounds for c in 1:n
        kc = col_indices[c]
        if isempty(kc)
            achol[c] = sqrt(lambda_sq) * Matrix{Float64}(I, r, r)
            continue
        end
        scaledUi = Chat_sqrt[kc, c] .* U[kc, :]
        AtAi = scaledUi' * scaledUi
        AtAi[diagind(AtAi)] .+= lambda_sq
        achol[c] = Matrix(cholesky!(Hermitian(AtAi)).U)
    end
    return achol, col_indices
end

function _gr_blocksolve(achol::Vector{Matrix{Float64}}, R::AbstractMatrix{Float64})
    X = similar(R)
    @inbounds for c in axes(R, 2)
        AC = achol[c]
        X[:, c] = AC \ (AC' \ R[:, c])
    end
    return X
end

function _gr_apply_A(W::AbstractMatrix{Float64}, U::Matrix{Float64}, problem::Dict,
                     lambda_w::Float64, Lw)
    i = problem["i"]; j = problem["j"]; m = problem["m"]; n = problem["n"]
    lambda = problem["lambda"]; Chat = problem["Chat"]
    UW = _compute_indexed_product(U, W isa Matrix ? W : Matrix(W), i, j)
    AW = U' * sparse(i, j, Chat .* UW, m, n) .+ (lambda^2) .* W
    if lambda_w != 0 && Lw !== nothing
        AW = AW .+ lambda_w .* (W * Lw)
    end
    return AW
end

function _gr_pcg(applyA, applyMinv, B::AbstractMatrix{Float64};
                 x0=nothing, tol::Float64=1e-10, maxiter::Int=200)
    x = x0 === nothing ? zero(B) : copy(x0)
    res = B .- applyA(x)
    bnorm = sqrt(sum(abs2, B))
    bnorm == 0 && return x, 0
    z = applyMinv(res)
    p = copy(z)
    rz = sum(res .* z)
    @inbounds for it in 1:maxiter
        Ap = applyA(p)
        alpha = rz / sum(p .* Ap)
        x .+= alpha .* p
        res .-= alpha .* Ap
        if sqrt(sum(abs2, res)) <= tol * bnorm
            return x, it
        end
        z = applyMinv(res)
        rznew = sum(res .* z)
        beta = rznew / rz
        p .= z .+ beta .* p
        rz = rznew
    end
    return x, maxiter
end

function _gr_compute_lsqfit(U::Matrix{Float64}, problem::Dict,
                            Chat_sqrt::SparseMatrixCSC{Float64,Int64},
                            lambda_w::Float64, Lw, W0; cg_tol::Float64, cg_maxiter::Int)
    m = problem["m"]; n = problem["n"]
    i = problem["i"]; j = problem["j"]; k = problem["k"]; C = problem["C"]
    achol, col_indices = _gr_build_achol(U, problem, Chat_sqrt)
    rhs = U' * sparse(i, j, C .^ 2 .* k, m, n)
    if lambda_w == 0 || Lw === nothing
        return _gr_blocksolve(achol, rhs), achol, col_indices
    end
    applyA(X) = _gr_apply_A(X, U, problem, lambda_w, Lw)
    applyMinv(R) = _gr_blocksolve(achol, R)
    x0 = (W0 !== nothing && size(W0) == size(rhs)) ? W0 : _gr_blocksolve(achol, rhs)
    W, _ = _gr_pcg(applyA, applyMinv, rhs; x0=x0, tol=cg_tol, maxiter=cg_maxiter)
    return W, achol, col_indices
end

function _gr_compute_hessian_dW(U::Matrix{Float64}, H::Matrix{Float64}, W::Matrix{Float64},
                                achol::Vector{Matrix{Float64}}, problem::Dict,
                                lambda_w::Float64, Lw; cg_tol::Float64, cg_maxiter::Int)
    m = problem["m"]; n = problem["n"]
    i = problem["i"]; j = problem["j"]; k = problem["k"]
    lambda = problem["lambda"]; Chat = problem["Chat"]
    UW = _compute_indexed_product(U, W, i, j)
    RU = Chat .* (UW .- k) .- lambda^2 .* k
    HW = _compute_indexed_product(H, W, i, j)
    Qg = H' * sparse(i, j, RU, m, n) .+ U' * sparse(i, j, Chat .* HW, m, n)
    if lambda_w == 0 || Lw === nothing
        return -_gr_blocksolve(achol, Qg)
    end
    applyA(X) = _gr_apply_A(X, U, problem, lambda_w, Lw)
    applyMinv(R) = _gr_blocksolve(achol, R)
    rhs = -Qg
    dW, _ = _gr_pcg(applyA, applyMinv, rhs; x0=_gr_blocksolve(achol, rhs),
                    tol=cg_tol, maxiter=cg_maxiter)
    return dW
end

mutable struct _GRRTRMCStorage{T,V}
    problem::Dict
    lambda_u::Float64
    lambda_w::Float64
    Lu::Union{AbstractMatrix{Float64},Nothing}
    Lw::Union{AbstractMatrix{Float64},Nothing}
    cg_tol::Float64
    cg_maxiter::Int
    U::T
    W::Union{T,Nothing}
    UW::Union{V,Nothing}
    RU::Union{V,Nothing}
    achol::Union{Vector{Matrix{Float64}},Nothing}
    col_indices::Union{Vector{Vector{Int64}},Nothing}
    Chat_sqrt::SparseMatrixCSC{Float64,Int64}
    C::V
end

function _GRRTRMCStorage(problem::Dict, meth::GRRTRMC)
    m = problem["m"]; r = problem["r"]
    i = problem["i"]; j = problem["j"]; Chat = problem["Chat"]
    C = ones(length(problem["k"]))
    Chat_sqrt = sparse(i, j, sqrt.(Chat))
    return _GRRTRMCStorage(problem, meth.lambda_u, meth.lambda_w, meth.laplacian_u,
                           meth.laplacian_w, meth.cg_tol, meth.cg_maxiter,
                           zeros(m, r), nothing, nothing, nothing, nothing, nothing,
                           Chat_sqrt, C)
end

function _update_point!(store::_GRRTRMCStorage, U::Matrix{Float64})
    if store.U !== U && !isequal(store.U, U)
        W, achol, col_indices = _gr_compute_lsqfit(U, store.problem, store.Chat_sqrt,
            store.lambda_w, store.Lw, store.W; cg_tol=store.cg_tol, cg_maxiter=store.cg_maxiter)
        store.U = copy(U)
        store.W = W
        store.achol = achol
        store.col_indices = col_indices
        store.UW = _compute_indexed_product(U, W, store.problem["i"], store.problem["j"])
        store.RU = nothing
        return true
    end
    return false
end

function (store::_GRRTRMCStorage)(::Val{:Cost}, M, U::Matrix{Float64})
    _update_point!(store, U)
    lambda = store.problem["lambda"]
    k_vec = store.problem["k"]
    W = store.W
    diff = store.UW .- k_vec
    val = 0.5 * sum(store.C .* diff .^ 2)
    val += 0.5 * lambda^2 * sum(W .^ 2)
    val -= 0.5 * lambda^2 * sum(store.UW .^ 2)
    if store.lambda_u != 0 && store.Lu !== nothing
        val += 0.5 * store.lambda_u * sum((store.Lu * U) .* U)
    end
    if store.lambda_w != 0 && store.Lw !== nothing
        val += 0.5 * store.lambda_w * sum((W * store.Lw) .* W)
    end
    return val / store.problem["nnz"]
end

function (store::_GRRTRMCStorage)(::Val{:Gradient}, M, U::Matrix{Float64})
    _update_point!(store, U)
    lambda = store.problem["lambda"]
    X = store.problem["k"]; Chat = store.problem["Chat"]
    if store.RU === nothing
        store.RU = Chat .* (store.UW .- X) .- lambda^2 .* X
    end
    i = store.problem["i"]; j = store.problem["j"]
    m = store.problem["m"]; n = store.problem["n"]
    G = sparse(i, j, store.RU, m, n) * store.W'
    if store.lambda_u != 0 && store.Lu !== nothing
        G = G .+ store.lambda_u .* (store.Lu * U)
    end
    grad = G .- U * (U' * G)
    return grad ./ store.problem["nnz"]
end

function (store::_GRRTRMCStorage)(::Val{:Hessian}, M, U::Matrix{Float64}, H::Matrix{Float64})
    _update_point!(store, U)
    if store.RU === nothing
        store(Val(:Gradient), M, U)
    end
    dW = _gr_compute_hessian_dW(U, H, store.W, store.achol, store.problem,
        store.lambda_w, store.Lw; cg_tol=store.cg_tol, cg_maxiter=store.cg_maxiter)
    UdW = _compute_indexed_product(U, dW, store.problem["i"], store.problem["j"])
    HW = _compute_indexed_product(H, store.W, store.problem["i"], store.problem["j"])
    Chat = store.problem["Chat"]
    i = store.problem["i"]; j = store.problem["j"]
    m = store.problem["m"]; n = store.problem["n"]
    W = store.W
    inner = sparse(i, j, Chat .* (HW .+ UdW), m, n) * W' .+
            sparse(i, j, store.RU, m, n) * dW'
    if store.lambda_u != 0 && store.Lu !== nothing
        inner = inner .+ store.lambda_u .* (store.Lu * H)
    end
    hess = inner .- U * (U' * inner)
    GU = sparse(i, j, store.RU, m, n) * W'
    if store.lambda_u != 0 && store.Lu !== nothing
        GU = GU .+ store.lambda_u .* (store.Lu * U)
    end
    hess = hess .- H * (U' * GU)
    return hess ./ store.problem["nnz"]
end

function impute!(data::AbstractMatrix{Union{T,Missing}}, meth::GRRTRMC; dims=nothing) where {T<:Real}
    m, n = size(data)
    mask = .!ismissing.(data)
    i, j, _ = findnz(sparse(mask))
    k = [Float64(data[ii, jj]) for (ii, jj) in zip(i, j)]
    data_sparse = sparse(i, j, k, m, n)

    if meth.laplacian_u !== nothing
        size(meth.laplacian_u) == (m, m) || throw(ArgumentError("laplacian_u must be $(m)×$(m)"))
    end
    if meth.laplacian_w !== nothing
        size(meth.laplacian_w) == (n, n) || throw(ArgumentError("laplacian_w must be $(n)×$(n)"))
    end

    problem = Dict("m" => m, "n" => n, "lambda" => meth.lambda, "r" => meth.r,
                   "mask" => mask, "i" => i, "j" => j, "k" => k,
                   "nnz" => length(k), "data_sparse" => data_sparse)
    C = ones(length(k))
    problem["Chat"] = C .^ 2 .- meth.lambda^2
    problem["C"] = C

    store = _GRRTRMCStorage(problem, meth)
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

impute!(data::AbstractMatrix{Missing}, meth::GRRTRMC; kwargs...) = data

function impute(data::AbstractMatrix{Union{T,Missing}}, meth::GRRTRMC; kwargs...) where {T<:Real}
    return impute!(copy(data), meth; kwargs...)
end
