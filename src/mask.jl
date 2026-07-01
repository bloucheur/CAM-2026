function block_mask(M; n_blocks=30, min_len=60, max_len=160, seed=43)
    rng = MersenneTwister(seed)
    m, n = size(M)
    mask = falses(m, n)
    obs = .!ismissing.(M)
    rows = [i for i in 1:m if count(@view obs[i, :]) > max_len + 2]
    isempty(rows) && return mask
    for _ in 1:n_blocks
        i = rand(rng, rows)
        len = rand(rng, min_len:max_len)
        start = rand(rng, 1:(n - len))
        for t in start:(start + len - 1)
            obs[i, t] && (mask[i, t] = true)
        end
    end
    return mask
end

function spread_mask(M; frac=0.1, seed=44)
    rng = MersenneTwister(seed)
    obs = findall(.!ismissing.(M))
    mask = falses(size(M))
    k = round(Int, frac * length(obs))
    for idx in obs[randperm(rng, length(obs))[1:k]]
        mask[idx] = true
    end
    return mask
end

function holed(M, mask)
    H = Matrix{Union{Missing,Float64}}(M)
    H[mask] .= missing
    return H
end

rmse(truth, est, mask) = sqrt(mean((Float64(truth[i]) - Float64(est[i]))^2 for i in findall(mask)))
mae(truth, est, mask) = mean(abs(Float64(truth[i]) - Float64(est[i])) for i in findall(mask))
