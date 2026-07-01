function haversine_km(lat1, lon1, lat2, lon2)
    R = 6371.0
    φ1 = deg2rad(lat1); φ2 = deg2rad(lat2)
    Δφ = deg2rad(lat2 - lat1); Δλ = deg2rad(lon2 - lon1)
    a = sin(Δφ / 2)^2 + cos(φ1) * cos(φ2) * sin(Δλ / 2)^2
    return 2R * asin(min(1.0, sqrt(a)))
end

function _normalized_laplacian(W)
    n = size(W, 1)
    d = vec(sum(W, dims=2))
    dis = [x > 0 ? 1.0 / sqrt(x) : 0.0 for x in d]
    return sparse(1.0I, n, n) - sparse(Diagonal(dis) * W * Diagonal(dis))
end

function spatial_laplacian(lat, lon, elev; k=5, p=2.0, alt_scale=0.01)
    m = length(lat)
    W = zeros(m, m)
    for a in 1:m
        d = [haversine_km(lat[a], lon[a], lat[b], lon[b]) + alt_scale * abs(elev[a] - elev[b]) for b in 1:m]
        d[a] = Inf
        for b in partialsortperm(d, 1:min(k, m - 1))
            W[a, b] = 1.0 / (d[b] + 1e-6)^p
        end
    end
    return _normalized_laplacian(max.(W, W'))
end

function path_laplacian(n; bandwidth=1)
    A = spzeros(n, n)
    for i in 1:n, dd in 1:bandwidth
        j = i + dd
        if j <= n
            A[i, j] = 1.0
            A[j, i] = 1.0
        end
    end
    return _normalized_laplacian(A)
end

function svd_init(M::AbstractMatrix, r::Int)
    X = [ismissing(x) ? 0.0 : Float64(x) for x in M]
    U, _, _ = svd(X)
    return Matrix(U[:, 1:r])
end
