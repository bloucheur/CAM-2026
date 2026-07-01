const FR_DATEFMT = dateformat"yyyymmdd HH:MM"

function _empty_buffer()
    return (String[], DateTime[], Union{Missing,Float64}[],
            Union{Missing,Float64}[], Union{Missing,Float64}[])
end

function ingest_meteofrance(; data_csv, meta_csv, out_dir,
                            temperature_col="temperature", chunk_size=2_000_000, verbose=true)
    mkpath(out_dir)
    for e in readdir(out_dir; join=true)
        isdir(e) && startswith(basename(e), "year=") && rm(e; recursive=true)
    end

    meta = CSV.read(meta_csv, DataFrame)
    unique!(meta, :id)
    stations = DataFrame(id=string.(meta.id),
                         lat=Float64.(meta.lat),
                         lon=Float64.(meta.lon),
                         elevation=Float64.(coalesce.(meta.height_sta, 0.0)))
    Arrow.write(joinpath(out_dir, "stations.arrow"), stations)

    bufs = Dict{Int,typeof(_empty_buffer())}()
    fragn = Dict{Int,Int}()
    function flush_year!(y)
        haskey(bufs, y) || return
        sid, ts, t, td, hu = bufs[y]
        isempty(sid) && return
        fragn[y] = get(fragn, y, 0) + 1
        ydir = joinpath(out_dir, "year=$y"); mkpath(ydir)
        df = DataFrame(station_id=sid, timestamp=ts, t=t, td=td, hu=hu)
        Arrow.write(joinpath(ydir, "frag_$(lpad(fragn[y], 6, '0')).arrow"), df)
        bufs[y] = _empty_buffer()
    end

    rows = 0
    types = Dict(:station_id => String, :timestamp => String, :td => Float64,
                 Symbol(temperature_col) => Float64, :hu => Float64)
    for row in CSV.Rows(data_csv; types=types, reusebuffer=true,
                        missingstring=["", "NA", "NaN"])
        ts = DateTime(row.timestamp, FR_DATEFMT)
        y = year(ts)
        b = get!(bufs, y, _empty_buffer())
        push!(b[1], row.station_id); push!(b[2], ts)
        push!(b[3], getproperty(row, Symbol(temperature_col)))
        push!(b[4], row.td); push!(b[5], row.hu)
        rows += 1
        length(b[1]) >= chunk_size && flush_year!(y)
    end
    for y in collect(keys(bufs))
        flush_year!(y)
    end

    _consolidate!(out_dir)
    verbose && println("ingested $rows rows -> $out_dir")
    return out_dir
end

function _consolidate!(out_dir)
    for ydir in readdir(out_dir; join=true)
        (isdir(ydir) && startswith(basename(ydir), "year=")) || continue
        frags = filter(f -> endswith(f, ".arrow") && basename(f) != "data.arrow",
                       readdir(ydir; join=true))
        isempty(frags) && continue
        df = reduce(vcat, (DataFrame(Arrow.Table(f)) for f in frags))
        sort!(df, [:timestamp, :station_id])
        Arrow.write(joinpath(ydir, "data.arrow"), df)
        foreach(rm, frags)
    end
end

function load_matrix(out_dir, start::DateTime, stop::DateTime; variable::Symbol=:t)
    stations = DataFrame(Arrow.Table(joinpath(out_dir, "stations.arrow")))
    parts = DataFrame[]
    for y in year(start):year(stop)
        f = joinpath(out_dir, "year=$y", "data.arrow")
        isfile(f) || continue
        t = DataFrame(Arrow.Table(f))
        push!(parts, t[(t.timestamp .>= start) .& (t.timestamp .<= stop), :])
    end
    isempty(parts) && error("no data in [$start, $stop]")
    df = reduce(vcat, parts)

    times = sort!(unique(df.timestamp))
    ids = String.(stations.id)
    tindex = Dict(t => k for (k, t) in enumerate(times))
    sindex = Dict(s => k for (k, s) in enumerate(ids))
    M = Matrix{Union{Missing,Float64}}(missing, length(ids), length(times))
    col = getproperty(df, variable)
    sid = String.(df.station_id); ts = df.timestamp
    @inbounds for r in 1:nrow(df)
        si = get(sindex, sid[r], 0); si == 0 && continue
        v = col[r]
        ismissing(v) || (M[si, tindex[ts[r]]] = Float64(v))
    end
    return (M=M, lat=Float64.(stations.lat), lon=Float64.(stations.lon),
            elev=Float64.(stations.elevation), timestamps=times, ids=ids)
end
