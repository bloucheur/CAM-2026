include(joinpath(@__DIR__, "..", "src", "MeteoFrance.jl"))

const DATASETS = "" # Fill path to datasets
const OUT = abspath(joinpath(@__DIR__, "..", "data", "processed", "meteofrance"))

ingest_meteofrance(;
    data_csv=joinpath(DATASETS, "meteofrance_nw_data.csv"),
    meta_csv=joinpath(DATASETS, "meteofrance_nw_metadata.csv"),
    out_dir=OUT,
    temperature_col="temperature",
)
