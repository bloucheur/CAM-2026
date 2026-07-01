abstract type Imputor end

trycopy(data) = try
    copy(data)
catch
    deepcopy(data)
end

_disallowmissing(x) = convert(Array{nonmissingtype(eltype(x))}, x)

impute(data, meth::Imputor; kwargs...) = impute!(trycopy(data), meth; kwargs...)

impute!(data::AbstractArray, meth::Imputor; kwargs...) = _disallowmissing(data)

impute!(data::AbstractArray{Missing}, meth::Imputor; kwargs...) = data
