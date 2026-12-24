@deprecate Base.convert(::Type{Matrix{T}}, output::SamplingOutput) where {T} from_samples(
    Matrix{T}, output
) false
@deprecate Base.convert(::Type{Vector{T}}, output::SamplingOutput) where {T} from_samples(
    Vector{T}, output
) false
function Base.convert(::Type{C}, output::SamplingOutput) where {C<:AbstractChains}
    output isa C && return output
    Base.depwarn(
        "`convert(C, output::SamplingOutput)` is deprecated, use `from_samples(C, output)` instead.",
        :convert,
    )
    return from_samples(C, output)
end
