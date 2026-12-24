"""
    SamplingOutput(samples; iterations=1:size(samples, 1), sampling_stats, sampler_states, tag=Nothing)

Store a matrix of draws, rows as iterations and columns as chains, with each chain's
statistics and saved state.

# Converting to a chain package

Use `AbstractMCMC.from_samples(C, samplingoutput)` for an output in hand, or
`sample(...; chain_type=C)` when sampling:

```julia
using MCMCChains
AbstractMCMC.from_samples(MCMCChains.Chains2, samplingoutput)  # or chain_type=MCMCChains.Chains2
AbstractMCMC.from_samples(MCMCChains.Chains, samplingoutput)
# classic Chains; or chain_type=MCMCChains.Chains

using ArviZ
AbstractMCMC.from_samples(ArviZ.InferenceData, samplingoutput)  # or chain_type=ArviZ.InferenceData

using FlexiChains, AbstractPPL
AbstractMCMC.from_samples(FlexiChains.FlexiChain{AbstractPPL.VarName}, samplingoutput)
# or chain_type=FlexiChains.FlexiChain{AbstractPPL.VarName}
```

`Chains2` works for any sampler and keeps iterations, timings and states. Other packages may
convert only a subset of draw types; see their documentation. AbstractMCMC's own `sample`
converts only `AbstractChains` and `Matrix` types; other chain types are handled by packages
extending AbstractMCMC.

# Layout

Each entry holds a draw, including any recorded sampler statistics. The entry type is
parametric: for example, a sampler can use a `NamedTuple` or its own type for parameters and
statistics. `iterations` records the iteration indices before thinning.
Iteration labels may be a vector; they are shared and must remain strictly increasing.
Two-index selections wrap a sample view in `SamplingOutput` unless both are scalars.
Selectors may be integers, ranges, integer vectors, Boolean masks, or `:`. Reversed or
repeated draws throw an `ArgumentError`; chains may be reordered or repeated.
Selected statistics and states describe the original runs.
`sampling_stats` contains one `SamplingStats` or `missing` per chain, and `sampler_states`
contains one saved state or `missing` per chain. Both default to `missing`; sampler states
are retained only when sampling with `save_state=true`.
`from_samples(Matrix{T}, output)` returns the draws as `T`; `from_samples(Vector{T}, output)`
concatenates them chain after chain.

# For package authors

Define `from_samples(C, output::SamplingOutput[, model])` to keep metadata in your format,
including the two-argument method used by `sample`;
specialize `Base.show(io::IO, ::MIME"text/plain", ::SamplingOutput{<:MyDraw})` for display.
`tag` is a type stored only as the last type parameter, so a package owning `tag` can add
methods for outputs carrying it. Indexing, `chainscat` and `SamplingOutput(samples, source)`
keep the tag. Spell the type of outputs carrying `MyTag`, for dispatch or `chain_type`, with
the field bounds, since `SamplingOutput{<:Any,<:Any,<:Any,<:Any,<:Any,MyTag}` is no subtype of
`SamplingOutput`:

```julia
SamplingOutput{T,I,S,L,A,MyTag} where {
    T,I<:AbstractVector{<:Integer},S<:Union{SamplingStats,Missing},L,A<:AbstractMatrix{T}
}
```
"""
struct SamplingOutput{
    T,
    I<:AbstractVector{<:Integer},
    S<:Union{SamplingStats,Missing},
    L,
    A<:AbstractMatrix{T},
    Tag,
} <: AbstractChains
    samples::A
    iterations::I
    sampling_stats::Vector{S}
    sampler_states::Vector{L}

    function SamplingOutput(
        samples::A,
        ::Type{Tag};
        iterations::I=1:size(samples, 1),
        sampling_stats::Vector{S}=fill(missing, size(samples, 2)),
        sampler_states::Vector{L}=fill(missing, size(samples, 2)),
    ) where {
        T,
        I<:AbstractVector{<:Integer},
        S<:Union{SamplingStats,Missing},
        L,
        A<:AbstractMatrix{T},
        Tag,
    }
        Base.require_one_based_indexing(samples, iterations)
        length(iterations) == size(samples, 1) ||
            throw(DimensionMismatch("one iteration index is required per sample row"))
        increasing = if iterations isa AbstractRange
            isempty(iterations) || Base.step(iterations) > 0
        else
            issorted(iterations; lt=(<=))
        end
        increasing || throw(ArgumentError("iteration indices must increase"))
        length(sampling_stats) == length(sampler_states) == size(samples, 2) || throw(
            DimensionMismatch(
                "one sampling-statistics and sampler-state entry is required per chain"
            ),
        )
        return new{T,I,S,L,A,Tag}(samples, iterations, sampling_stats, sampler_states)
    end
end

# Internal callers pass the tag positionally: a type-valued keyword is inferred as `DataType`.
function SamplingOutput(samples::AbstractMatrix; tag::Type=Nothing, kwargs...)
    return SamplingOutput(samples, tag; kwargs...)
end

function _tag(
    ::Type{
        <:SamplingOutput{
            T,I,S,L,A,Tag
        } where {
            T,
            I<:AbstractVector{<:Integer},
            S<:Union{SamplingStats,Missing},
            L,
            A<:AbstractMatrix{T},
        },
    },
) where {Tag}
    return Tag
end
_tag(::Type{<:SamplingOutput}) = Nothing
_tag(output::SamplingOutput) = _tag(typeof(output))

"""
    SamplingOutput(samples, source::SamplingOutput; kwargs...)

Build an output of `samples` computed from `source`'s draws, such as predictions, keeping
`source`'s `iterations` and tag. `sampling_stats` and `sampler_states` default to `missing`:
they describe the run that produced `source`. Keywords are as for the main constructor.
"""
function SamplingOutput(
    samples::AbstractMatrix,
    source::SamplingOutput;
    iterations=source.iterations,
    tag=_tag(source),
    kwargs...,
)
    return SamplingOutput(samples, tag; iterations, kwargs...)
end

Base.size(chain::SamplingOutput, args...) = size(chain.samples, args...)
Base.getindex(chain::SamplingOutput, args...) = getindex(chain.samples, args...)
function Base.getindex(output::SamplingOutput, row::Integer, column::Integer)
    return output.samples[row, column]
end
function Base.getindex(
    output::SamplingOutput,
    rows::Union{Colon,Integer,AbstractVector{<:Integer}},
    columns::Union{Colon,Integer,AbstractVector{<:Integer}},
)
    indices = Base.to_indices(output.samples, (rows, columns))
    checkbounds(output.samples, indices...)
    rows, columns = indices
    rows = rows isa Integer ? (rows:rows) : copy(rows)
    columns = columns isa Integer ? (columns:columns) : copy(columns)
    return SamplingOutput(
        view(output.samples, rows, columns),
        output;
        iterations=output.iterations[rows],
        sampling_stats=output.sampling_stats[columns],
        sampler_states=output.sampler_states[columns],
    )
end
Base.firstindex(chain::SamplingOutput, args...) = firstindex(chain.samples, args...)
Base.lastindex(chain::SamplingOutput, args...) = lastindex(chain.samples, args...)

function Base.show(io::IO, ::MIME"text/plain", output::SamplingOutput)
    n, m = size(output)
    times = [round(s.duration; sigdigits=3) for s in skipmissing(output.sampling_stats)]
    timing = isempty(times) ? missing : (min=minimum(times), max=maximum(times))
    chains = m == 1 ? "chain" : "chains"
    tag = _tag(output) === Nothing ? "" : " ($(_tag(output)))"
    println(io, "SamplingOutput$tag: $m $chains, $n draws each")
    discard_initial = isempty(output.iterations) ? missing : first(output.iterations) - 1
    thinning = if output.iterations isa AbstractRange
        Base.step(output.iterations)
    elseif length(output.iterations) > 1
        deltas = diff(output.iterations)
        all(==(first(deltas)), deltas) ? first(deltas) : missing
    else
        missing
    end
    println(io, "  Total draws:    $(n * m) ", (; discard_initial, thinning))
    println(io, "  Time/chain (s): ", timing)
    println(io)
    return printstyled(
        io,
        "For MCMC diagnostics and plotting, use FlexiChains, MCMCChains, or ArviZ;\n" *
        "see `?SamplingOutput` for conversions.";
        color=:light_black,
    )
end

function _bundle_samples(
    samples::AbstractVecOrMat,
    ::AbstractModel,
    ::AbstractSampler,
    state,
    ::Type{C};
    save_state=false,
    stats=missing,
    discard_initial=0,
    thinning=1,
    kwargs...,
) where {C<:SamplingOutput}
    samples = samples isa Array ? samples : collect(samples)
    samples = samples isa Vector ? reshape(samples, :, 1) : samples
    return from_samples(
        C,
        samples;
        iterations=range(discard_initial + 1; step=thinning, length=size(samples, 1)),
        sampling_stats=fill(stats, size(samples, 2)),
        sampler_states=fill(save_state ? state : missing, size(samples, 2)),
    )
end

chainsstack(chains::AbstractVector{<:SamplingOutput}) = chainscat(chains...)

function chainscat(chain::SamplingOutput, chains::SamplingOutput...)
    all(c -> c.iterations == chain.iterations, chains) ||
        throw(ArgumentError("chains must have matching iteration indices"))
    all(c -> _tag(c) === _tag(chain), chains) ||
        throw(ArgumentError("chains must have matching tags"))
    all_chains = (chain, chains...)
    return SamplingOutput(
        hcat(map(c -> c.samples, all_chains)...),
        chain;
        sampling_stats=vcat(map(c -> c.sampling_stats, all_chains)...),
        sampler_states=vcat(map(c -> c.sampler_states, all_chains)...),
    )
end

function to_samples(::Type{T}, chain::SamplingOutput) where {T}
    return convert(Matrix{T}, chain.samples)
end

function from_samples(::Type{M}, output::SamplingOutput) where {M<:Matrix}
    return convert(M, output.samples)
end
function from_samples(::Type{Vector{T}}, output::SamplingOutput) where {T}
    if size(output, 2) > 1
        @info "Flattened multiple chains into one vector, chain after chain; " *
            "use `Matrix{$T}` to keep them separate"
    end
    return vec(to_samples(T, output))
end

function from_samples(::Type{C}, output::SamplingOutput) where {C}
    output isa C && return output
    C <: SamplingOutput || return from_samples(C, convert(Matrix, output.samples))
    (; iterations, sampling_stats, sampler_states) = output
    return from_samples(C, output.samples; iterations, sampling_stats, sampler_states)
end

function from_samples(::Type{C}, output::SamplingOutput, model) where {C}
    return from_samples(C, output)
end

function from_samples(::Type{C}, samples::AbstractMatrix; kw...) where {C<:SamplingOutput}
    chain = SamplingOutput(samples, _tag(C); kw...)
    chain isa C || throw(ArgumentError("samples and metadata cannot construct $C"))
    return chain
end
function from_samples(
    ::Type{C}, samples::AbstractMatrix; kw...
) where {T,C<:SamplingOutput{T}}
    chain = SamplingOutput(convert(AbstractMatrix{T}, samples), _tag(C); kw...)
    chain isa C || throw(ArgumentError("samples and metadata cannot construct $C"))
    return chain
end
