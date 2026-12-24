module SamplingOutputTests
using AbstractMCMC, Random, Test
using AbstractMCMC: bundle_samples, chainscat, chainsstack, from_samples, to_samples

struct Model <: AbstractMCMC.AbstractModel end
struct Sampler <: AbstractMCMC.AbstractSampler end
function AbstractMCMC.step(rng, ::Model, ::Sampler, state=0; kwargs...)
    return (x=rand(rng), iteration=state + 1), state + 1
end

struct ConvertedChain{C<:SamplingOutput} <: AbstractMCMC.AbstractChains
    chain::C
end
function AbstractMCMC.from_samples(::Type{ConvertedChain}, chain::SamplingOutput)
    return ConvertedChain(chain)
end
struct FromSamplesChain <: AbstractMCMC.AbstractChains end
AbstractMCMC.from_samples(::Type{FromSamplesChain}, ::Matrix) = FromSamplesChain()
struct UnconvertedChain <: AbstractMCMC.AbstractChains end
struct RoutedSampler <: AbstractMCMC.AbstractSampler end
AbstractMCMC.step(rng, ::Model, ::RoutedSampler, state...; kwargs...) = nothing, nothing
function AbstractMCMC.bundle_samples(
    samples, ::Model, ::RoutedSampler, state, ::Type{<:SamplingOutput}; kwargs...
)
    return SamplingOutput(fill(0, 1, 1))
end
struct Tag end

@testset "SamplingOutput" begin
    opts = (; discard_initial=2, thinning=3, save_state=true, progress=false)
    samples = reshape([(x=1,), (x=2,)], :, 1)
    chain = SamplingOutput(samples)
    @test chain[2, 1] == (x=2,)
    @test to_samples(eltype(samples), chain) === samples
    @test to_samples(NamedTuple, chain) isa Matrix{NamedTuple}
    @test to_samples(NamedTuple, chain) == samples
    @test to_samples(Float64, SamplingOutput(ones(Int, 1, 1))) isa Matrix{Float64}
    @test (@inferred from_samples(SamplingOutput, samples)).samples === samples
    @test from_samples(typeof(chain), to_samples(NamedTuple, chain)) isa typeof(chain)
    @test from_samples(typeof(chain), samples).samples === samples
    @test from_samples(SamplingOutput{Float64}, ones(Int, 1, 1)) isa SamplingOutput{Float64}
    many = [SamplingOutput(fill(i, 128, 1)) for i in 1:64]
    @test chainsstack(many).samples == repeat(reshape(1:64, 1, :), 128)
    @test (@allocated chainsstack(many)) < 4 * 128 * 64 * sizeof(Int)
    matrix = [(x=i, walker=j) for i in 1:3, j in 1:2]
    indexed = SamplingOutput(matrix)
    @test indexed[begin] == matrix[begin]
    @test indexed[end] == matrix[end]
    @test indexed[begin, end] == matrix[begin, end]
    @test indexed[end, begin] == matrix[end, begin]
    @test indexed[begin:end, begin:end].samples == matrix
    @test from_samples(Matrix{NamedTuple}, indexed)::Matrix{NamedTuple} == matrix
    flat = @test_logs (:info, r"chain after chain") from_samples(
        Vector{NamedTuple}, indexed
    )
    @test flat::Vector{NamedTuple} == vec(matrix)
    @test_logs from_samples(Vector{NamedTuple}, chain)
    @test from_samples(SamplingOutput, chain) === chain
    @test from_samples(AbstractMCMC.AbstractChains, chain) === chain
    @test from_samples(typeof(chain), chain) === chain
    @test from_samples(SamplingOutput, chain, Model()) === chain
    @test (@test_logs convert(typeof(chain), chain)) === chain
    @test (@test_deprecated r"from_samples" convert(Matrix{NamedTuple}, chain)) == samples
    @test (@test_deprecated r"from_samples" convert(Vector{NamedTuple}, chain)) ==
        vec(samples)
    @test (@test_deprecated r"from_samples" convert(ConvertedChain, chain)).chain === chain
    @test all(ismissing, chain.sampling_stats)
    @test all(ismissing, chain.sampler_states)
    plain = sprint(show, MIME"text/plain"(), chain)
    @test startswith(plain, "SamplingOutput: 1 chain, 2 draws each\n  Total draws:")
    @test endswith(
        plain,
        "For MCMC diagnostics and plotting, use FlexiChains, MCMCChains, or ArviZ;\n" *
        "see `?SamplingOutput` for conversions.",
    )
    @test occursin("Total draws:    2 (discard_initial = 0, thinning = 1)", plain)
    @test !occursin('\e', plain)
    @test occursin('\e', sprint(show, MIME"text/plain"(), chain; context=:color => true))
    @test_throws DimensionMismatch SamplingOutput(samples; iterations=1:3)
    @test_throws ArgumentError SamplingOutput(samples; iterations=2:-1:1)
    @test_throws DimensionMismatch SamplingOutput(
        samples; sampling_stats=[missing, missing]
    )
    @test_throws DimensionMismatch SamplingOutput(samples; sampler_states=[])
    @test_throws ArgumentError chainscat(chain, SamplingOutput(samples; iterations=2:3))
    output = sample(Xoshiro(1), Model(), Sampler(), 3; chain_type=SamplingOutput, opts...)
    converted = from_samples(SamplingOutput{NamedTuple}, output)
    converted = from_samples(ConvertedChain, converted).chain
    @test converted isa SamplingOutput{NamedTuple}
    @test converted.iterations == 3:3:9
    @test converted.sampler_states == [9]
    @test only(converted.sampling_stats).duration >= 0
    @test_throws ArgumentError from_samples(typeof(converted), converted.samples)
    @test sample(
        Model(), RoutedSampler(), 1; chain_type=ConvertedChain, progress=false
    ).chain.samples == fill(0, 1, 1)
    for chain_type in (Any, Vector{Any}, Vector{NamedTuple})
        raw = sample(Xoshiro(1), Model(), Sampler(), 3; chain_type, progress=false)
        @test raw isa Vector{<:NamedTuple}
        raw_chains = sample(
            Xoshiro(1), Model(), Sampler(), MCMCSerial(), 3, 2; chain_type, progress=false
        )
        @test raw_chains isa Vector{<:Vector{<:NamedTuple}}
        @test length.(raw_chains) == [3, 3]
    end
    @test_throws MethodError sample(
        Xoshiro(1), Model(), Sampler(), 3; chain_type=UnconvertedChain, opts...
    )
    @test sample(
        Xoshiro(1), Model(), Sampler(), 3; chain_type=FromSamplesChain, opts...
    ) isa FromSamplesChain
    @test from_samples(FromSamplesChain, output[1:2, :]) isa FromSamplesChain
    for draws in (matrix, view(matrix, :, :))
        chain = bundle_samples(draws, Model(), Sampler(), 9, SamplingOutput; opts...)
        @test chain.samples == matrix
        @test chain.iterations == 3:3:9
        @test chain.sampler_states == [9, 9]
        @test all(ismissing, chain.sampling_stats)
        draws === matrix && @test chain.samples === matrix
    end
    Tagged = SamplingOutput{
        T,I,S,L,A,Tag
    } where {
        T,
        I<:AbstractVector{<:Integer},
        S<:Union{AbstractMCMC.SamplingStats,Missing},
        L,
        A<:AbstractMatrix{T},
    }
    tagged = sample(Xoshiro(1), Model(), Sampler(), 3; chain_type=Tagged, opts...)
    @test tagged isa Tagged
    @test startswith(sprint(show, MIME"text/plain"(), tagged), "SamplingOutput ($Tag):")
    @test tagged[1:2, 1] isa Tagged
    @test chainscat(tagged, tagged) isa Tagged
    @test_throws ArgumentError chainscat(
        tagged, SamplingOutput(tagged.samples, tagged; tag=Nothing)
    )
    @test all(ismissing, SamplingOutput(fill(0, 3, 1), tagged).sampling_stats)
    @testset "sampling: $ensemble" for ensemble in (nothing, MCMCSerial(), MCMCThreads())
        args = ensemble === nothing ? (3,) : (ensemble, 3, 2)
        chain = sample(
            Xoshiro(1), Model(), Sampler(), args...; chain_type=SamplingOutput, opts...
        )
        for chain_type in (Matrix, Matrix{Any})
            draws = sample(Xoshiro(1), Model(), Sampler(), args...; chain_type, opts...)
            @test draws::chain_type == chain.samples
        end
        @test size(chain) == (3, ensemble === nothing ? 1 : 2)
        @test chain.iterations == 3:3:9
        @test all(==(9), chain.sampler_states)
        @test all(s -> s.duration >= 0, chain.sampling_stats)
        @test all(c -> getproperty.(c, :iteration) == 3:3:9, eachcol(chain.samples))
        selected = chain[[1, 3], end]
        @test selected.samples == chain.samples[[1, 3], end:end]
        @test selected.iterations == [3, 9]
        @test selected.sampling_stats == chain.sampling_stats[end:end]
        @test selected.sampler_states == chain.sampler_states[end:end]
        @test parent(selected.samples) === chain.samples
        @test_throws ArgumentError chain[[3, 1], :]
    end
end

@testset "flat draws" begin
    draw = ParamsWithStats((values=[1.0], names=[:x]), (lp=-1.0,))
    @test collect(pairs(draw)) == [:x => 1.0, :lp => -1.0]
    flat = ParamsWithStats(
        NamedTuple(), (values=[0.9], names=[:ess]), (values=[2.0], names=[:n])
    )
    @test collect(pairs(flat)) == [:ess => 0.9, :n => 2.0]
    @test isempty(ParamsWithStats(NamedTuple(), (values=Float64[], names=Symbol[])))
end
end
