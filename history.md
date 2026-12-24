# History

## 5.22.0

- `from_samples(C, output::SamplingOutput[, model])` is the conversion hook for sampling output; `convert(C, ::SamplingOutput)` is deprecated in favour of `from_samples`. `sample(...; chain_type=Matrix{T})` now returns an iterations × chains matrix ([#235](https://github.com/TuringLang/AbstractMCMC.jl/pull/235)).

## 5.21.0

- `convert(C, ::SamplingOutput)` falls back to `from_samples(C, output.samples)`, so `sample(...; chain_type=C)` works for a chain type that defines only `from_samples`; a package `convert` still wins and can keep iterations, timings and sampler states. `convert(Matrix{T}, output)` returns the draws as `T`, and `convert(Vector{T}, output)` concatenates them chain after chain ([#234](https://github.com/TuringLang/AbstractMCMC.jl/pull/234)).

## 5.20.1

- `sample(...; chain_type=C)` with `C <: AbstractChains` now returns `convert(C, ::SamplingOutput)`; a chain type without that conversion raises a `MethodError` instead of silently returning raw draws ([#233](https://github.com/TuringLang/AbstractMCMC.jl/pull/233)).

## 5.20.0

- `SamplingOutput` carries a tag type, set with the `tag` keyword, on which a chain package can dispatch; `SamplingOutput(samples, source)` builds an output that keeps `source`'s iterations and tag, and files saved with `Serialization` under 5.19 must be loaded with 5.19 ([#232](https://github.com/TuringLang/AbstractMCMC.jl/pull/232)).

## 5.19.1

- `isempty(::ParamsWithStats)` no longer consumes a parameter container whose `pairs` returns a stateful iterator ([#231](https://github.com/TuringLang/AbstractMCMC.jl/pull/231)).

## 5.19.0

- `ParamsWithStats` reads flat draws, whose `params`, `stats` and `extras` may each, independently, be a `(values, names)` `NamedTuple`; chain packages read `SamplingOutput` draws of any type through `to_samples(ParamsWithStats{<:NamedTuple{(:values, :names)}}, output)` ([#229](https://github.com/TuringLang/AbstractMCMC.jl/pull/229)).

## 5.18.0

- Selecting draws and chains from `SamplingOutput` preserves the container, iteration indices and chain metadata while sharing sample storage through a view ([#228](https://github.com/TuringLang/AbstractMCMC.jl/pull/228)).
- `SamplingOutput` files saved with Julia's `Serialization` in AbstractMCMC 5.17.0 must be loaded with the old package versions ([#228](https://github.com/TuringLang/AbstractMCMC.jl/pull/228)).
- Chains resumed from `initial_state` now take exactly `num_warmup` warm-up steps. Previously they took `num_warmup + 1`, including one when `num_warmup = 0` ([#220](https://github.com/TuringLang/AbstractMCMC.jl/issues/220)).

## 5.17.0

- Add `SamplingOutput` to retain draws, iteration indices, timing, and optional sampler states in a common container that chain packages can convert to their own formats ([#218](https://github.com/TuringLang/AbstractMCMC.jl/pull/218)).
