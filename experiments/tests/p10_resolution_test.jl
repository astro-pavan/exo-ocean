# Which resolution does the sweep's P = 10 d planet need at intermediate ΔT? 1 km, no wind, ΔT = 3 and 10 K; the res1km_P10_* runs already cover ΔT = 1 and 30 K.
# Per ΔT, a 2° spin-up from rest to deep equilibrium, then 10 yr at 1° and at 0.5° warm-started from it, with the caps of docs/LLM/resolution_timestep_requirements.md.
# A jet narrower than 3° at 1° is the sign that the case needs 0.5°. The 1° runs go first because they are cheap.
# Estimated on the RTX 2000 alone: spin-ups 1–2.5 h each, 1° ~0.6–0.8 h each, 0.5° ~3.3 h (ΔT 3 K) and ~5.3 h (ΔT 10 K), so ~12–15 h in all.
# Rerunning skips finished runs and resumes cut-off ones.
#   scripts/launch.sh experiments/tests/p10_resolution_test.jl   launches everything in the background (24 h limit; LIMIT=<duration> overrides it)
#   julia --project=. -t 4 experiments/tests/p10_resolution_test.jl dT3_ 1.0deg    runs only tests whose names contain all of these
#   python analysis/p3_resolution_test.py output fastdiag_p10res    summarises the results
#launch limit 24h
#launch conflicts p3_resolution_test|fast_rotation_[a-z]*
#launch size ~4 GB
include(joinpath(@__DIR__, "p3_resolution_test.jl"))

const P_SWEEP = 10
p10_name(ΔT, resolution) = "p10res_$(label(ΔT))_$(resolution)deg"

# The 2° state to start from: a new spin-up from rest, or rest itself if that fails, so that no test is skipped
function p10_seed(ΔT)
    spin = "p10res_$(label(ΔT))_spinup"
    run_test(spin, P_SWEEP, spin_up(ΔT), (; max_Δt = Δt_cap(P_SWEEP, ΔT, 2.0)); donor = nothing, common = common(ΔT), recorder = sparse)
    seed = "fastdiag_$(spin)"
    usable_seed(seed) && return seed
    @warn "$(seed) has no usable checkpoint, so the ΔT = $(ΔT) K tests start from rest and won't reach equilibrium"
    return nothing
end

# (ΔT, resolution, years)
const P10_TESTS = [(3.0, 1.0, 10), (10.0, 1.0, 10), (3.0, 0.5, 10), (10.0, 0.5, 10)]

if abspath(PROGRAM_FILE) == @__FILE__
    chosen = isempty(ARGS) ? P10_TESTS : filter(t -> all(occursin(a, p10_name(t[1], t[2])) for a in ARGS), P10_TESTS)
    @info "Running $(length(chosen)) tests: $(join((p10_name(t[1], t[2]) for t in chosen), ", "))"
    seeds = Dict(ΔT => p10_seed(ΔT) for ΔT in unique(first.(chosen)))
    for (ΔT, resolution, years) in chosen
        max_Δt = Δt_cap(P_SWEEP, ΔT, resolution)
        @info "$(p10_name(ΔT, resolution)): Δt cap $(round(max_Δt / hour, digits = 2)) h, starting from $(something(seeds[ΔT], "rest"))"
        run_test(p10_name(ΔT, resolution), P_SWEEP, stage(resolution, years), (; max_Δt); donor = seeds[ΔT], common = common(ΔT), recorder = routine)
    end
    @info "All tests done"
end
