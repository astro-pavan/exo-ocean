# Test of tracer_release (src/ocean/tracer_test.jl): a run with a known background (κ = 1e-4, Prandtl 1) and a tidal run, to check the robust κ and the tidal rebuild. 1 year each; a failed case doesn't stop the other.
#   nohup nice -n 19 timeout 1h julia --project=. -t 4 experiments/tests/tracer_release_test_a400.jl > logs/tracer_release_test_a400.log 2>&1 &
include(joinpath(@__DIR__, "..", "..", "src", "ocean", "simulation_sweep.jl"))
include(joinpath(@__DIR__, "..", "..", "src", "ocean", "tracer_test.jl"))

for (run, name) in [("gmredi_nowind_kv1e-4_Pr1", "tracertest2_kv1e-4_Pr1"), ("tidaltest_decay_gamma0.2", "tracertest2_decay_gamma0.2")]
    try
        tracer_release(run; name)
        @info "Tracer release finished: $(run)"
    catch err
        @error "Tracer release failed: $(run); moving on" exception = (err, catch_backtrace())
    end
end
