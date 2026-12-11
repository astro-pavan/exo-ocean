# How do the tidal mixing choices change the base case (P 10 d, ΔT 30 K, 1 km, no wind)? Decaying vs uniform ϵ crossed with constant Γ vs Γ(Ri), each
# started from the last snapshot of the equilibrium κ = 1e-5 run (2°, 16 levels, GM-Redi, CATKE; it has no checkpoint left), which with gmredi_nowind_kv1e-4_Pr10 is the control. κ = 1e-5 stays as background.
# e = 0.0114 at Q = 9.43 gives fraction × D = 0.03 W/m², ~5× the formula at e = 0.005, so that offline Γ(Ri) has ~5× and constant Γ ~20× the background's mixing power.
# The runs take turns in 10-year chunks, so all four get the same model time however far the wall-time limit allows. ~3.6 min/yr for each at the no-wind GM-Redi rate.
#   nohup nice -n 19 timeout 12h julia --project=. -t 4 experiments/tests/tidal_mixing_a400.jl > logs/tidal_mixing_a400.log 2>&1 &
include(joinpath(@__DIR__, "..", "..", "src", "ocean", "simulation_sweep.jl"))

const WALL_LIMIT = 11.5 * 3600    # seconds for the whole test
const CHUNK_LIMIT = 90 * 60    # seconds; a chunk this slow (~2.5× the expected 36 min) drops its run, as a blow-up or error does
const MIN_CHUNK = 10 * 60    # don't start a chunk with less wall time than this left
const CHUNK = 10    # years
const MAX_YEARS = 60
donor = "gmredi_nowind_kv1e-5_Pr10"

base = (; resolution = 2.0, n_depth = 16, float_type = Float64, use_GPU = true, vertical_mixing = :catke, horizontal_mixing = :gm_redi, κ_vertical = 1e-5,
        prandtl = 1, max_Δt = 4hours, output_interval = 5 * 365days, snapshot_interval = 365days, checkpoint_interval = 5 * 365days,
        tidal_eccentricity = 0.0114, tidal_Q = 9.43, tidal_fraction = 0.3)
cases = [("decay_gamma0.2", (; tidal_z_p = 500.0, tidal_Γ = :constant)), ("decay_gammaRi", (; tidal_z_p = 500.0, tidal_Γ = :richardson)),
         ("uniform_gamma0.2", (; tidal_z_p = Inf, tidal_Γ = :constant)), ("uniform_gammaRi", (; tidal_z_p = Inf, tidal_Γ = :richardson))]

run_chunk(name, case, years; start) = ocean_simulation(name, 10, 1000.0, R_Earth, 30.0, 0.0, years * 365days; base..., case..., start...)

t₀ = time()
alive = Dict(tag => true for (tag, _) in cases)
for chunk in 1:(MAX_YEARS ÷ CHUNK), (tag, case) in cases
    alive[tag] || continue
    remaining = WALL_LIMIT - (time() - t₀)
    remaining < MIN_CHUNK && (@info "Wall-time limit: not starting chunk $(chunk) of $(tag)"; continue)
    name = "tidaltest_$(tag)"
    start_chunk = time()
    try
        start = chunk == 1 && !has_checkpoint(name) ? (; initial_snapshot = donor) : (; restart = name)
        run_chunk(name, case, CHUNK; start = (; start..., wall_time_limit = min(CHUNK_LIMIT, remaining)))
        if blew_up(name)
            alive[tag] = false
            @error "$(name) blew up in chunk $(chunk); moving on"
        elseif read_parameters(name)["finished"]["stopped_by"] == "wall_time" && remaining > CHUNK_LIMIT
            alive[tag] = false
            @error "$(name) too slow: chunk $(chunk) hit the $(CHUNK_LIMIT ÷ 60) min limit; moving on"
        end
    catch err
        alive[tag] = false
        @error "$(name) failed in chunk $(chunk); moving on" exception = (err, catch_backtrace())
    end
    @info "$(name): chunk $(chunk) took $(round((time() - start_chunk) / 60, digits = 1)) min; $(round((time() - t₀) / 3600, digits = 2)) h so far"
end
@info "Tidal mixing test finished after $(round((time() - t₀) / 3600, digits = 2)) h; still running at the end: $(join([t for (t, _) in cases if alive[t]], ", "))"
