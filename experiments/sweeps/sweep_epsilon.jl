# Ocean-depth sweep: 36 runs at 2 and 4 km for three winds (full, inflow only, none), two ΔT and three rotation periods, at 1 bar and κ = 1e-4.
# Each point starts from its finished 1 km run in sweep_alpha, sweep_delta or sweep_beta and copies its settings, so only the depth changes
# (src/ocean/depth_chain.jl). Names match the 1 km run's, with 2km or 4km in place of 1km. Each run spins up at 2° to deep equilibrium from the next
# shallower spin-up (300-year cap), then runs 10 years at the 1 km run's resolution. Levels keep the 11.4 m top cell: 20 at 2 km and 23 at 4 km.
# The launcher starts two processes: one runs the spin-ups, the other runs main stages as their spin-ups finish.
#   scripts/launch.sh experiments/sweeps/sweep_epsilon.jl                   starts both workers (or resumes the sweep)
#   julia --project=. -t 4 experiments/sweeps/sweep_epsilon.jl              runs spin-up and main stage of each point in turn
#   julia --project=. experiments/sweeps/sweep_epsilon.jl --plan            prints each run's starting point and settings
#launch gpu RTX 2000
#launch threads auto
#launch timestamp
#launch size ~10 GB
#launch conflicts sweep_alpha|sweep_beta|sweep_gamma|sweep_delta|sweep_zeta|step_cost_benchmark|speedup_validation
#launch chain spinups --spin-ups
#launch chain mains --mains
include(joinpath(@__DIR__, "..", "..", "src", "ocean", "depth_chain.jl"))

const DEPTHS = [2000.0, 4000.0]
const ΔT = [10.0, 30.0]    # with T_night = 0 °C, T_day = ΔT
const P_ROT = [10, 30, 100]
const KAPPA = 1e-4
const WINDS = ["constkappa1km" => (; surface_pressure = 1.0),    # full wind
               "inflow1km" => (; surface_pressure = 1.0),        # inflow only
               "nowind1km" => (;)]

# The three winds of a point run one after another, so each comparison completes early
starts = [run_name(prefix, (; T_day = T, rotational_period = P, wind..., κ_vertical = KAPPA)) for T in ΔT for P in P_ROT for (prefix, wind) in WINDS]
depth_name(start) = D -> replace(start, "1km" => "$(compact(D / 1000))km")

if "--plan" in ARGS
    for start in starts
        main, spin_up = run_params(start), run_params(start * "_spinup")
        println(start, "  (", main.resolution, "°, inflow only: ", get(main, :wind_inflow_only, false), ", wind: ", main.function_wind, ")")
        for D in DEPTHS
            println("  ", depth_name(start)(D), "  ", levels_for(D, main), " levels, equilibrium_tol ", spin_up.equilibrium_tol * main.ocean_depth / D)
        end
    end
else
    stages = "--spin-ups" in ARGS ? :spin_ups : "--mains" in ARGS ? :mains : :all
    statuses = reduce(vcat, [depth_chain(start, DEPTHS; name = depth_name(start), stages) for start in starts])
    @info "Depth sweep finished" statuses
end
