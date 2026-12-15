# sweep_alpha.jl with the wind blowing only along the direction to the substellar point (inflow_wind in src/ocean/winds/pattern_wind.jl) and only κ = 1e-4:
# 144-run sweep of ΔT, rotation period and surface pressure for a 1 km ocean, as a warm-started tree (src/ocean/tree_sweep.jl). Each run matches the
# constkappa1km run of the same name ending, which has the full wind. Each spins up at 2° to deep equilibrium from its parent's spin-up (stop test over
# 10 years, or 20 for the root), then runs 10 years at the resolution the jet needs. The launcher starts two processes: one walks the tree running
# spin-ups, the other runs main stages as their spin-ups finish.
#   scripts/launch.sh experiments/sweeps/sweep_delta.jl                     starts both workers (or resumes the sweep)
#   julia --project=. -t 4 experiments/sweeps/sweep_delta.jl                runs spin-up and main stage of each point in turn
#   julia --project=. experiments/sweeps/sweep_delta.jl --plan              prints the tree and each case's resolution and Δt caps
#launch gpu RTX 2000
#launch threads auto
#launch timestamp
#launch size ~20 GB
#launch conflicts sweep_alpha|sweep_beta|sweep_gamma|step_cost_benchmark|speedup_validation
#launch chain spinups --spin-ups
#launch chain mains --mains
include(joinpath(@__DIR__, "..", "..", "src", "ocean", "tree_sweep.jl"))

const DEPTH = 1000.0
const ΔT = [1.0, 3.0, 5.0, 10.0, 30.0, 50.0]    # with T_night = 0 °C, T_day = ΔT
const P_ROT = [3, 5, 10, 30, 50, 100]
const P_SURF = [0.5, 1.0, 2.0, 4.0]
const KAPPA = [1e-4]

base = (; ocean_depth = DEPTH, T_night = 0.0, n_depth = 16, use_GPU = true, prandtl = 1, vertical_mixing = :catke, horizontal_mixing = :gm_redi,
        simulation_time = 10 * 365days, function_wind = true, wind_inflow_only = true)

numerics(point) = run_numerics(merge(base, point))
point_settings(point) = numerics(point).main

# Warm starts test equilibrium over 10 years instead of 20; the tolerance scales with the window to keep the heat-flux limit (~0.2 W/m² at 30 K)
function spin_up(point, warm_started)
    years = warm_started ? 10 : 20
    return merge(SPIN_UP, (; equilibrium_tol = 0.001 * point.T_day * years / 20, equilibrium_window = years * 365days), numerics(point).spin_up)
end

plan_only = "--plan" in ARGS
stages = "--spin-ups" in ARGS ? :spin_ups : "--mains" in ARGS ? :mains : :all
tree_sweep(base; prefix = "inflow1km", point_settings, spin_up, plan_only, stages,
           T_day = ΔT, rotational_period = P_ROT, surface_pressure = P_SURF, κ_vertical = KAPPA)

if plan_only
    println("\nΔT  P_rot  κ  resolution  main Δt cap (h)  spin-up Δt cap (h)")
    for T in ΔT, P in P_ROT, κ in KAPPA
        n = numerics((; T_day = T, rotational_period = P, κ_vertical = κ))
        println(T, "  ", P, "  ", κ, "  ", n.main.resolution, "  ", round(n.main.max_Δt / hour, digits = 2), "  ", round(n.spin_up.max_Δt / hour, digits = 2))
    end
end
