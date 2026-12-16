# Net-wind sweep: 54 runs that add a zonal wind to sweep_delta's inflow-only wind, to find the net stress that reverses the equatorial jet, for two ΔT and
# three rotation periods at 1 bar, κ = 1e-4 and 1 km depth. Each point copies the settings of its finished inflow1km run, the sweep's zero-wind case:
#   balanced1km_*_u<speed>    42 runs, zonal wind that reverses at 23° latitude, so the planet feels almost no net torque (src/ocean/winds/pattern_wind.jl)
#   oneway1km_*_u-1            6 runs, the same equatorial wind with one direction at every latitude, to separate the equator from the mid-latitudes
#   return1km_*_u-1            6 runs, balanced wind started from the -2 m/s spin-up instead, to test whether the jet depends on its starting state
# Each run spins up at 2° from the inflow1km spin-up (stop test over 20 years, so at least 40 years), then runs 10 years at the inflow1km run's resolution.
# The launcher starts two processes: one runs the spin-ups, the other runs main stages as their spin-ups finish.
#   scripts/launch.sh experiments/sweeps/sweep_zeta.jl                      starts both workers (or resumes the sweep)
#   julia --project=. -t 4 experiments/sweeps/sweep_zeta.jl                 runs spin-up and main stage of each point in turn
#   julia --project=. experiments/sweeps/sweep_zeta.jl --plan               prints each run's wind, starting point and settings
#launch gpu RTX 2000
#launch threads auto
#launch timestamp
#launch size ~10 GB
#launch conflicts sweep_alpha|sweep_beta|sweep_gamma|sweep_delta|sweep_epsilon|step_cost_benchmark|speedup_validation
#launch chain spinups --spin-ups
#launch chain mains --mains
include(joinpath(@__DIR__, "..", "..", "src", "ocean", "depth_chain.jl"))

const ΔT = [10.0, 30.0]    # with T_night = 0 °C, T_day = ΔT
const P_ROT = [10, 30, 100]
const SPEEDS = [-0.5, -1.0, -1.5, -2.0, 0.5, 1.0, 2.0]    # zonal wind at the equator, m/s, positive eastward
const CHECK_SPEED = -1.0    # of the one-way and return runs, near the expected reversal
const SPIN_UP_WINDOW = 20 * 365days    # twice sweep_delta's, since 1 km jets settle over decades and the stop test only sees the heat flux

# One run from the inflow-only run `start`; `parent` is the run whose spin-up it starts from instead of `start`'s
function zonal_wind_run(prefix, start, speed; shape = :balanced, parent = nothing)
    name = replace(start, "inflow1km" => prefix) * "_u" * compact(speed)
    return (; name, parent, start, added_zonal_wind = speed, added_zonal_shape = shape)
end

# The nine runs of a point run one after another, so each wind response completes early
function point_runs(T, P)
    start = run_name("inflow1km", (; T_day = T, rotational_period = P, surface_pressure = 1.0, κ_vertical = 1e-4))
    balanced = [zonal_wind_run("balanced1km", start, speed) for speed in SPEEDS]
    one_way = zonal_wind_run("oneway1km", start, CHECK_SPEED; shape = :one_way)
    return_run = zonal_wind_run("return1km", start, CHECK_SPEED; parent = balanced[argmin(SPEEDS)].name)
    return [balanced..., one_way, return_run]
end

donor(node) = something(node.parent, node.start) * "_spinup"

# The inflow-only run's settings with the zonal wind added; the tolerance scales with the window, so the heat-flux limit stays the same
function run_settings_of(node)
    main = merge(run_params(node.start), (; node.name, node.added_zonal_wind, node.added_zonal_shape))
    spin_up = spin_up_overrides(run_params(node.start * "_spinup"))
    equilibrium_tol = spin_up.equilibrium_tol * SPIN_UP_WINDOW / spin_up.equilibrium_window
    return main, merge(spin_up, (; equilibrium_tol, equilibrium_window = SPIN_UP_WINDOW))
end

function run_node(node, stages)
    main, spin_up = run_settings_of(node)
    simulation(main, spin_up, donor(node); stages)
end

plan = reduce(vcat, [point_runs(T, P) for T in ΔT for P in P_ROT])

if "--plan" in ARGS
    println("name  <-  starting spin-up  (wind shape, speed in m/s, main resolution in degrees, spin-up tolerance in °C)")
    for node in plan
        main, spin_up = run_settings_of(node)
        println(node.name, "  <-  ", donor(node), "  (",
            join((main.added_zonal_shape, main.added_zonal_wind, main.resolution, spin_up.equilibrium_tol), ", "), ")")
    end
else
    run_plan(plan, run_node; prefix = "sweep_zeta", stages = "--spin-ups" in ARGS ? :spin_ups : "--mains" in ARGS ? :mains : :all)
end
