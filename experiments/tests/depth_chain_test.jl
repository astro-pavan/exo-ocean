# sweep_alpha's root point (ΔT = 10 K, P = 30 d, 2 bar wind, κ = 1e-4) at 1 km, then rerun at 2, 4 and 8 km with src/ocean/depth_chain.jl, each depth
# warm-started from the one before. Same settings as sweep_alpha except the spin-up cap (3000 yr instead of 300, since the deep spin-ups may need
# ~1000 yr) and yearly 3D spin-up snapshots thinned to every 10 years. Levels keep the 11.4 m top cell (16, 20, 23, 27); the equilibrium tolerance
# scales as 1 km / depth so the heat-flux limit stays ~0.065 W/m². Several days on the A400; rerunning resumes.
#   scripts/launch.sh experiments/tests/depth_chain_test.jl
#   julia --project=. experiments/tests/depth_chain_test.jl --plan       prints each run's settings without running
#launch gpu A400
#launch timestamp
#launch size ~5 GB
#launch nice 19
include(joinpath(@__DIR__, "..", "..", "src", "ocean", "depth_chain.jl"))

const DEPTHS = [2000.0, 4000.0, 8000.0]
const SPIN_UP_CAP = 3000 * 365days
const TAG = "Tday10_P30_wind2bar_kv1e-4"
const ROOT = "dchain1km_" * TAG
chain_name(D) = "dchain$(round(Int, D / 1000))km_" * TAG

# sweep_alpha's base and root point
base = (; ocean_depth = 1000.0, T_night = 0.0, n_depth = 16, use_GPU = true, prandtl = 1, vertical_mixing = :catke, horizontal_mixing = :gm_redi,
        simulation_time = 10 * 365days, function_wind = true)
point = (; T_day = 10.0, rotational_period = 30, surface_pressure = 2.0, κ_vertical = 1e-4)
numerics = run_numerics(merge(base, point))
params = merge(SWEEP_STORAGE, base, point, numerics.main, (; name = ROOT))
spin_up = merge(SPIN_UP, (; equilibrium_tol = 0.001 * point.T_day, equilibrium_window = 20 * 365days), numerics.spin_up,
                (; simulation_time = SPIN_UP_CAP, snapshot_interval = 10 * 365days))    # depth_chain copies these to every depth

if "--plan" in ARGS
    println("$(ROOT): main ", numerics.main, ", spin-up ", spin_up)
    foreach(D -> println("$(chain_name(D)): $(levels_for(D, (; ocean_depth = 1000.0, n_depth = 16))) levels, equilibrium_tol ",
                         spin_up.equilibrium_tol * 1000 / D), DEPTHS)
else
    simulation(params, spin_up)
    statuses = depth_chain(ROOT, DEPTHS; name = chain_name)
    @info "Depth chain test finished" statuses
end
