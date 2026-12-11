# Does the tidal viscosity weaken the jet? tidaltest_decay_gammaRi (decaying ϵ, Γ(Ri), tidal Prandtl 1) repeated with no tidal viscosity, from the same snapshot, for 10 years.
#   nohup nice -n 19 timeout 2h julia --project=. -t 4 experiments/tests/tidal_viscosity_a400.jl > logs/tidal_viscosity_a400.log 2>&1 &
include(joinpath(@__DIR__, "..", "..", "src", "ocean", "simulation_sweep.jl"))

ocean_simulation("tidaltest_decay_gammaRi_nutidal0", 10, 1000.0, R_Earth, 30.0, 0.0, 10 * 365days;
                 resolution = 2.0, n_depth = 16, float_type = Float64, use_GPU = true, vertical_mixing = :catke, horizontal_mixing = :gm_redi, κ_vertical = 1e-5,
                 prandtl = 1, max_Δt = 4hours, output_interval = 365days, snapshot_interval = 365days, checkpoint_interval = 5 * 365days,
                 tidal_eccentricity = 0.0114, tidal_Q = 9.43, tidal_fraction = 0.3, tidal_z_p = 500.0, tidal_Γ = :richardson, tidal_prandtl = 0,
                 initial_snapshot = "gmredi_nowind_kv1e-5_Pr10", wall_time_limit = 90 * 60)
