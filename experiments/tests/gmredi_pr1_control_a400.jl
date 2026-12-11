# Does the Prandtl number set the warm-layer depth? gmredi_nowind_kv1e-4_Pr10 (ν = 1e-3) continued at Prandtl 1 (ν = 1e-4) for 10 years from its last snapshot; κ = 1e-4 unchanged.
#   nohup nice -n 19 timeout 2h julia --project=. -t 4 experiments/tests/gmredi_pr1_control_a400.jl > logs/gmredi_pr1_control_a400.log 2>&1 &
include(joinpath(@__DIR__, "..", "..", "src", "ocean", "simulation_sweep.jl"))

ocean_simulation("gmredi_nowind_kv1e-4_Pr1", 10, 1000.0, R_Earth, 30.0, 0.0, 10 * 365days;
                 resolution = 2.0, n_depth = 16, float_type = Float64, use_GPU = true, vertical_mixing = :catke, horizontal_mixing = :gm_redi, κ_vertical = 1e-4,
                 prandtl = 1, max_Δt = 4hours, output_interval = 365days, snapshot_interval = 365days, checkpoint_interval = 5 * 365days,
                 initial_snapshot = "gmredi_nowind_kv1e-4_Pr10", wall_time_limit = 90 * 60)
