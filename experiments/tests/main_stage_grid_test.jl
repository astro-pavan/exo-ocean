# Can the sweep's 10-year main stages run on a cheaper grid? P = 3 d, 1 km, no wind, warm-started from the 2° fastdiag_p3res_*_spinup runs and compared with the 0.5° and 1° runs of p3_resolution_test.jl:
#   zonal    10 yr at 1° × 0.5° (Δlon × Δlat): halves the cells and relaxes the wall-row Δt limit
#   ladder   7 yr at 1°, then 3 yr at 0.5° from its final state
# In priority order: ΔT = 30 K zonal, ΔT = 30 K ladder, ΔT = 1 K zonal, ΔT = 1 K ladder. Δt caps come from timestep_cap, as for the sweep.
# Measured on the RTX 2000 (2026-11-10): ΔT = 30 K zonal 2.8 h, ladder 3.8 h; ΔT = 1 K zonal 2.2 h, ladder 2.1 h. Result: 1° × 0.5° matches 0.5° within 4%; the ladder does not (see docs/LLM/resolution_timestep_requirements.md).
#   scripts/launch.sh experiments/tests/main_stage_grid_test.jl     launches everything on the RTX 2000 with a 12 h limit
#   julia --project=. -t 4 experiments/tests/main_stage_grid_test.jl dT1 ladder    runs only tests whose names contain all of these
#   python analysis/main_stage_grid_test.py                         compares the results with the reference runs
#launch limit 12h
#launch gpu RTX 2000
#launch conflicts p3_resolution_test|fast_rotation_[a-z]*
#launch size ~6 GB
#launch need checkpoints/fastdiag_p3res_dT30_spinup_iteration*.jld2
#launch need checkpoints/fastdiag_p3res_dT1_spinup_iteration*.jld2
#launch warn fastdiag_p3res_dT30_0.5deg_section.nc the comparison needs that 0.5° reference run copied here
#launch warn fastdiag_p3res_dT1_0.5deg_section.nc the comparison needs that 0.5° reference run copied here
include(joinpath(@__DIR__, "p3_resolution_test.jl"))

const ZONAL_GRID = (1.0, 0.5)    # Δlon, Δlat in degrees

seed_of(ΔT) = "fastdiag_p3res_$(label(ΔT))_spinup"

function run_stage(test_name, ΔT, resolution, years, donor; settings = common(ΔT))
    max_Δt = timestep_cap(merge(settings, (; rotational_period = P)), resolution)
    @info "$(test_name): $(resolution)° for $(years) yr, Δt cap $(round(max_Δt / hour, digits = 2)) h, from $(donor)"
    run_test(test_name, P, stage(resolution, years), (; max_Δt); donor, common = settings, recorder = routine)
end

zonal_test(ΔT; seed = seed_of(ΔT), settings = common(ΔT), years = 10, grid = ZONAL_GRID) = run_stage("gridtest_$(label(ΔT))_1x0.5deg", ΔT, grid, years, seed; settings)

# The second stage warm-starts from the first, and run_test skips it if the first didn't finish
function ladder_test(ΔT; seed = seed_of(ΔT), settings = common(ΔT), years = (7, 3), grids = (1.0, 0.5))
    first_stage = "ladder_$(label(ΔT))_1deg"
    run_stage(first_stage, ΔT, grids[1], years[1], seed; settings)
    run_stage("ladder_$(label(ΔT))_0.5deg", ΔT, grids[2], years[2], "fastdiag_$(first_stage)"; settings)
end

const GRID_TESTS = [("zonal_dT30", () -> zonal_test(30.0)), ("ladder_dT30", () -> ladder_test(30.0)),
                    ("zonal_dT1", () -> zonal_test(1.0)), ("ladder_dT1", () -> ladder_test(1.0))]

if abspath(PROGRAM_FILE) == @__FILE__
    chosen = isempty(ARGS) ? GRID_TESTS : filter(t -> all(occursin(a, t[1]) for a in ARGS), GRID_TESTS)
    @info "Running $(length(chosen)) tests: $(join(first.(chosen), ", "))"
    foreach(t -> t[2](), chosen)
    @info "All tests done"
end
