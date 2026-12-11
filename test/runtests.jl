# Tests of src/ocean, on the CPU:
#   julia --project=. test/runtests.jl
# The regression tests rerun test/cases.jl and need the reference outputs from test/make_reference.jl.
using Test

const REFERENCE_DIR = get(ENV, "EXO_OCEAN_TEST_REFERENCE", joinpath(@__DIR__, "reference"))
const OUTPUT_DIR = mktempdir()
ENV["EXO_OCEAN_OUTPUT"] = OUTPUT_DIR
include(joinpath(@__DIR__, "cases.jl"))

# Stands in for a Simulation in equilibrium_check, which only sets `running`
mutable struct FakeSimulation
    running::Bool
end

@testset "src/ocean" begin
    @testset "grid" begin
        z_faces, Δz₀ = ocean_z_faces(1000, 8; r = 1.2)
        @test z_faces[1] ≈ -1000
        @test z_faces[end] == 0
        @test z_faces[end] - z_faces[end - 1] ≈ Δz₀
        @test all(diff(diff(z_faces)) .< 0)    # cells thin towards the surface

        @test grid_cells(360, 10.0, "longitude") == 36
        @test_throws ErrorException grid_cells(160, 3.0, "latitude")

        @test default_max_Δt(0) == 1days
        @test default_max_Δt(10, 80) ≈ 0.4 / (2 * omega_Earth / 10 * sind(80))
    end

    @testset "tidal dissipation" begin
        @test tidal_dissipation(6.1, 0.005, 0.92, 84) ≈ 0.02    # the reference planet of Shi et al. (2025)
        @test tidal_dissipation(12.2, 0.005, 0.92, 84) ≈ 0.02 / 2^5
    end

    @testset "equilibrium check" begin
        # ⟨T⟩ relaxing exponentially to T∞ with H ∝ T∞ − ⟨T⟩: the projection recovers T∞
        T∞, τ, t = 5.0, 50.0, 0:10.0:100
        T = T∞ .- 2 .* exp.(-t ./ τ)
        H = 3 .* (T∞ .- T)
        gap, H̄ = projected_change(T, H)
        @test gap ≈ T∞ - T[end]
        @test H̄ ≈ sum(H) / length(H)
        @test isnan(first(projected_change(T, -H)))    # H rising with ⟨T⟩: no drift to fit

        check! = equilibrium_check(1e-3, 10.0, 1.0)
        sim = FakeSimulation(true)
        foreach(s -> check!(sim, s, 1.0, 0.0), 0:1.0:20)
        @test !sim.running
    end

    @testset "run records" begin
        @test last_times(1.0, 10.0, 3.0) == [7.0, 8.0, 9.0, 10.0]
        @test drop_state_key((; a = 1, b = (; S = 2, T = 3), S = 4), :S) == (; a = 1, b = (; T = 3))

        p = Dict{String, Any}("time" => Dict("simulation_time" => 100.0))
        @test planned_end(p) == 100.0
        p["restarts"] = [Dict("from_time" => "100.0", "simulation_time" => "50.0")]
        @test planned_end(p) == 150.0

        old = Dict("grid" => Dict("n_lon" => 36, "n_lat" => 16, "n_depth" => 8, "ocean_depth" => 1000))
        g = donor_grid(old)
        @test (g.max_lat, g.vertical_stretching, g.float_type, g.halo) == (80, 1.2, Float32, nothing)
        @test same_grid(g, merge(g, (; halo = (4, 4, 3))))
        @test !same_grid(g, merge(g, (; n_depth = 10)))

        physics = Dict("κ_vertical" => 1e-4, "ν_vertical" => 1e-3)
        @test run_vertical_mixing(Dict("physics" => physics)) == :convective_adjustment
        @test run_horizontal_mixing(Dict("physics" => physics)) == :horizontal
        @test run_prandtl(Dict("physics" => physics)) ≈ 10
    end

    @testset "regression against $(REFERENCE_DIR)" begin
        isdir(REFERENCE_DIR) || error("no reference outputs in $(REFERENCE_DIR); run test/make_reference.jl first")
        run_cases()

        reference_files = output_files(REFERENCE_DIR)
        @test output_files(OUTPUT_DIR) == reference_files
        for file in reference_files
            reference, output = joinpath(REFERENCE_DIR, file), joinpath(OUTPUT_DIR, file)
            if endswith(file, ".toml")
                @test normalised_parameters(output, OUTPUT_DIR) == normalised_parameters(reference, REFERENCE_DIR)
            else
                a, b = netcdf_contents(output, OUTPUT_DIR), netcdf_contents(reference, REFERENCE_DIR)
                @test a.attributes == b.attributes
                @test keys(a.variables) == keys(b.variables)
                for k in keys(b.variables)
                    @test isequal(a.variables[k], b.variables[k])
                end
            end
        end
    end

    @testset "tracer release" begin
        result = run_tracer_release()
        @test all(isfinite(t["kappa_robust"]) for t in values(result["tracers"]))
    end
end
