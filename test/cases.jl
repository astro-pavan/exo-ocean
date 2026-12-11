# Short CPU runs covering ocean_simulation's main paths, shared by make_reference.jl and runtests.jl.
# Set ENV["EXO_OCEAN_OUTPUT"] before including this file: ocean_sim.jl reads it once.
using NCDatasets
using TOML

include(joinpath(@__DIR__, "..", "src", "ocean", "tracer_test.jl"))

const EARTH_RADIUS = 6.371e6    # m
const EMULATOR_WIND_FILE = joinpath(REPO_ROOT, "output", "winds", "P10_Td30_Tn0_P3_exocam.nc")    # P_rot 10 d, 30/0 °C, 3 bar
const COMMON = (; resolution = 10.0, n_depth = 8, use_GPU = false, output_interval = 1days, snapshot_interval = 1days,
    checkpoint_interval = 1days)
const PLANET = (10, 1000, EARTH_RADIUS, 30, 0)    # rotational_period (d), ocean_depth (m), radius (m), T_day, T_night (°C)

uniform_wind(λ, φ, t) = (5.0, 0.0)

# (run name, positional arguments, keywords) in the order they run; later cases start from "base"
const CASES = [
    ("base", (PLANET..., 3days), (; COMMON...)),
    ("base", (PLANET..., 1days), (; COMMON..., restart = "base")),
    ("base", (PLANET..., 1days), (; COMMON..., restart = "base", resume = true)),
    ("warm_same", (PLANET..., 2days), (; COMMON..., warm_start = "base", vertical_mixing = :convective_adjustment)),
    ("warm_regrid", (10, 2000, EARTH_RADIUS, 30, 0, 2days),
        (; COMMON..., resolution = 20.0, n_depth = 10, warm_start = "base")),
    ("snapshot_wind", (PLANET..., 2days), (; COMMON..., initial_snapshot = "base", wind_field = uniform_wind)),
    ("pattern_wind", (PLANET..., 3days),
        (; COMMON..., function_wind = true, surface_pressure = 2.0, wind_current_coupling = 0.7, save_last = 1days,
            keep_checkpoints = false, compress_output = true)),
    ("emulator_wind", (PLANET..., 2days),
        (; COMMON..., emulator_wind = true, surface_pressure = 3.0, wind_stress_scale = 0.5)),
    ("tidal", (PLANET..., 2days),
        (; COMMON..., tidal_eccentricity = 0.01, tidal_Γ = :richardson, horizontal_mixing = :horizontal,
            implicit_vertical_diffusion = true, float_type = Float64, salinity = 35.0, tke_advection = true,
            tke_gm_redi = true, prandtl = 10))
]

# Run every case into `directory`, starting from an empty one with the cached emulator wind
function run_cases()
    mkpath(joinpath(directory, "winds"))
    cp(EMULATOR_WIND_FILE, joinpath(directory, "winds", basename(EMULATOR_WIND_FILE)); force = true)

    for (name, args, kwargs) in CASES
        ocean_simulation(name, args...; kwargs...)
    end
    return nothing
end

# Short tracer release in "base"; its κ is only checked to be finite, as the release is too short to converge
function run_tracer_release()
    tracer_release("base"; release_depths = (-150.0, -300.0), years = 4 / 365, use_GPU = false,
        diagnostic_interval = 0.5days, output_interval = 2days, skip = 0, fit_end = 4days)
end

# The NetCDF and parameter files the cases write, relative to `dir`
output_files(dir) = sort(filter(f -> endswith(f, ".nc") || endswith(f, "_parameters.toml"), readdir(dir)))

# A parameter file with the output directory replaced, so files written in different directories compare equal
function normalised_parameters(path, dir)
    text = replace(read(path, String), dir => "<output>")
    return TOML.parse(text)
end

# Every variable of a NetCDF file, and its global attributes without the creation date and with the output directory `dir` replaced
function netcdf_contents(path, dir)
    normalise(v) = v isa AbstractString ? replace(v, dir => "<output>") : v
    return NCDataset(path) do ds
        variables = Dict(k => Array(ds[k].var) for k in keys(ds))
        attributes = Dict(k => normalise(v) for (k, v) in ds.attrib if !occursin("date", lowercase(k)))
        (; variables, attributes)
    end
end
