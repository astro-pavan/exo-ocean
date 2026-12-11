# A run's records under `directory`: its parameter file (inputs, restarts, how it finished) and its checkpoints

parameter_file(name) = joinpath(directory, "$(name)_parameters.toml")
checkpoint_directory() = joinpath(directory, "checkpoints")
checkpoint_pattern(name) = Regex("^\\Q$(name)\\E_iteration(\\d+)\\.jld2\$")

write_toml(path, data) = open(io -> TOML.print(io, data; sorted = true), path, "w")

"""
    write_parameters(name, sections)

Write every input of a run at its start, as the NamedTuples `sections`; times in seconds, other quantities SI, `nothing` as "nothing".
"""
function write_parameters(name, sections)
    toml_value(x) = isnothing(x) ? "nothing" : x isa Union{Type, Function} ? string(x) : x isa Tuple ? collect(toml_value.(x)) : x
    data = Dict{String, Any}(String(k) => Dict{String, Any}(String(n) => toml_value(v) for (n, v) in pairs(nt))
    for (k, nt) in pairs(sections))
    data["run"] = Dict("name" => name)

    mkpath(directory)
    write_toml(parameter_file(name), data)
    return nothing
end

"""
    read_parameters(name)

The parameter file of run `name`, as a Dict.
"""
function read_parameters(name)
    path = parameter_file(name)
    isfile(path) || error("no parameter file $(path). For a run that predates parameter files, write one with a [grid] section: " *
          "n_lon, n_lat, n_depth, ocean_depth, max_lat, vertical_stretching, float_type")
    return TOML.parsefile(path)
end

"""
    record_restart!(name, entry)

Add `entry` to the restarts of run `name`, which is running again.
"""
function record_restart!(name, entry)
    data = read_parameters(name)
    push!(get!(data, "restarts", Any[]), Dict{String, Any}(String(k) => string(v) for (k, v) in pairs(entry)))
    delete!(data, "finished")
    write_toml(parameter_file(name), data)
    return nothing
end

"""
    record_finished!(name, model_time, stopped_by)

Mark run `name` as finished at `model_time` (s), stopped by `stopped_by` ("stop_time", "wall_time", "equilibrium" or "nan").
"""
function record_finished!(name, model_time, stopped_by)
    data = read_parameters(name)
    data["finished"] = Dict{String, Any}("model_time" => model_time, "stopped_by" => stopped_by)
    write_toml(parameter_file(name), data)
    return nothing
end

is_finished(name) = isfile(parameter_file(name)) && haskey(read_parameters(name), "finished")

# A finished run that stopped on a NaN (older files recorded those as "equilibrium" with a NaN model_time)
function blew_up(name)
    is_finished(name) || return false
    finished = read_parameters(name)["finished"]
    return finished["stopped_by"] == "nan" || !isfinite(finished["model_time"])
end

"""
    planned_end(parameters)

Model time (s) a run is meant to reach: the end of its last restart, or else its original simulation_time.
"""
function planned_end(parameters)
    restarts = get(parameters, "restarts", Any[])
    isempty(restarts) && return Float64(parameters["time"]["simulation_time"])
    return parse(Float64, restarts[end]["from_time"]) + parse(Float64, restarts[end]["simulation_time"])
end

# Settings of a run from its parameter file, with the defaults of files that predate each option
run_vertical_mixing(parameters) = Symbol(get(parameters["physics"], "vertical_mixing", "convective_adjustment"))
run_horizontal_mixing(parameters) = Symbol(get(parameters["physics"], "horizontal_mixing", "horizontal"))
run_tke_advection(parameters) = get(parameters["physics"], "tke_advection", true)
run_tke_gm_redi(parameters) = get(parameters["physics"], "tke_gm_redi", true)
run_tidal(parameters) = get(parameters["physics"], "tidal_eccentricity", "nothing") != "nothing"

# Background Prandtl number; older files set the viscosity directly
function run_prandtl(parameters)
    physics = parameters["physics"]
    return haskey(physics, "prandtl") ? Float64(physics["prandtl"]) : physics["ν_vertical"] / physics["κ_vertical"]
end

"""
    run_tidal_parameters(parameters)

A run's `tidal_parameters` from its parameter file, or `nothing` without tidal mixing.
"""
function run_tidal_parameters(parameters)
    run_tidal(parameters) || return nothing
    physics, planet = parameters["physics"], parameters["planet"]
    return tidal_parameters(; rotational_period = planet["rotational_period"], ocean_depth = planet["ocean_depth"],
        planet_radius = planet["planet_radius"], eccentricity = physics["tidal_eccentricity"], Q = physics["tidal_Q"],
        fraction = physics["tidal_fraction"], z_p = physics["tidal_z_p"], Γ = Symbol(physics["tidal_Γ"]),
        prandtl = physics["tidal_prandtl"], κ_max = physics["tidal_κ_max"])
end

"""
    latest_checkpoint(name)

Path of run `name`'s latest checkpoint, `<name>_iteration<N>.jld2`.
"""
function latest_checkpoint(name)
    dir = checkpoint_directory()
    matches = isdir(dir) ? filter(!isnothing, [match(checkpoint_pattern(name), f) for f in readdir(dir)]) : []
    isempty(matches) && error("no checkpoint of $(name) in $(dir)")
    return joinpath(dir, argmax(m -> parse(Int, m[1]), matches).match)
end

function has_checkpoint(name)
    dir = checkpoint_directory()
    return isdir(dir) && any(f -> occursin(checkpoint_pattern(name), f), readdir(dir))
end

function remove_checkpoints!(name)
    dir = checkpoint_directory()
    isdir(dir) || return nothing
    foreach(f -> occursin(checkpoint_pattern(name), f) && rm(joinpath(dir, f)), readdir(dir))
    return nothing
end

"""
    warm_start_source(name)

What run `name` can be warm-started from: its latest checkpoint, or else its 3D snapshot file, whose last frame holds the final state.
"""
function warm_start_source(name)
    has_checkpoint(name) && return latest_checkpoint(name)
    path = joinpath(directory, "$(name).nc")
    isfile(path) || error("$(name) has neither a checkpoint nor a 3D snapshot file")
    return path
end
