# Tidally locked exoplanet ocean model on Oceananigans: ocean_simulation and the pieces it is built from
using Oceananigans
using Oceananigans.Units
using Oceananigans.AbstractOperations: @at, Average
using Oceananigans.Advection: FunctionStencil, OnlySelfUpwinding, divergence_smoothness
using Oceananigans.Architectures: architecture, on_architecture
using Oceananigans.BoundaryConditions: fill_halo_regions!
using Oceananigans.Diagnostics: AdvectiveCFL, hasnan
using Oceananigans.Fields: interpolate, compute!
using Oceananigans.Grids: λnode, φnode, znode
using Oceananigans.Operators: ℑxyᶠᶜᵃ, ℑxyᶜᶠᵃ, ∂zᶜᶜᶠ
using Oceananigans.TurbulenceClosures: IsopycnalSkewSymmetricDiffusivity, DiffusiveFormulation, ExplicitTimeDiscretization,
                                       SmallSlopeIsopycnalTensor, FluxTapering, shear_squaredᶜᶜᶠ
import Oceananigans.TurbulenceClosures: diffusive_flux_x, diffusive_flux_y, diffusive_flux_z
using Oceananigans: UpdateStateCallsite
using NCDatasets
using Statistics
using TOML

const CUDA_AVAILABLE = try
    using CUDA
    CUDA.functional()
catch
    false
end

const AMDGPU_AVAILABLE = !CUDA_AVAILABLE && try
    using AMDGPU
    AMDGPU.functional()
catch
    false
end

const REPO_ROOT = normpath(joinpath(@__DIR__, "..", ".."))
const directory = get(ENV, "EXO_OCEAN_OUTPUT", joinpath(REPO_ROOT, "output"))

include("constants.jl")
include("grid.jl")
include("numerics.jl")
include("tidal_mixing.jl")
include("closures.jl")
include("boundary_conditions.jl")
include("winds/bulk_formula.jl")
include("winds/emulator_wind.jl")
include("winds/pattern_wind.jl")
include("winds/wind_forcing.jl")
include("run_records.jl")
include("warm_start.jl")
include("output.jl")
include("diagnostics.jl")
include("model.jl")

"""
    ocean_simulation(name, rotational_period, ocean_depth, planet_radius, T_day, T_night, simulation_time; kwargs...)

Tidally locked ocean forced by relaxing SST toward a day-night equilibrium (T_day at the substellar point, T_night on the
nightside). `rotational_period` is in Earth days (0 for no rotation). Output goes to `\$EXO_OCEAN_OUTPUT/` (default `output/`), including
`<name>_parameters.toml` with every input of the run.

Keywords:
- `resolution`: grid spacing in degrees, either one number or `(Δlon, Δlat)`; it must divide 360° and 2`max_lat` into whole cells.
- `max_lat`: the grid spans latitudes ±`max_lat` (< 90), with walls there.
- `n_depth`, `use_GPU`: number of vertical levels and architecture.
- `vertical_stretching`: thickness ratio of adjacent vertical cells (√1.2 with 2× `n_depth` halves every default cell).
- `float_type`: precision of the grid, schemes and closures (default Float32, ~10× faster than Float64 on the RTX cards). Float32 rescales the WENO
  momentum divergence smoothness, whose weights otherwise overflow (`advection_schemes`); it matched Float64 within run-to-run differences in spin-ups and
  main stages with the TKE transport off (simulation_speedups.md §12.6–12.8).
- `κ_horizontal`: horizontal tracer diffusivity (m²/s; 0 for none), or with GM-Redi both its eddy-thickness and isopycnal diffusivities.
- `horizontal_mixing`: `:gm_redi` (default; Gent & McWilliams 1990 eddy advection plus Redi 1982 diffusion along isopycnals, slopes
  above 0.01 tapered) or `:horizontal` (diffusion along level surfaces, which mixes across sloping isotherms). A restart keeps its
  run's scheme (`:horizontal` for runs that predate the option), so leave it as `nothing` or pass the same one.
- `tke_advection`, `tke_gm_redi`: whether CATKE's turbulent kinetic energy is advected and mixed by GM-Redi like T (both `false` by default; one Float32
  run with them on went NaN). TKE closures such as NEMO's solve only the vertical terms (Gaspar et al. 1990, JGR 95, 16179; Blanke & Delecluse 1993,
  JPO 23, 1363). A restart keeps its run's settings (`true` for runs that predate the options).
- `κ_vertical`: background vertical tracer diffusivity (m²/s).
- `implicit_vertical_diffusion`: step the background vertical diffusion and viscosity implicitly (default `false`, explicit), which removes the
  0.25 Δz²/κ limit on Δt (see `timestep_cap`); ocean models usually treat vertical diffusion implicitly for this reason (e.g. NEMO, Madec et al. 2019).
- `prandtl`: background Prandtl number, so the background vertical viscosity is `prandtl × κ_vertical` (default 1).
  A restart keeps its run's value (ν/κ for runs that set ν directly), so leave it as
  `nothing` or pass the same one.
- `vertical_mixing`: `:catke` (default; CATKE, Wagner et al. 2025) or `:convective_adjustment`, added to the background. A restart
  keeps its run's scheme (convective adjustment for runs that predate the option), so leave it as `nothing` or pass the same one.
- `tidal_eccentricity`: adds tidal mixing (`kappa_tidal`) on top of the background and `vertical_mixing`; `nothing` (default) has none. The column
  energy is `tidal_fraction` × `tidal_dissipation(rotational_period, tidal_eccentricity, radius, tidal_Q)`, so it scales the mixing with `tidal_Q`.
- `tidal_z_p`: decay height (m) of the Polzin (2009) dissipation profile above the floor; `Inf` for a uniform ϵ. `tidal_Γ`: `:constant` (0.2) or
  `:richardson` (Γ(Ri)). `tidal_prandtl` sets the viscosity as a multiple of the tidal κ, and `tidal_κ_max` caps κ (m²/s). Pass the same ones on a restart.
- `wind_field`: `(lon, lat, t) -> (u_wind, v_wind)` in m/s for a bulk wind stress.
- `emulator_wind`, `surface_pressure`: force with CLERO-emulated winds of the planet whose emulated (T_day, T_night) match this run's at
  surface pressure `surface_pressure` (bar). The wind file is solved by `src/climate/climate_emulator.py` (Python env `\$EXO_EMULATOR_PYTHON`)
  and cached in `\$EXO_OCEAN_OUTPUT/winds/`; errors if no planet matches. Uses the ExoCAM emulator and the nearby M-dwarf mean [Fe/H];
  `wind_stress_scale` multiplies the stress. `emulator_climate = (T_day, T_night)` (°C) solves the wind for that climate instead of the run's,
  e.g. to test the ocean's sensitivity to the assumed atmospheric state; the ocean is still relaxed to the run's `T_day`, `T_night`.
- `function_wind`: force with the closed-form wind in `winds/pattern_wind.jl` instead of the emulator, at surface pressure `surface_pressure` (bar). It needs no planet
  solution, uses an ideal-gas air density and the same bulk stress as `emulator_wind`; `wind_stress_scale` and `wind_current_coupling` apply as for the emulator.
  `air_molar_mass` (kg/mol, default N₂) sets that density; pure N₂ underestimates it for CO₂-rich atmospheres.
- `wind_inflow_only`: with `function_wind`, keep only its terms along the direction to the substellar point (`inflow_wind`), without the tangential flow and jets.
- `added_zonal_wind`, `added_zonal_shape`: with `function_wind`, add a zonal wind of this speed at the equator (m/s, positive eastward) at every longitude, either
  `:balanced` (default; reverses at 23° so the planet feels almost no net torque) or `:one_way` (cos φ); see `with_zonal_wind`.
- `wind_current_coupling`: s_w, how far the emulator's wind follows the ocean surface current (Renault et al. 2016, JPO 46, 1685, eq. 19;
  2020, JAMES 12, e2019MS001715). The stress uses the wind relative to (1 − s_w) × the top-cell current: 1 (default) ignores the
  current (absolute wind), 0 uses the full relative wind, and 0.3 is Renault et al. (2020)'s global mean for a forced ocean.
- `salinity`: carry a passive salinity tracer initialised to this value (`nothing`: temperature only).
- `cfl`, `max_Δt`: advective CFL target and timestep cap (inertial stability).
- `free_surface_cfl`: barotropic wave CFL, which sets the number of free-surface substeps.
- `wall_time_limit`: stop (with a checkpoint) after this many seconds of wall time; `finished.stopped_by` is then `"wall_time"`.
- `save_last`: keep the 3D and surface output for only this last stretch of model time (`nothing`: the whole run); `_section` always covers the whole run.
- `keep_checkpoints`: `false` deletes the run's checkpoints once it finishes normally, keeping them after a NaN or wall-time stop; other runs can warm-start from its 3D snapshots.
- `compress_output`: deflate and byte-shuffle the run's NetCDF files once it finishes.
- `restart`: name of a run to continue from its latest checkpoint for a further `simulation_time` (`simulation_name` must be the same).
  The grid comes from its parameter file (grid keywords and `ocean_depth` are ignored); the clock carries on and output is appended
  to its existing files. Other settings come from this call, so pass the same ones to continue the run unchanged.
- `resume`: with `restart`, run on to the run's planned end (see `planned_end`) instead of a further `simulation_time`, which is ignored;
  used to pick up a run cut off by a job's wall time.
- `warm_start`: name of a run whose latest checkpoint starts this new run (clock at 0, new output files). Its parameter file gives
  the donor grid: on the same grid the state is copied exactly, otherwise T, u, v are interpolated onto this run's grid.
- `initial_snapshot`: name of a run on the same grid whose last 3D snapshot gives T, u, v for a new run with no checkpoint to start from (clock at 0); TKE and
  the free surface start fresh and adjust in the first steps.
- `equilibrium_tol`, `equilibrium_window`: stop at deep equilibrium, when, after the first window, both the Gregory-style projected
  remaining change of volume-mean T and its drift over one more window are below `equilibrium_tol` (°C); see `equilibrium_check`. `nothing` runs for the full `simulation_time`.
- `output_interval`, `snapshot_interval`, `checkpoint_interval`: model time between 3D snapshots, `_section` (zonal-mean lat × z) and
  `_surface` (top-cell lat × lon) snapshots, and checkpoints (`nothing` for none).
"""
function ocean_simulation(simulation_name, rotational_period, ocean_depth, planet_radius, T_day, T_night, simulation_time;
        resolution = 1.0, max_lat = 80, n_depth = 20,
        use_GPU = true, float_type = Float32, vertical_stretching = 1.2,
        κ_horizontal = 1e3, κ_vertical = 1e-4, prandtl = nothing, vertical_mixing = nothing, horizontal_mixing = nothing,
        tke_advection = false, tke_gm_redi = false, implicit_vertical_diffusion = false,
        tidal_eccentricity = nothing, tidal_Q = 84, tidal_fraction = 0.3, tidal_z_p = 500, tidal_Γ = :constant, tidal_prandtl = 1,
        tidal_κ_max = 0.1,
        wind_field = nothing, salinity = nothing,
        emulator_wind = false, function_wind = false, wind_inflow_only = false, added_zonal_wind = 0.0, added_zonal_shape = :balanced,
        surface_pressure = nothing, wind_stress_scale = 1.0,
        wind_current_coupling = 1.0, air_molar_mass = N2_MOLAR_MASS,
        emulator_climate = nothing, cfl = 0.2, max_Δt = nothing, free_surface_cfl = 0.7,
        restart = nothing, resume = false, warm_start = nothing, initial_snapshot = nothing,
        equilibrium_tol = nothing, equilibrium_window = 10 * 365days,
        output_interval = 5 * 365days, snapshot_interval = 36.5days, checkpoint_interval = nothing, wall_time_limit = Inf,
        save_last = nothing, keep_checkpoints = true, compress_output = false)
    # every argument, then the settings derived from them
    arguments = NamedTuple(Base.@locals())
    @info "Setting up simulation $(simulation_name)..."
    s = run_settings(arguments)
    check_wind_options(s)
    s = merge(s, (; wind_file = solve_wind_file(s)))

    (; model, relaxation, tidal_κ, halo, arch) = build_model(s)
    regrid, donor_parameters = initialise_state!(model, s)

    simulation = Simulation(model, Δt = INITIAL_Δt, stop_time = simulation_time, wall_time_limit = Float64(wall_time_limit))
    isnothing(s.tidal) || add_tidal_κ_callback!(simulation, s.tidal, tidal_κ)
    restore_warm_start!(simulation, s, donor_parameters, regrid)
    isnothing(restart) && write_parameters(simulation_name, parameter_record(s; halo, arch, regrid))

    heat_capacity = rho_seawater * cp_seawater * s.ocean_depth
    equilibrium = isnothing(equilibrium_tol) ? nothing : equilibrium_check(equilibrium_tol, equilibrium_window, heat_capacity)
    add_progress_callbacks!(simulation, relaxation; cfl, s.max_Δt, equilibrium)
    add_run_output_writers!(simulation, s)

    # after the writers exist, so their schedules are restored too
    isnothing(restart) || continue_run!(simulation, s) || return nothing

    @info "Simulation setup complete. Starting the run..."
    run!(simulation)
    finish_run!(simulation, s)
    return nothing
end

"""
    run_settings(o)

The settings of an `ocean_simulation` call from its arguments `o`, after checking them: the grid (a restart's from its parameter file),
the mixing schemes and Prandtl number (a restart's own), the timestep cap and the tidal parameters.
"""
function run_settings(o)
    check_start_options(o)

    if isnothing(o.restart)
        0 < o.max_lat < 90 || error("max_lat must be between 0 and 90 (the grid's walls are at ±max_lat), got $(o.max_lat)")
        Δlon, Δlat = o.resolution isa Tuple ? o.resolution : (o.resolution, o.resolution)
        grid = (; n_lon = grid_cells(360, Δlon, "longitude"), n_lat = grid_cells(2o.max_lat, Δlat, "latitude"))
        inherited = (; o.vertical_mixing, o.horizontal_mixing, o.prandtl, o.tke_advection, o.tke_gm_redi)
    else
        parameters = read_parameters(o.restart)
        g = donor_grid(parameters)
        grid = (; g.n_lon, g.n_lat, g.n_depth, g.ocean_depth, g.max_lat, g.vertical_stretching, g.float_type,
            resolution = (360 / g.n_lon, 2g.max_lat / g.n_lat))
        inherited = restart_settings(o, parameters)
    end
    o = merge(o, grid)

    vertical_mixing = Symbol(something(inherited.vertical_mixing, :catke))
    horizontal_mixing = Symbol(something(inherited.horizontal_mixing, :gm_redi))
    prandtl = Float64(something(inherited.prandtl, 1))
    max_Δt = something(o.max_Δt, default_max_Δt(o.rotational_period, o.max_lat))
    tidal = isnothing(o.tidal_eccentricity) ? nothing :
            tidal_parameters(; o.rotational_period, o.ocean_depth, o.planet_radius, eccentricity = o.tidal_eccentricity, Q = o.tidal_Q,
        fraction = o.tidal_fraction, z_p = o.tidal_z_p, Γ = Symbol(o.tidal_Γ), prandtl = o.tidal_prandtl,
        κ_max = o.tidal_κ_max)

    s = merge(o,
        (; vertical_mixing, horizontal_mixing, prandtl, ν_vertical = prandtl * o.κ_vertical, inherited.tke_advection,
            inherited.tke_gm_redi, max_Δt, tidal, halo = nothing))
    warn_tke_options(s)
    return s
end

# Errors on incompatible ways of starting a run
function check_start_options(o)
    isnothing(o.restart) || isnothing(o.warm_start) || error("pass either restart or warm_start, not both")
    isnothing(o.initial_snapshot) || (isnothing(o.restart) && isnothing(o.warm_start)) ||
        error("initial_snapshot starts a new run, so it can't go with restart or warm_start")
    isnothing(o.restart) || o.restart == o.simulation_name ||
        error("restart continues the run named $(o.restart), so simulation_name must be the same")
    !o.resume || !isnothing(o.restart) || error("resume continues a run, so it needs restart")
    isnothing(o.warm_start) || o.warm_start != o.simulation_name ||
        error("a warm start writes a new run, so simulation_name must differ from $(o.warm_start)")
    return nothing
end

"""
    restart_settings(o, parameters)

The mixing settings a restart keeps from its run's parameter file; errors if the call `o` asks for different ones.
"""
function restart_settings(o, parameters)
    vertical_mixing = run_vertical_mixing(parameters)
    isnothing(o.vertical_mixing) || Symbol(o.vertical_mixing) == vertical_mixing ||
        error("$(o.restart) ran with vertical_mixing = :$(vertical_mixing), so it can't continue with :$(o.vertical_mixing)")

    horizontal_mixing = run_horizontal_mixing(parameters)
    isnothing(o.horizontal_mixing) || Symbol(o.horizontal_mixing) == horizontal_mixing ||
        error("$(o.restart) ran with horizontal_mixing = :$(horizontal_mixing), so it can't continue with :$(o.horizontal_mixing)")

    prandtl = run_prandtl(parameters)
    isnothing(o.prandtl) || isapprox(o.prandtl, prandtl; rtol = 1e-6) ||
        error("$(o.restart) ran with prandtl = $(prandtl), so it can't continue with $(o.prandtl)")

    return (; vertical_mixing, horizontal_mixing, prandtl, tke_advection = run_tke_advection(parameters),
        tke_gm_redi = run_tke_gm_redi(parameters))
end

function warn_tke_options(s)
    catke = s.vertical_mixing == :catke
    !catke && !(s.tke_advection && s.tke_gm_redi) && @warn "tke_advection and tke_gm_redi only apply to CATKE; ignoring them"
    catke && s.float_type == Float32 && (s.tke_advection || s.tke_gm_redi) &&
        @warn "A Float32 run with CATKE's TKE advected and GM-mixed went NaN after ~4 yr (simulation_speedups.md §12.7); " *
              "Float32 is validated with both off"
    return nothing
end

"""
    initialise_state!(model, s)

Set the model's initial state: from `s.initial_snapshot`, a regridded or snapshot warm start, or T = T_night for a new run; a same-grid
checkpoint is restored later by `restore_warm_start!`. Returns whether the warm start is regridded, and the donor's parameter file.
"""
function initialise_state!(model, s)
    donor_parameters = isnothing(s.warm_start) ? nothing : read_parameters(s.warm_start)
    this_grid = (; s.n_lon, s.n_lat, s.n_depth, ocean_depth = Float64(s.ocean_depth), s.max_lat, s.vertical_stretching, s.float_type)
    regrid = !isnothing(s.warm_start) && !same_grid(donor_grid(donor_parameters), this_grid)

    if !isnothing(s.initial_snapshot)
        @info "Starting from the last 3D snapshot of $(s.initial_snapshot)"
        set_from_snapshot!(model, s.initial_snapshot)
    elseif regrid
        source = warm_start_source(s.warm_start)
        @info "Warm-starting from $(source), regridded from $(donor_grid(donor_parameters))"
        regrid_warm_start!(model, source, donor_parameters; s.planet_radius, s.T_night)
    elseif !isnothing(s.warm_start) && !has_checkpoint(s.warm_start)
        @info "Warm-starting from the last 3D snapshot of $(s.warm_start) on the same grid"
        set_from_snapshot!(model, s.warm_start)
    elseif isnothing(s.restart) && isnothing(s.warm_start)
        set!(model, T = s.T_night)
    end

    isnothing(s.salinity) || set!(model, S = s.salinity)
    return regrid, donor_parameters
end

no_salinity(s) = isnothing(s.salinity) ? (:S,) : ()

"""
    restore_warm_start!(simulation, s, donor_parameters, regrid)

Restore the checkpoint of a warm start on the same grid, with the clock reset; a new mixing scheme starts its own TKE and diffusivities.
"""
function restore_warm_start!(simulation, s, donor_parameters, regrid)
    !isnothing(s.warm_start) && !regrid && has_checkpoint(s.warm_start) || return nothing

    checkpoint = latest_checkpoint(s.warm_start)
    @info "Warm-starting from $(checkpoint) on the same grid"
    new_vertical = run_vertical_mixing(donor_parameters) != s.vertical_mixing
    new_closure = new_vertical || run_horizontal_mixing(donor_parameters) != s.horizontal_mixing ||
                  run_tidal(donor_parameters) != !isnothing(s.tidal)
    restore_checkpoint!(simulation, checkpoint; drop = (no_salinity(s)..., (new_vertical ? (:e,) : ())...), new_closure,
        reset_clock = true)
    return nothing
end

"""
    parameter_record(s; halo, arch, regrid)

Every input of a new run with settings `s`, by section, for `write_parameters`.
"""
function parameter_record(s; halo, arch, regrid)
    planet = (; s.rotational_period, s.ocean_depth, s.planet_radius, s.T_day, s.T_night)
    grid = (; s.resolution, s.n_lon, s.n_lat, s.n_depth, s.ocean_depth, s.max_lat, s.vertical_stretching, s.float_type, halo,
        z_faces = first(ocean_z_faces(s.ocean_depth, s.n_depth; r = s.vertical_stretching)), s.use_GPU, architecture = string(arch))
    physics = (; advection = "weno5", weno_divergence_scale = s.float_type == Float32 ? DIVERGENCE_SCALE : nothing, s.tke_advection,
        s.tke_gm_redi, s.implicit_vertical_diffusion, s.κ_horizontal, horizontal_mixing = string(s.horizontal_mixing), s.κ_vertical,
        s.prandtl, s.ν_vertical, vertical_mixing = string(s.vertical_mixing),
        s.tidal_eccentricity, s.tidal_Q, s.tidal_fraction, s.tidal_z_p, tidal_Γ = string(s.tidal_Γ), s.tidal_prandtl, s.tidal_κ_max,
        heat_exchange_coefficient = Q_surface, C_Bottom_Drag, s.salinity,
        wind_field = isnothing(s.wind_field) ? nothing : "custom function", s.emulator_wind, s.function_wind, s.surface_pressure,
        s.wind_file, s.wind_stress_scale, s.wind_current_coupling, air_molar_mass = s.function_wind ? s.air_molar_mass : nothing,
        emulator_climate = isnothing(s.emulator_climate) ? nothing : collect(Float64, s.emulator_climate))
    s.wind_inflow_only && (physics = merge(physics, (; s.wind_inflow_only)))
    s.added_zonal_wind == 0 || (physics = merge(physics, (; s.added_zonal_wind, added_zonal_shape = string(s.added_zonal_shape))))
    time = (; s.simulation_time, s.cfl, s.max_Δt, s.free_surface_cfl, s.equilibrium_tol, s.equilibrium_window, s.output_interval,
        s.snapshot_interval, s.checkpoint_interval, s.save_last, s.keep_checkpoints, s.compress_output)
    warm_start = (; donor = s.warm_start, regridded = regrid, s.initial_snapshot,
        checkpoint = isnothing(s.warm_start) ? nothing : warm_start_source(s.warm_start))
    return (; planet, grid, physics, time, warm_start)
end

"""
    add_run_output_writers!(simulation, s)

The run's output writers, appending to a restarted run's files; `s.save_last` keeps the 3D and surface output for the end of the run only.
"""
function add_run_output_writers!(simulation, s)
    run_end = isnothing(s.restart) ? s.simulation_time : s.resume ? planned_end(read_parameters(s.restart)) : nothing
    !isnothing(s.save_last) && isnothing(run_end) && @warn "save_last is ignored when extending a finished run; saving all its output"
    save_times = isnothing(s.save_last) || isnothing(run_end) ? nothing : (run_end, s.save_last)

    add_output_writers!(simulation, s.simulation_name; s.output_interval, s.snapshot_interval, s.checkpoint_interval,
        global_attributes = wind_attributes(s), append = !isnothing(s.restart), save_times)
    return nothing
end

"""
    continue_run!(simulation, s)

Restore a restarted run's latest checkpoint and set its stop time: a further `s.simulation_time`, or with `s.resume` the run's planned end.
Returns `false`, having marked the run finished, if a resumed run has already reached its planned end.
"""
function continue_run!(simulation, s)
    checkpoint = latest_checkpoint(s.restart)
    restore_checkpoint!(simulation, checkpoint; drop = no_salinity(s), reset_clock = false)
    t₀ = simulation.model.clock.time

    simulation_time = s.simulation_time
    if s.resume
        simulation_time = planned_end(read_parameters(s.restart)) - t₀
        # cut off after its last checkpoint
        simulation_time > 0 || (record_finished!(s.simulation_name, Float64(t₀), "stop_time"); return false)
    end

    simulation.stop_time = t₀ + simulation_time
    @info "Restarting from $(checkpoint) at $(prettytime(t₀)) for a further $(prettytime(simulation_time))"
    record_restart!(s.simulation_name, (; checkpoint, from_time = simulation.model.clock.time, simulation_time))
    return true
end

"""
    finish_run!(simulation, s)

Record how the run stopped. After a NaN it keeps the last good checkpoint; otherwise it writes a final checkpoint and 3D snapshot, and
compresses the output and removes the checkpoints as `s` asks (not after a wall-time stop, which will be resumed).
"""
function finish_run!(simulation, s)
    name, model = s.simulation_name, simulation.model
    t = model.clock.time

    # the NaN checker stopped it
    if !isfinite(t) || hasnan(model.velocities.u) || hasnan(model.tracers.T)
        record_finished!(name, Float64(t), "nan")
        @error "$(name) blew up (NaN) at $(prettytime(t)); its latest checkpoint is " *
               "$(has_checkpoint(name) ? latest_checkpoint(name) : "none")"
        return nothing
    end

    stopped_by = t >= simulation.stop_time ? "stop_time" : simulation.run_wall_time >= s.wall_time_limit ? "wall_time" : "equilibrium"
    remove_checkpoints = !s.keep_checkpoints && stopped_by != "wall_time"
    isnothing(s.checkpoint_interval) || remove_checkpoints || Oceananigans.OutputWriters.checkpoint(simulation)
    write_final_snapshot!(simulation)
    s.compress_output && stopped_by != "wall_time" && compress_run_output!(simulation, name)
    remove_checkpoints && remove_checkpoints!(name)

    record_finished!(name, Float64(t), stopped_by)
    @info "Simulation finished successfully!"
    return nothing
end
