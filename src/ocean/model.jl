# The ocean model of a run, built from its settings: those of an ocean_simulation call (run_settings) or of a parameter file

const REFERENCE_SALINITY = 35.0    # g/kg, constant salinity of runs without a salinity tracer

"""
    build_model(s; extra_tracers = ())

The `HydrostaticFreeSurfaceModel` of a run with settings `s` (as `run_settings` or `settings_from_parameters`), with passive tracers
`extra_tracers` added after T (and S). Every scheme and closure is built at the grid's precision. Returns `(; model, relaxation,
tidal_κ, halo, arch)`: the SST restoring parameters, the stored tidal κ field (`nothing` without tidal mixing), the grid's halo and the
architecture.
"""
function build_model(s; extra_tracers = ())
    # constructors default to Oceananigans.defaults.FloatType
    arch = select_architecture(s.use_GPU)
    Oceananigans.defaults.FloatType = s.float_type
    momentum, tracers_adv = advection_schemes(s.float_type)

    tracer_names = ((isnothing(s.salinity) ? (:T,) : (:T, :S))..., extra_tracers...)
    tke_advected = s.vertical_mixing != :catke || s.tke_advection
    tracer_advection = tke_advected ? tracers_adv : (; (t => tracers_adv for t in tracer_names)..., e = nothing)

    # tidal mixing needs no more halo
    halo_closure = ocean_closure(; s.κ_horizontal, s.κ_vertical, s.prandtl, s.vertical_mixing, s.horizontal_mixing)
    halo = something(s.halo, required_halo(momentum, tracers_adv, halo_closure))
    grid = ocean_grid(arch; s.n_lon, s.n_lat, s.n_depth, s.ocean_depth, s.planet_radius, halo, s.float_type,
        r = s.vertical_stretching, s.max_lat)

    tidal_κ = isnothing(s.tidal) ? nothing : Field{Center, Center, Face}(grid)
    tidal = isnothing(s.tidal) ? nothing : (; κ = tidal_κ, s.tidal.prandtl)
    closure = ocean_closure(; s.κ_horizontal, s.κ_vertical, s.prandtl, s.vertical_mixing, s.horizontal_mixing, tidal, s.tke_gm_redi,
        tracers = tracer_names, s.implicit_vertical_diffusion)

    rotation_rate = s.rotational_period == 0 ? 0 : omega_Earth / s.rotational_period
    eos = LinearEquationOfState(thermal_expansion = THERMAL_EXPANSION, haline_contraction = 0.0)
    buoyancy = isnothing(s.salinity) ? SeawaterBuoyancy(equation_of_state = eos, constant_salinity = REFERENCE_SALINITY) :
               SeawaterBuoyancy(equation_of_state = eos)

    u_bcs, v_bcs = velocity_boundary_conditions(s.wind_field, wind_stress_forcing(s, grid))
    FT = s.float_type
    relaxation = (; T_day = FT(s.T_day), T_night = FT(s.T_night), W = FT(Q_surface / (rho_seawater * cp_seawater)))
    T_bcs = FieldBoundaryConditions(top = FluxBoundaryCondition(surface_relaxation, discrete_form = true, parameters = relaxation))

    model = HydrostaticFreeSurfaceModel(grid;
        momentum_advection = momentum,
        tracer_advection,
        coriolis = HydrostaticSphericalCoriolis(; rotation_rate),
        buoyancy,
        tracers = tracer_names,
        closure,
        free_surface = SplitExplicitFreeSurface(grid; cfl = s.free_surface_cfl, fixed_Δt = s.max_Δt),
        boundary_conditions = (; u = u_bcs, v = v_bcs, T = T_bcs))
    Oceananigans.defaults.FloatType = Float64
    return (; model, relaxation, tidal_κ, halo, arch)
end

# A value from a parameter file, where `nothing` is written as "nothing"
toml_nothing(x) = x == "nothing" ? nothing : x

# Wind file of a run, also when it was recorded on another machine
resolve_wind_file(path) = isfile(path) ? path : joinpath(directory, "winds", basename(path))

"""
    settings_from_parameters(p)

The `build_model` settings of a run from its parameter file `p`, with the defaults of files that predate each option. Errors for a
custom `wind_field`, which isn't recorded.
"""
function settings_from_parameters(p)
    planet, physics, time = p["planet"], p["physics"], p["time"]
    get(physics, "wind_field", "nothing") == "nothing" ||
        error("$(p["run"]["name"]) used a custom wind_field, which isn't recorded")

    emulator_wind = get(physics, "emulator_wind", false)
    wind_file = emulator_wind ? resolve_wind_file(physics["wind_file"]) : nothing
    grid = donor_grid(p)
    return (; grid.n_lon, grid.n_lat, grid.n_depth, grid.ocean_depth, grid.max_lat, grid.vertical_stretching, grid.float_type,
        grid.halo, use_GPU = true, planet_radius = planet["planet_radius"], rotational_period = planet["rotational_period"],
        T_day = planet["T_day"], T_night = planet["T_night"], κ_horizontal = physics["κ_horizontal"],
        κ_vertical = physics["κ_vertical"], prandtl = run_prandtl(p), vertical_mixing = run_vertical_mixing(p),
        horizontal_mixing = run_horizontal_mixing(p), tke_advection = run_tke_advection(p), tke_gm_redi = run_tke_gm_redi(p),
        implicit_vertical_diffusion = get(physics, "implicit_vertical_diffusion", false), tidal = run_tidal_parameters(p),
        salinity = toml_nothing(get(physics, "salinity", "nothing")), wind_field = nothing, emulator_wind, wind_file,
        function_wind = get(physics, "function_wind", false), surface_pressure = toml_nothing(get(physics, "surface_pressure", "nothing")),
        wind_inflow_only = get(physics, "wind_inflow_only", false), added_zonal_wind = get(physics, "added_zonal_wind", 0.0),
        added_zonal_shape = Symbol(get(physics, "added_zonal_shape", "balanced")), wind_stress_scale = get(physics, "wind_stress_scale", 1.0),
        wind_current_coupling = get(physics, "wind_current_coupling", 1.0),
        air_molar_mass = something(toml_nothing(get(physics, "air_molar_mass", "nothing")), N2_MOLAR_MASS),
        free_surface_cfl = get(time, "free_surface_cfl", 0.7), max_Δt = time["max_Δt"], cfl = time["cfl"])
end
