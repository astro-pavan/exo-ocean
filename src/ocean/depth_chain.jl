include("tree_sweep.jl")

# ocean_simulation keywords as recorded in a parameter file's sections; tidal_Γ and the mixing schemes are stored as strings of symbols
const CHAIN_GRID_KEYS = ("resolution", "n_depth", "max_lat", "vertical_stretching", "use_GPU")
const CHAIN_PHYSICS_KEYS = ("κ_horizontal", "κ_vertical", "prandtl", "tke_advection", "tke_gm_redi", "implicit_vertical_diffusion", "tidal_eccentricity",
                            "tidal_Q", "tidal_fraction", "tidal_z_p", "tidal_prandtl", "tidal_κ_max", "emulator_wind", "function_wind", "surface_pressure",
                            "wind_inflow_only", "added_zonal_wind", "wind_stress_scale", "wind_current_coupling", "air_molar_mass", "emulator_climate")
const CHAIN_SYMBOL_KEYS = ("vertical_mixing", "horizontal_mixing", "tidal_Γ", "added_zonal_shape")
const CHAIN_TIME_KEYS = ("cfl", "max_Δt", "free_surface_cfl", "equilibrium_tol", "equilibrium_window", "output_interval", "snapshot_interval",
                         "checkpoint_interval", "save_last", "keep_checkpoints", "compress_output")
const CHAIN_OLD_DEFAULTS = Dict("tke_advection" => true, "tke_gm_redi" => true, "horizontal_mixing" => "horizontal")    # files from before these options
const SPIN_UP_OVERRIDES = (:resolution, :max_Δt, :simulation_time, :equilibrium_tol, :equilibrium_window, :output_interval, :snapshot_interval,
                           :checkpoint_interval, :save_last, :keep_checkpoints, :compress_output)

"""
    run_params(name)

The `simulation` params (name, planet, `simulation_time` and `ocean_simulation` keywords) that reproduce run `name` from its parameter file.
Errors on settings it can't reproduce (a custom `wind_field`, salinity), so nothing is silently dropped.
"""
function run_params(name)
    p = read_parameters(name)
    planet, grid, physics, time = p["planet"], p["grid"], p["physics"], p["time"]
    get(physics, "wind_field", "nothing") == "nothing" || error("$(name) used a custom wind_field, which a parameter file can't reproduce")
    get(physics, "salinity", "nothing") == "nothing" || error("$(name) used salinity, which run_params doesn't reproduce")
    value(x) = x == "nothing" ? nothing : x isa Vector ? Tuple(x) : x
    kw = Dict{Symbol, Any}(:float_type => Dict("Float32" => Float32, "Float64" => Float64)[grid["float_type"]])
    foreach(k -> haskey(grid, k) && (kw[Symbol(k)] = value(grid[k])), CHAIN_GRID_KEYS)
    for k in CHAIN_PHYSICS_KEYS
        v = haskey(physics, k) ? value(physics[k]) : get(CHAIN_OLD_DEFAULTS, k, nothing)
        isnothing(v) || (kw[Symbol(k)] = v)    # unset keys keep ocean_simulation's defaults
    end
    for k in CHAIN_SYMBOL_KEYS
        v = value(get(physics, k, get(CHAIN_OLD_DEFAULTS, k, "nothing")))
        isnothing(v) || (kw[Symbol(k)] = Symbol(v))
    end
    foreach(k -> haskey(time, k) && (kw[Symbol(k)] = value(time[k])), CHAIN_TIME_KEYS)
    return (; name, rotational_period = planet["rotational_period"], ocean_depth = planet["ocean_depth"], T_day = planet["T_day"],
            T_night = planet["T_night"], planet_radius = planet["planet_radius"], simulation_time = time["simulation_time"], kw...)
end

spin_up_overrides(p) = NamedTuple(k => p[k] for k in SPIN_UP_OVERRIDES if haskey(p, k))    # a spin-up's own settings from its `run_params`

# Levels with the same top cell as `p` (same stretching) at depth D; a 1 km, 16-level grid gives 20, 23 and 27 levels at 2, 4 and 8 km
function levels_for(D, p)
    r = get(p, :vertical_stretching, 1.2)
    top = last(ocean_z_faces(p.ocean_depth, p.n_depth; r))
    return round(Int, log(1 + D * (r - 1) / top) / log(r))
end

"""
    depth_chain(previous, depths; name = D -> "<previous>_D<D>m", keep_top_cell = true, fixed_flux_limit = true, stages = :all)

Rerun the finished run `previous` at each ocean depth in `depths` (m), in the order given, each warm-started from the run before it at the previous
depth: `previous`'s own spin-up (`<previous>_spinup`) for the first, then each new depth's spin-up. Every run copies `previous`'s settings from its
parameter file, and its spin-up copies `<previous>_spinup`'s (or `SPIN_UP` at `previous`'s numerics if it had none), so only the depth changes.

- `name(D)`: each new run's name; its spin-up is `name(D) * "_spinup"`.
- `keep_top_cell`: add levels so every depth keeps `previous`'s top cell (see `levels_for`); otherwise `n_depth` stays the same.
- `fixed_flux_limit`: scale the spin-up's `equilibrium_tol` by `previous`'s depth / D, so the equilibrium test's surface heat-flux limit stays the same.
- `stages`: `:all` runs each depth's spin-up then main stage; `:spin_ups` and `:mains` split the chain between two processes started together,
  as in `tree_sweep`.

Rerunning skips finished stages and resumes cut-off ones. A spin-up that blows up or doesn't finish ends the chain. Returns each run's name and status.
`depth_chain("constkappa1km_Tday10_P30_wind2bar_kv1e-4", [2000.0, 4000.0, 8000.0]; name = D -> "constkappa\$(round(Int, D / 1000))km_Tday10_P30_wind2bar_kv1e-4")`
"""
function depth_chain(previous, depths; name = D -> "$(previous)_D$(round(Int, D))m", keep_top_cell = true, fixed_flux_limit = true, stages = :all)
    stages in (:all, :spin_ups, :mains) || error("stages must be :all, :spin_ups or :mains, got $(repr(stages))")
    previous = replace(previous, r"_spinup$" => "")
    is_finished(previous) && !blew_up(previous) || error("$(previous) hasn't finished cleanly, so it can't start a depth chain")
    main0 = run_params(previous)
    has_spin_up = isfile(parameter_file(previous * "_spinup"))
    first_donor = has_spin_up ? previous * "_spinup" : previous
    usable_spin_up(first_donor) || error("$(first_donor) has no usable final state")
    spin0 = has_spin_up ? run_params(first_donor) : merge(SPIN_UP, (; max_Δt = timestep_cap(main0, SPIN_UP.resolution),
                                                                      equilibrium_tol = EQUILIBRIUM_TOL * (main0.T_day - main0.T_night)))
    D0 = main0.ocean_depth
    any(==(D0), depths) && @warn "Skipping depth $(D0) m: it is $(previous)'s own"
    chain = filter(!=(D0), collect(Float64, depths))

    function settings(D)
        n_depth = keep_top_cell ? levels_for(D, main0) : main0.n_depth
        main = merge(SWEEP_STORAGE, main0, (; name = name(D), ocean_depth = D, n_depth))
        spin_up = spin_up_overrides(spin0)
        if fixed_flux_limit && !isnothing(get(spin_up, :equilibrium_tol, nothing))
            spin_up = merge(spin_up, (; equilibrium_tol = spin_up.equilibrium_tol * D0 / D))
        end
        return main, spin_up
    end
    plan = [(; name = name(D), point = D, parent = i == 1 ? nothing : name(chain[i - 1])) for (i, D) in enumerate(chain)]
    donor(i) = i == 1 ? first_donor : plan[i - 1].name * "_spinup"

    function attempt(i, which)
        node = plan[i]
        try
            main, spin_up = settings(node.point)
            simulation(main, spin_up, donor(i); spin_up_name = node.name * "_spinup", stages = which)
            spin_up_name = node.name * "_spinup"
            return :main in which ? run_status(node.name, spin_up_name) : blew_up(spin_up_name) ? "spin-up blew up" : is_finished(spin_up_name) ? "spin-up ok" : "spin-up unfinished"
        catch err
            @error "Depth chain: $(node.name) failed" exception = (err, catch_backtrace())
            return "error"
        end
    end

    marker = joinpath(directory, "$(name(last(chain)))_depth_chain_spin_ups_finished")    # tells the main-stage worker that no more spin-ups are coming
    stages == :mains && return main_stage_worker(plan, node -> attempt(findfirst(n -> n.name == node.name, plan), (:main,)); marker)
    stages == :spin_ups && rm(marker; force = true)
    statuses = Pair{String, String}[]
    which = stages == :all ? (:spin_up, :main) : (:spin_up,)
    for i in eachindex(plan)
        @info "Depth chain: $(plan[i].name) at $(plan[i].point) m ($(i) of $(length(plan))), warm start $(donor(i))"
        if i > 1 && !usable_spin_up(donor(i))
            @error "Depth chain: stopping at $(plan[i].name), since $(donor(i)) has no usable final state"
            append!(statuses, [node.name => "blocked" for node in plan[i:end]])
            break
        end
        push!(statuses, plan[i].name => attempt(i, which))
    end
    stages == :spin_ups && touch(marker)
    foreach(s -> @info("$(s.first): $(s.second)"), statuses)
    return statuses
end
