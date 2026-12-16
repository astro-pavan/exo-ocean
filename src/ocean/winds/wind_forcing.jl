# The choice of wind forcing: none, a prescribed wind_field, the CLERO emulator, or the closed-form function wind

"""
    check_wind_options(s)

Errors on incompatible wind settings in `s` (as `run_settings`).
"""
function check_wind_options(s)
    if s.emulator_wind
        isnothing(s.surface_pressure) && error("emulator_wind = true needs surface_pressure (bar)")
        isnothing(s.wind_field) || error("pass either wind_field or emulator_wind, not both")
        s.rotational_period > 0 || error("emulator_wind needs a rotating, tidally locked planet (rotational_period > 0)")
    end
    isnothing(s.emulator_climate) || s.emulator_wind || error("emulator_climate needs emulator_wind = true")

    if s.function_wind
        s.emulator_wind && error("pass either emulator_wind or function_wind, not both")
        isnothing(s.surface_pressure) && error("function_wind = true needs surface_pressure (bar)")
        isnothing(s.wind_field) || error("pass either wind_field or function_wind, not both")
        s.rotational_period > 0 || error("function_wind needs a rotating, tidally locked planet (rotational_period > 0)")
        s.T_day > s.T_night || error("function_wind needs T_day > T_night")
    end

    s.wind_inflow_only && !s.function_wind && error("wind_inflow_only needs function_wind = true")
    s.added_zonal_wind == 0 || s.function_wind || error("added_zonal_wind needs function_wind = true")
    haskey(ZONAL_WIND_SHAPES, s.added_zonal_shape) ||
        error("added_zonal_shape must be one of $(keys(ZONAL_WIND_SHAPES)), got $(repr(s.added_zonal_shape))")
    s.wind_current_coupling == 1 || s.emulator_wind || s.function_wind ||
        error("wind_current_coupling needs emulator_wind or function_wind")
    return nothing
end

"""
    solve_wind_file(s)

The CLERO wind file of an `emulator_wind` run, solved for `s.emulator_climate` or else the run's (T_day, T_night); `nothing` otherwise.
Call it before building the grid, so the emulator's GPU job has released its memory.
"""
function solve_wind_file(s)
    s.emulator_wind || return nothing
    return emulator_wind_file(s.rotational_period, something(s.emulator_climate, (s.T_day, s.T_night))..., s.surface_pressure)
end

"""
    wind_stress_forcing(s, grid)

Top stress of the run (see `velocity_boundary_conditions`) from the settings `s`: the function wind, the emulator wind in `s.wind_file`,
or `nothing` for none or a prescribed `wind_field`.
"""
function wind_stress_forcing(s, grid)
    if s.function_wind
        return pattern_wind_stress(s.T_day, s.T_night, s.surface_pressure, s.rotational_period, grid; scale = s.wind_stress_scale,
            coupling = s.wind_current_coupling, molar_mass = s.air_molar_mass, inflow_only = s.wind_inflow_only,
            zonal_wind = s.added_zonal_wind, zonal_shape = s.added_zonal_shape)
    end
    isnothing(s.wind_file) && return nothing
    return emulator_wind_stress(s.wind_file, grid; P_rot = s.rotational_period, scale = s.wind_stress_scale,
        coupling = s.wind_current_coupling)
end

"""
    wind_attributes(s)

Provenance of the run's wind for the NetCDF global attributes; empty without the emulator or function wind.
"""
function wind_attributes(s)
    if s.function_wind
        return pattern_wind_attributes(s.surface_pressure, s.T_day, s.T_night, s.wind_stress_scale, s.wind_current_coupling;
            molar_mass = s.air_molar_mass, inflow_only = s.wind_inflow_only, zonal_wind = s.added_zonal_wind,
            zonal_shape = s.added_zonal_shape)
    end
    isnothing(s.wind_file) && return Dict()
    return emulator_attributes(s.wind_file, s.wind_stress_scale, s.wind_current_coupling)
end
