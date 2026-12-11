# Surface and bottom boundary conditions: SST restoring, wind stress and quadratic bottom drag

@inline function bottom_drag_u(i, j, grid, clock, fields)
    u = @inbounds fields.u[i, j, 1]
    v = @inbounds fields.v[i, j, 1]
    return -oftype(u, C_Bottom_Drag) * u * sqrt(u^2 + v^2)
end

@inline function bottom_drag_v(i, j, grid, clock, fields)
    u = @inbounds fields.u[i, j, 1]
    v = @inbounds fields.v[i, j, 1]
    return -oftype(v, C_Bottom_Drag) * v * sqrt(u^2 + v^2)
end

# Quadratic bulk wind stress from p.wind_field(lon, lat, t) -> (u_wind, v_wind) in m/s
@inline function wind_stress_u(lon, lat, t, p)
    u_wind, v_wind = p.wind_field(lon, lat, t)
    return -rho_air * C_D_wind * sqrt(u_wind^2 + v_wind^2) * u_wind / rho_seawater
end

@inline function wind_stress_v(lon, lat, t, p)
    u_wind, v_wind = p.wind_field(lon, lat, t)
    return -rho_air * C_D_wind * sqrt(u_wind^2 + v_wind^2) * v_wind / rho_seawater
end

# Bulk stress from the 10 m wind relative to α = 1 − s_w of the top-cell current (p from bulk_wind_forcing)
@inline function current_feedback_stress_u(i, j, grid, clock, fields, p)
    k = grid.Nz
    Ux = @inbounds p.Ux_u[i, j] - p.α * fields.u[i, j, k]
    Uy = @inbounds p.Uy_u[i, j] - p.α * ℑxyᶠᶜᵃ(i, j, k, grid, fields.v)
    return @inbounds bulk_stress(Ux, Uy, p.ρ_u[i, j], Ux, p.scale)
end

@inline function current_feedback_stress_v(i, j, grid, clock, fields, p)
    k = grid.Nz
    Ux = @inbounds p.Ux_v[i, j] - p.α * ℑxyᶜᶠᵃ(i, j, k, grid, fields.u)
    Uy = @inbounds p.Uy_v[i, j] - p.α * fields.v[i, j, k]
    return @inbounds bulk_stress(Ux, Uy, p.ρ_v[i, j], Uy, p.scale)
end

"""
    equilibrium_temperature(λ, φ, p)

Day-night equilibrium SST (°C) at longitude `λ` and latitude `φ` (radians): `p.T_day` at the substellar point, falling as cos λ cos φ
to `p.T_night` at the terminator and on the nightside.
"""
@inline equilibrium_temperature(λ, φ, p) = p.T_night + (p.T_day - p.T_night) * max(zero(λ), cos(λ) * cos(φ))

# Relax SST toward the day-night equilibrium with a fixed piston velocity p.W = Q_surface / ρc_p (Haney 1971); a positive flux cools
@inline function surface_relaxation(i, j, grid, clock, fields, p)
    k = grid.Nz
    λ = λnode(i, j, k, grid, Center(), Center(), Center()) * π / 180
    φ = φnode(i, j, k, grid, Center(), Center(), Center()) * π / 180
    T = @inbounds fields.T[i, j, k]
    return p.W * (T - equilibrium_temperature(λ, φ, p))
end

"""
    velocity_boundary_conditions(wind_field, wind_stress = nothing)

u and v boundary conditions: quadratic bottom drag, and at the top either the stress arrays `wind_stress = (τx, τy)` (kinematic, at u- and
v-points), the current-feedback parameters of `bulk_wind_forcing`, or the bulk stress of `wind_field(lon, lat, t) -> (u_wind, v_wind)`.
"""
function velocity_boundary_conditions(wind_field, wind_stress = nothing)
    u_bottom = FluxBoundaryCondition(bottom_drag_u, discrete_form = true)
    v_bottom = FluxBoundaryCondition(bottom_drag_v, discrete_form = true)

    if wind_stress isa NamedTuple
        u_top = FluxBoundaryCondition(current_feedback_stress_u, discrete_form = true, parameters = wind_stress)
        v_top = FluxBoundaryCondition(current_feedback_stress_v, discrete_form = true, parameters = wind_stress)
    elseif !isnothing(wind_stress)
        u_top, v_top = FluxBoundaryCondition(wind_stress[1]), FluxBoundaryCondition(wind_stress[2])
    elseif !isnothing(wind_field)
        p = (; wind_field)
        u_top = FluxBoundaryCondition(wind_stress_u, parameters = p)
        v_top = FluxBoundaryCondition(wind_stress_v, parameters = p)
    else
        return FieldBoundaryConditions(bottom = u_bottom), FieldBoundaryConditions(bottom = v_bottom)
    end

    return FieldBoundaryConditions(top = u_top, bottom = u_bottom), FieldBoundaryConditions(top = v_top, bottom = v_bottom)
end
