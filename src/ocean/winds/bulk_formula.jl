# Bulk wind stress shared by the emulator and function winds: the lowest-level wind of CLERO reduced to an equivalent neutral
# 10 m wind and turned into stress with the drag coefficient of Large & Yeager (2004, NCAR TN-460)

const EMULATOR_LOWEST_LEVEL = 0.925    # CLERO's lowest level sits at this fraction of the surface pressure (clero/climate_analysis/profiles.py)
const MIN_WIND_SPEED = 0.5    # m/s, CORE's floor on the wind speed in the drag coefficient
const NEUTRAL_ITERATIONS = 5    # fixed-point iterations of the 10 m speed

"""
    large_yeager_CD(U)

Neutral 10 m drag coefficient at 10 m wind speed `U` (m/s) (Large & Yeager 2004, eq. 6a), with a `MIN_WIND_SPEED` floor.
"""
large_yeager_CD(U) = 2.7e-3 / max(U, MIN_WIND_SPEED) + 1.42e-4 + 7.64e-5 * max(U, MIN_WIND_SPEED)

"""
    lowest_level_height(P0_bar, ρa, g)

Height (m) of CLERO's lowest level, hydrostatic with scale height P0 / (ρa g): surface pressure `P0_bar` (bar), air density `ρa` (kg/m³)
at that level and gravity `g` (m/s²).
"""
lowest_level_height(P0_bar, ρa, g) = P0_bar * PA_PER_BAR / (ρa * g) * log(1 / EMULATOR_LOWEST_LEVEL)

"""
    neutral_10m_speed(W, z)

Equivalent neutral 10 m wind speed (m/s) from the speed `W` (m/s) at height `z` (m): Large & Yeager (2004) eq. 9a with neutral stability
(ψ_m = 0), iterated because C_D depends on the 10 m speed.
"""
function neutral_10m_speed(W, z)
    U₁₀ = W
    for _ in 1:NEUTRAL_ITERATIONS
        U₁₀ = W / (1 + sqrt(large_yeager_CD(U₁₀)) / VON_KARMAN * log(z / 10))
    end
    return U₁₀
end

"""
    neutral_10m_wind(U, V, z)

Equivalent neutral 10 m wind vector (m/s) along the wind (`U`, `V`) (m/s) at height `z` (m).
"""
function neutral_10m_wind(U, V, z)
    W = sqrt(U^2 + V^2)
    W > 0 || return zero(W), zero(W)
    U₁₀ = neutral_10m_speed(W, z)
    return U₁₀ * U / W, U₁₀ * V / W
end

"""
    bulk_stress(Ux, Uy, ρ, U, scale)

Kinematic top flux (m²/s², −τ/ρ₀) of one stress component, from the wind (`Ux`, `Uy`) (m/s) the surface sees, of which `U` is that
component, and air density `ρ` (kg/m³); `scale` multiplies the stress.
"""
@inline bulk_stress(Ux, Uy, ρ, U, scale) = -scale * ρ * large_yeager_CD(sqrt(Ux^2 + Uy^2)) * sqrt(Ux^2 + Uy^2) * U / rho_seawater

"""
    wind_at_velocity_points(wind, grid)

`wind(λ, φ) -> (U₁₀x, U₁₀y, ρ_air)` evaluated at the u-points (Nx, Ny) and the v-points (Nx, Ny + 1) of `grid`, on the CPU, as two
tuples of arrays.
"""
function wind_at_velocity_points(wind, grid)
    cpu_grid = on_architecture(CPU(), grid)
    function at(λs, φs)
        w = [wind(λ, φ) for λ in λs, φ in φs]
        return getindex.(w, 1), getindex.(w, 2), getindex.(w, 3)
    end
    return at(λnodes(cpu_grid, Face()), φnodes(cpu_grid, Center())), at(λnodes(cpu_grid, Center()), φnodes(cpu_grid, Face()))
end

"""
    bulk_wind_forcing(winds, grid; scale, coupling)

Surface forcing on `grid` from `winds` of `wind_at_velocity_points` and the largest stress (N/m², the ocean at rest). With `coupling = 1`
the kinematic stress arrays (τx, τy) at u- and v-points; otherwise the parameters of `current_feedback_stress_u/v`: the winds, α = 1 − s_w,
the fraction of the surface current the stress sees (Renault et al. 2020, JAMES 12, e2019MS001715), and `scale`.
"""
function bulk_wind_forcing(winds, grid; scale, coupling)
    (Ux_u, Uy_u, ρ_u), (Ux_v, Uy_v, ρ_v) = winds
    τx = bulk_stress.(Ux_u, Uy_u, ρ_u, Ux_u, scale)
    τy = bulk_stress.(Ux_v, Uy_v, ρ_v, Uy_v, scale)
    max_stress = rho_seawater * maximum(hypot.(τx, τy[:, 1:(end - 1)]))

    FT = eltype(grid)
    on(a) = on_architecture(architecture(grid), FT.(a))
    coupling == 1 && return (on(τx), on(τy)), max_stress

    @info "Current feedback: stress from the wind relative to (1 − s_w) × the surface current, s_w = $(coupling)"
    parameters = (; Ux_u = on(Ux_u), Uy_u = on(Uy_u), ρ_u = on(ρ_u), Ux_v = on(Ux_v), Uy_v = on(Uy_v), ρ_v = on(ρ_v),
        α = FT(1 - coupling), scale = FT(scale))
    return parameters, max_stress
end
