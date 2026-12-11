# Tidal mixing: an Osborn (1980) diffusivity from tidal dissipation that decays upward from the seafloor (Polzin 2009)

"""
    tidal_dissipation(P_rotation, eccentricity, r_planet, Q)

Tidal heating (W/m²) of a synchronously rotating planet with rotation period `P_rotation` (days), orbital `eccentricity`, radius `r_planet`
(Earth radii) and tidal quality factor `Q`: the scaling of Shi et al. (2025) and Barnes et al. (2013) about their reference planet.
"""
@inline function tidal_dissipation(P_rotation, eccentricity, r_planet, Q)
    return 0.02 * (P_rotation / 6.1)^-5 * (eccentricity / 0.005)^2 * (r_planet / 0.92)^3 * (Q / 84)^-1
end

"""
    tidal_parameters(; rotational_period, ocean_depth, planet_radius, eccentricity, Q = 84, fraction = 0.3, z_p = 500, Γ = :constant,
                     prandtl = 1, κ_max = 0.1)

Parameters of `kappa_tidal`, fixed for a run: `fraction` of the tidal heating is dissipated in the ocean, with a profile decaying over `z_p` (m)
above the floor; ϵ0 normalises it so ∫ρϵ dh = fraction × D over the column (Polzin 2009, Ocean Modelling 30, 298). `Γ` is the mixing
efficiency, `:constant` (0.2) or `:richardson`; `prandtl` sets the viscosity as a multiple of κ and `κ_max` (m²/s) caps κ.
"""
function tidal_parameters(; rotational_period, ocean_depth, planet_radius, eccentricity, Q = 84, fraction = 0.3, z_p = 500, Γ = :constant,
        prandtl = 1, κ_max = 0.1)
    rotational_period > 0 || error("tidal mixing needs a synchronously rotating planet (rotational_period > 0)")
    Γ in (:constant, :richardson) || error("tidal Γ must be :constant or :richardson, got $(repr(Γ))")

    D = tidal_dissipation(rotational_period, eccentricity, planet_radius / R_Earth, Q)
    ϵ0 = fraction * D * (1 / ocean_depth + 1 / z_p) / rho_seawater
    return (; gα = g_Earth * THERMAL_EXPANSION, H = Float64(ocean_depth), z_p = Float64(z_p), ϵ0, Γ0 = 0.2, Ri_crt = 0.25,
        Ri_dependent = Γ == :richardson, prandtl = Float64(prandtl), κ_max = Float64(κ_max), S²_min = 1e-20, N²_min = 1e-8)
end

"""
    kappa_tidal(i, j, k, grid, clock, fields, p)

Osborn (1980) κ = Γϵ/N² (m²/s) at a w-face, with the bottom-decaying dissipation of `tidal_parameters` `p`; `z_p = Inf` gives a uniform ϵ.
Smooth through N² = 0 (→ κ_max there), so it can't switch on and off.
"""
@inline function kappa_tidal(i, j, k, grid, clock, fields, p)
    N² = max(p.gα * ∂zᶜᶜᶠ(i, j, k, grid, fields.T), 0)
    S² = shear_squaredᶜᶜᶠ(i, j, k, grid, fields)
    # Γ(Ri) held at its peak Γ0 below Ri_crt, else κ would jump from 0 to κ_max as N² → 0
    Ri = max(N² / (S² + p.S²_min), p.Ri_crt)
    z = znode(i, j, k, grid, Center(), Center(), Face())
    h = z + p.H    # height above the seafloor

    ϵ = p.ϵ0 / ((1 + h / p.z_p)^2)
    Γ = ifelse(p.Ri_dependent, 2 * p.Γ0 * sqrt(Ri / p.Ri_crt) / (1 + Ri / p.Ri_crt), p.Γ0)

    κ = Γ * ϵ / (N² + p.N²_min)
    return κ * p.κ_max / (κ + p.κ_max)    # harmonic cap, smooth unlike min
end

# The closure reads κ stored before each step: computed on the fly, it would see T and u that the implicit solve overwrites in place
@inline kappa_tidal_stored(i, j, k, grid, clock, fields, p) = @inbounds p.κ[i, j, k]
@inline viscosity_tidal_stored(i, j, k, grid, clock, fields, p) = @inbounds p.prandtl * p.κ[i, j, k]

"""
    add_tidal_κ_callback!(simulation, tidal, tidal_κ)

Refresh the stored tidal κ field `tidal_κ` from the current state before each step's tendencies and implicit solve.
"""
function add_tidal_κ_callback!(simulation, tidal, tidal_κ)
    model = simulation.model
    fields = (; model.velocities.u, model.velocities.v, model.tracers.T)
    operation = KernelFunctionOperation{Center, Center, Face}(kappa_tidal, model.grid, model.clock, fields, tidal)
    κ_computed = Field(operation; data = tidal_κ.data)

    compute!(κ_computed)
    simulation.callbacks[:tidal_κ] = Callback(_ -> compute!(κ_computed), callsite = UpdateStateCallsite())
    return nothing
end
