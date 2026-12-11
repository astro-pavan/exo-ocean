# Advection schemes and timestepping settings

const WENO_ORDER = 5
const INITIAL_Δt = 2minutes    # first timestep of a run; the TimeStepWizard then grows it
const MAX_Δt_CHANGE = 1.05    # largest factor the TimeStepWizard changes Δt by at once

# WENO-Z weights C(1 + (τ/(β + 1f-8))²) of the momentum divergence flux overflow Float32: its smoothness is an area-weighted transport (m³/s),
# so β ~ 1e9–1e15. A constant factor leaves τ/β, hence the weights, unchanged (simulation_speedups.md §12.6; Borges et al. 2008, JCP 227, 3191)
const DIVERGENCE_SCALE = 1e-4

# The WENO stencil code dispatches function stencils on ::Function
struct ScaledDivergence{FT} <: Function
    scale::FT
end

@inline (s::ScaledDivergence)(i, j, k, grid, u, v) = s.scale * divergence_smoothness(i, j, k, grid, u, v)

"""
    advection_schemes(FT)

WENO momentum (vector invariant) and tracer advection at precision `FT`. Float32 rescales the momentum divergence smoothness (see
`DIVERGENCE_SCALE`); Float64 is built as Oceananigans' default.
"""
function advection_schemes(FT)
    FT == Float64 && return WENOVectorInvariant(FT; order = WENO_ORDER), WENO(FT; order = WENO_ORDER)

    stencil = FunctionStencil(ScaledDivergence(FT(DIVERGENCE_SCALE)))
    upwinding = OnlySelfUpwinding(cross_scheme = WENO(FT; order = WENO_ORDER), δU_stencil = stencil, δV_stencil = stencil)
    return WENOVectorInvariant(FT; order = WENO_ORDER, upwinding), WENO(FT; order = WENO_ORDER)
end
