# Turbulence closures: background vertical diffusion, CATKE or convective adjustment, GM-Redi or horizontal diffusion, tidal mixing

const VERTICAL_MIXING = (:catke, :convective_adjustment)
const HORIZONTAL_MIXING = (:gm_redi, :horizontal)
const GM_REDI_MAX_SLOPE = 1e-2    # isopycnal slopes above this are tapered (Danabasoglu & McWilliams 1995, J. Climate 8, 2967)
const CONVECTIVE_κ = 1.0    # m²/s, convective adjustment diffusivity in unstable columns

"""
    ocean_closure(; κ_horizontal, κ_vertical = 1e-4, prandtl = 1, vertical_mixing = :catke, horizontal_mixing = :gm_redi,
                  tidal = nothing, tke_gm_redi = true, tracers = (:T,), implicit_vertical_diffusion = false)

Tuple of the model's closures. The background has tracer diffusivity `κ_vertical` and viscosity `prandtl × κ_vertical` (m²/s), stepped
implicitly if `implicit_vertical_diffusion`; `vertical_mixing` and the tidal mixing of `tidal` (the stored κ field and its Prandtl number)
are added to it. `:gm_redi` uses `κ_horizontal` (m²/s) as both the GM skew and the Redi isopycnal diffusivity; `κ_horizontal = 0` omits
horizontal mixing. `tke_gm_redi = false` leaves CATKE's TKE out of GM-Redi; `tracers` are the model's other tracers.
"""
function ocean_closure(; κ_horizontal, κ_vertical = 1e-4, prandtl = 1, vertical_mixing = :catke, horizontal_mixing = :gm_redi,
        tidal = nothing, tke_gm_redi = true, tracers = (:T,), implicit_vertical_diffusion = false)
    vertical_mixing in VERTICAL_MIXING ||
        error("vertical_mixing must be one of $(VERTICAL_MIXING), got $(repr(vertical_mixing))")
    horizontal_mixing in HORIZONTAL_MIXING ||
        error("horizontal_mixing must be one of $(HORIZONTAL_MIXING), got $(repr(horizontal_mixing))")

    # the tensor and taper otherwise default to Float64 whatever the grid
    FT = Oceananigans.defaults.FloatType
    per_tracer(κ_e) = tke_gm_redi || vertical_mixing != :catke ? κ_horizontal : (; (t => κ_horizontal for t in tracers)..., e = κ_e)
    # Gent & McWilliams (1990) eddy advection and Redi (1982) isopycnal diffusion
    gm_redi() = IsopycnalSkewSymmetricDiffusivity(κ_skew = per_tracer(nothing), κ_symmetric = per_tracer(0),
        isopycnal_tensor = SmallSlopeIsopycnalTensor(FT),
        slope_limiter = FluxTapering(FT(GM_REDI_MAX_SLOPE)))
    horizontal = iszero(κ_horizontal) ? nothing :
                 horizontal_mixing == :gm_redi ? gm_redi() :
                 HorizontalScalarDiffusivity(κ = κ_horizontal)

    # CATKE: Wagner et al. (2025, JAMES 17, e2024MS004522)
    mixing = vertical_mixing == :catke ? CATKEVerticalDiffusivity() :
             ConvectiveAdjustmentVerticalDiffusivity(convective_κz = CONVECTIVE_κ, convective_νz = 0.0)
    tidal_mixing = isnothing(tidal) ? nothing :
                   VerticalScalarDiffusivity(VerticallyImplicitTimeDiscretization(); κ = kappa_tidal_stored, ν = viscosity_tidal_stored,
        discrete_form = true, loc = (Center, Center, Face), parameters = tidal)
    background_time = implicit_vertical_diffusion ? VerticallyImplicitTimeDiscretization() : ExplicitTimeDiscretization()
    background = VerticalScalarDiffusivity(background_time; ν = prandtl * κ_vertical, κ = κ_vertical)

    closures = (background, tidal_mixing, horizontal, mixing)
    return Tuple(c for c in closures if !isnothing(c))
end

# Zero GM-Redi flux for a tracer whose κ_skew entry is `nothing`; ocean_closure gives CATKE's TKE `e` one when tke_gm_redi = false.
# These methods only extend Oceananigans 0.106.5's diffusive_flux_{x,y,z}; check their signatures in isopycnal_skew_symmetric_diffusivity.jl
# on an upgrade.
for id in 1:4, flux in (:diffusive_flux_x, :diffusive_flux_y, :diffusive_flux_z)

    K = Tuple{ntuple(_ -> Any, id - 1)..., Nothing, Vararg{Any}}
    @eval @inline $flux(i, j, k, grid, ::IsopycnalSkewSymmetricDiffusivity{<:Any, <:DiffusiveFormulation, <:NamedTuple{<:Any, <:$K}},
        closure_fields, ::Val{$id}, c, clock, fields, buoyancy) = zero(grid)
end
