# The ocean grid: stretched vertical levels on a latitude-longitude grid with walls at ±max_lat

const MAX_INERTIAL_STEP = 0.4    # largest f Δt for inertial stability
const FLOAT_TYPES = Dict("Float32" => Float32, "Float64" => Float64)

"""
    ocean_z_faces(ocean_depth, n_depth; r = 1.2)

Faces (m, negative down, bottom first) of `n_depth` levels spanning `ocean_depth` (m), each cell `r` times as thick as the one above,
and the top-cell thickness (m).
"""
function ocean_z_faces(ocean_depth, n_depth; r = 1.2)
    Δz₀ = ocean_depth * (r - 1) / (r^n_depth - 1)
    return [-Δz₀ * (r^(n_depth - k) - 1) / (r - 1) for k in 0:n_depth], Δz₀
end

"""
    ocean_grid(arch; n_lon, n_lat, n_depth, ocean_depth, planet_radius, halo = (3, 3, 3), float_type = Float32, r = 1.2, max_lat = 80)

Latitude-longitude grid, periodic in longitude, with walls at ±`max_lat` (°) and `ocean_z_faces` levels; `planet_radius` in m.
"""
function ocean_grid(arch; n_lon, n_lat, n_depth, ocean_depth, planet_radius, halo = (3, 3, 3), float_type = Float32, r = 1.2,
        max_lat = 80)
    z_faces, _ = ocean_z_faces(ocean_depth, n_depth; r)
    return LatitudeLongitudeGrid(arch, float_type;
        size = (n_lon, n_lat, n_depth),
        halo,
        longitude = (-180, 180),
        latitude = (-max_lat, max_lat),
        z = z_faces,
        radius = planet_radius,
        topology = (Periodic, Bounded, Bounded))
end

"""
    grid_cells(span, res, direction)

Number of cells of width `res` (°) across `span` (°); errors unless they fit exactly.
"""
function grid_cells(span, res, direction)
    n = span / res
    isapprox(n, round(n); atol = 1e-6) ||
        error("a $(res)° $(direction) resolution doesn't divide the $(span)° span into whole cells")
    return round(Int, n)
end

"""
    select_architecture(use_GPU)

The GPU when `use_GPU` and CUDA or AMDGPU works, otherwise the CPU.
"""
function select_architecture(use_GPU)
    use_GPU || return CPU()
    CUDA_AVAILABLE && return GPU()
    AMDGPU_AVAILABLE && return GPU()
    @warn "No functional GPU found, falling back to CPU."
    return CPU()
end

"""
    required_halo(momentum, tracers, closure)

Smallest grid halo (at least 3) the advection schemes and closures need, found on a small CPU grid of the same type.
"""
function required_halo(momentum, tracers, closure)
    probe = LatitudeLongitudeGrid(CPU(), Float32; size = (8, 8, 4), longitude = (-180, 180), latitude = (-80, 80), z = (-1, 0),
        topology = (Periodic, Bounded, Bounded))
    return Oceananigans.Grids.inflate_halo_size(3, 3, 3, probe, momentum, tracers, closure)
end

"""
    default_max_Δt(rotational_period, max_lat = 80)

Timestep cap (s): one day, or less to keep f Δt ≤ `MAX_INERTIAL_STEP` at the grid's highest latitude; `rotational_period` in days.
"""
function default_max_Δt(rotational_period, max_lat = 80)
    rotational_period == 0 && return 1days
    return min(1days, MAX_INERTIAL_STEP / (2 * omega_Earth / rotational_period * sind(max_lat)))
end

"""
    donor_grid(parameters)

A run's grid from its parameter file, with the defaults of keys that older runs didn't vary; `halo` is `nothing` when not recorded.
"""
function donor_grid(parameters)
    g = parameters["grid"]
    return (n_lon = g["n_lon"], n_lat = g["n_lat"], n_depth = g["n_depth"], ocean_depth = Float64(g["ocean_depth"]),
        max_lat = get(g, "max_lat", 80), vertical_stretching = get(g, "vertical_stretching", 1.2),
        float_type = FLOAT_TYPES[get(g, "float_type", "Float32")], halo = haskey(g, "halo") ? Tuple(g["halo"]) : nothing)
end

"""
    same_grid(a, b)

Whether two grid descriptions (as `donor_grid`) have the same cells and precision, whatever their halos.
"""
function same_grid(a, b)
    keys = (:n_lon, :n_lat, :n_depth, :ocean_depth, :max_lat, :vertical_stretching, :float_type)
    return all(getfield(a, k) == getfield(b, k) for k in keys)
end
