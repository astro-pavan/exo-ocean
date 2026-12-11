# Starting a run from another: a checkpoint on the same grid, a 3D snapshot, or either regridded from another grid

const SNAPSHOT_HALO = (4, 4, 3)    # halo of donors whose parameter file doesn't record it
const THERMOCLINE_FIT_DEPTHS = (0.3, 0.8)    # fractions of the donor's depth between which its thermocline is fitted

"""
    set_from_snapshot!(model, name)

Set T, u, v from the last 3D snapshot of run `name` on the same grid, for a donor with no checkpoint.
"""
function set_from_snapshot!(model, name)
    NCDataset(joinpath(directory, "$(name).nc")) do ds
        n = size(ds["T"], 4)
        set!(model.tracers.T, Array(ds["T"][:, :, :, n]))
        set!(model.velocities.u, Array(ds["u"][:, :, :, n]))
        set!(model.velocities.v, Array(ds["v"][:, :, :, n]))
    end
    return nothing
end

# Remove `key` from every NamedTuple in a loaded checkpoint state (e.g. :S for a model without salinity)
drop_state_key(x, key) = x
drop_state_key(nt::NamedTuple, key) = (; (name => drop_state_key(value, key) for (name, value) in pairs(nt) if name != key)...)

"""
    restore_checkpoint!(simulation, path; drop, new_closure = false, reset_clock)

Restore a same-grid checkpoint (model, Δt and the schedules of output writers already added), without the state keys in `drop`.
`new_closure` skips the saved closure fields (for a different vertical mixing scheme); `reset_clock` starts a fresh run from it.
"""
function restore_checkpoint!(simulation, path; drop, new_closure = false, reset_clock)
    state = Oceananigans.OutputWriters.load_checkpoint_state(path)
    state = foldl(drop_state_key, drop; init = state)
    # the model reads the closure fields by name
    new_closure && (state = merge(state, (; model = merge(state.model, (; closure_fields = nothing)))))
    Oceananigans.restore_prognostic_state!(simulation, state)

    if reset_clock
        simulation.model.clock.time = zero(simulation.model.clock.time)
        simulation.model.clock.iteration = 0
        simulation.Δt = INITIAL_Δt
    end
    return nothing
end

"""
    regrid_warm_start!(model, source, donor_parameters; planet_radius, T_night = 0.0)

Warm start from a checkpoint or 3D snapshot file `source` of a run on another grid, described by its parameter file `donor_parameters`.
T, u, v are interpolated; below a shallower donor's floor u = v = 0 and T continues the donor's thermocline exponentially toward `T_night` (°C).
"""
function regrid_warm_start!(model, source, donor_parameters; planet_radius, T_night = 0.0)
    donor = donor_grid(donor_parameters)
    from_snapshot = endswith(source, ".nc")
    m = from_snapshot ? nothing : Oceananigans.OutputWriters.load_checkpoint_state(source).model

    # older parameter files have no halo: a checkpoint's follows from its size
    saved = from_snapshot ? nothing : size(parent(m.tracers.T.data))
    halo = from_snapshot ? something(donor.halo, SNAPSHOT_HALO) :
           something(donor.halo, (saved .- (donor.n_lon, donor.n_lat, donor.n_depth)) .÷ 2)
    all(halo .> 0) || error("the donor grid $(donor) doesn't match the checkpoint (T is $(saved) with halos)")

    src = ocean_grid(CPU(); donor.n_lon, donor.n_lat, donor.n_depth, donor.ocean_depth, planet_radius, halo,
        float_type = donor.float_type, r = donor.vertical_stretching, max_lat = donor.max_lat)
    dst = on_architecture(CPU(), model.grid)

    fields = (T = CenterField(src), u = XFaceField(src), v = YFaceField(src))
    if from_snapshot
        NCDataset(source) do ds
            n = size(ds["T"], 4)
            for (name, f) in pairs(fields)
                data = Array(ds[String(name)][:, :, :, n])
                size(data) == size(interior(f)) ||
                    error("the donor grid $(donor) doesn't match $(source) ($(name) is $(size(data)), expected $(size(interior(f))))")
                interior(f) .= data
                fill_halo_regions!(f)
            end
        end
    else
        saved_fields = (T = m.tracers.T, u = m.velocities.u, v = m.velocities.v)
        for (name, f) in pairs(fields)
            data = Array(parent(saved_fields[name].data))
            size(data) == size(parent(f)) ||
                error("the donor grid $(donor) doesn't match the checkpoint ($(name) is $(size(data)) with halos, expected $(size(parent(f))))")
            copyto!(parent(f), data)
            fill_halo_regions!(f)
        end
    end

    T = regrid_to(dst, fields.T, (Center(), Center(), Center()))
    u = regrid_to(dst, fields.u, (Face(), Center(), Center()))
    v = regrid_to(dst, fields.v, (Center(), Face(), Center()))

    # below the donor's floor: no flow, and T continued exponentially from the bottom of the thermocline fit
    zc = Array(znodes(dst, Center()))
    below = findall(zc .< -donor.ocean_depth)
    if !isempty(below)
        u[:, :, below] .= 0
        v[:, :, below] .= 0
        δ, z_r = thermocline_e_folding(fields.T, src, donor.ocean_depth, T_night)
        if isfinite(δ)
            k_hi = findfirst(zc .>= z_r)
            k_lo = k_hi - 1
            s = (z_r - zc[k_lo]) / (zc[k_hi] - zc[k_lo])
            T_r = (1 - s) .* T[:, :, k_lo] .+ s .* T[:, :, k_hi]
            for k in 1:k_lo
                T[:, :, k] .= T_night .+ (T_r .- T_night) .* exp((zc[k] - z_r) / δ)
            end
            @info "Regridded warm start: exponential fill below $(round(z_r, digits=1)) m (e-folding depth $(round(δ, digits=1)) m)"
        else
            @warn "Regridded warm start: no e-folding fit to the donor profile; filling with each column's bottom value"
        end
    end

    set!(model, T = T, u = u, v = v)
    return nothing
end

"""
    regrid_to(grid, field, loc)

Trilinear interpolation of `field` onto the `loc` nodes of `grid`, as an array, with target depths clamped to the donor's range
(interpolate returns zeros beyond it).
"""
function regrid_to(grid, field, loc)
    λs, φs, zs = Array(λnodes(grid, loc[1])), Array(φnodes(grid, loc[2])), Array(znodes(grid, loc[3]))
    z_src = Array(znodes(field.grid, Center()))
    z_lo, z_hi = extrema(z_src)

    out = zeros(eltype(grid), length(λs), length(φs), length(zs))
    Threads.@threads for k in eachindex(zs)
        z = clamp(zs[k], z_lo, z_hi)
        for j in eachindex(φs), i in eachindex(λs)

            out[i, j, k] = interpolate((λs[i], φs[j], z), field)
        end
    end
    return out
end

"""
    thermocline_e_folding(T, grid, H, T_night)

e-folding depth (m) of (area-mean T − `T_night`) between `THERMOCLINE_FIT_DEPTHS` of the depth `H` (m), and the deepest level of the fit;
(NaN, NaN) if there is no fit.
"""
function thermocline_e_folding(T, grid, H, T_night)
    zs = Array(znodes(grid, Center()))
    w = cosd.(Array(φnodes(grid, Center())))
    T_mean = [sum(w' .* view(interior(T), :, :, k)) / (size(grid, 1) * sum(w)) for k in eachindex(zs)]

    top, bottom = THERMOCLINE_FIT_DEPTHS
    fit = findall((zs .< -top * H) .& (zs .> -bottom * H) .& (T_mean .> T_night))
    length(fit) >= 2 || return NaN, NaN

    x, y = zs[fit], log.(T_mean[fit] .- T_night)
    slope = sum((x .- mean(x)) .* (y .- mean(y))) / sum((x .- mean(x)) .^ 2)
    slope > 0 || return NaN, NaN
    return 1 / slope, minimum(x)
end
