# Output: the 3D, zonal-mean section and surface NetCDF files, checkpoints, and compressing the files of a finished run

const OUTPUT_ATTRIBUTES = Dict("η" => Dict("long_name" => "free-surface displacement", "units" => "m"),
    "ν_catke" => Dict("long_name" => "CATKE vertical viscosity (excluding background)", "units" => "m²/s"),
    "κ_catke" => Dict("long_name" => "CATKE vertical tracer diffusivity (excluding background)", "units" => "m²/s"))
const OUTPUT_SUFFIXES = ("", "_section", "_surface")    # of <name><suffix>.nc

# Output at multiples of `interval` back from the end `t_end`, over the last `window` of model time
last_times(interval, t_end, window) = [t_end - n * interval for n in floor(Int, window / interval):-1:0 if t_end - n * interval > 0]
writer_schedule(interval, save_times) = isnothing(save_times) ? TimeInterval(interval) : SpecifiedTimes(last_times(interval, save_times...))

# Free-surface displacement η (m) on the (lon, lat) grid, and its zonal mean, for the NetCDF writers
η_map(model) = Array(interior(model.free_surface.displacement, :, :, 1))
η_zonal_mean(model) = dropdims(sum(η_map(model), dims = 1), dims = 1) ./ size(model.grid, 1)

# CATKE's viscosity κu and tracer diffusivity κc, on w's faces; none for other vertical mixing schemes
function catke_outputs(model)
    i = findfirst(c -> c isa CATKEVerticalDiffusivity, model.closure)
    return isnothing(i) ? (;) : (; ν_catke = model.closure_fields[i].κu, κ_catke = model.closure_fields[i].κc)
end

"""
    add_output_writers!(simulation, name; output_interval, snapshot_interval, checkpoint_interval, global_attributes = Dict(),
                        append = false, save_times = nothing)

Add the run's writers: 3D snapshots every `output_interval` to `<name>.nc`, zonal-mean (lat × z) `_section` and top-cell (lat × lon) `_surface`
snapshots every `snapshot_interval`, and checkpoints every `checkpoint_interval` (s; `nothing` for none). `append` continues a restarted
run's files. `save_times = (end of the run, window)` keeps the 3D and surface output for that window only.
"""
function add_output_writers!(simulation, name; output_interval, snapshot_interval, checkpoint_interval, global_attributes = Dict(),
        append = false, save_times = nothing)
    model = simulation.model
    mkpath(directory)
    fields = (; T = model.tracers.T, u = model.velocities.u, v = model.velocities.v, w = model.velocities.w)
    catke = catke_outputs(model)

    # η as a function output: as a Field its one-level z coordinate clashes with w's z_aaf. η and CATKE's κ are kept out of files
    # written before they were saved, which an appending writer can't extend
    function with_η(outputs, path, η; extra = catke)
        saved = append && isfile(path) ? NCDataset(ds -> Set(keys(ds)), path) : nothing
        keep(k) = isnothing(saved) || string(k) in saved
        outputs = merge(outputs, NamedTuple(k => v for (k, v) in pairs(extra) if keep(k)))
        keep(:η) || return outputs, (; output_attributes = OUTPUT_ATTRIBUTES)
        dimensions = Dict("η" => η == η_zonal_mean ? ("φ_aca",) : ("λ_caa", "φ_aca"))
        return merge(outputs, (; η)), (; dimensions, output_attributes = OUTPUT_ATTRIBUTES)
    end

    if !isnothing(output_interval)
        path = joinpath(directory, "$(name).nc")
        outputs, η_kw = with_η(fields, path, η_map)
        simulation.output_writers[:full_3d] = NetCDFWriter(
            model, outputs; filename = path, schedule = writer_schedule(output_interval, save_times),
            overwrite_existing = !append, global_attributes, η_kw...)
    end

    if !isnothing(snapshot_interval)
        section = map(f -> Field(Average(f, dims = 1)), fields)
        path = joinpath(directory, "$(name)_section.nc")
        outputs, η_kw = with_η(section, path, η_zonal_mean; extra = map(f -> Field(Average(f, dims = 1)), catke))
        simulation.output_writers[:section] = NetCDFWriter(model, outputs; filename = path, schedule = TimeInterval(snapshot_interval),
            overwrite_existing = !append, global_attributes, η_kw...)

        # w on the top cell's lower face; the writer slices, so the file's z coordinate matches the outputs
        path = joinpath(directory, "$(name)_surface.nc")
        outputs, η_kw = with_η(fields, path, η_map)
        simulation.output_writers[:surface] = NetCDFWriter(model, outputs; filename = path, indices = (:, :, size(model.grid, 3)),
            schedule = writer_schedule(snapshot_interval, save_times),
            overwrite_existing = !append, global_attributes, η_kw...)
    end

    if !isnothing(checkpoint_interval)
        mkpath(checkpoint_directory())
        simulation.output_writers[:checkpointer] = Checkpointer(model; schedule = TimeInterval(checkpoint_interval),
            dir = checkpoint_directory(), prefix = name, cleanup = true,
            overwrite_existing = true)
    end
    return nothing
end

"""
    write_final_snapshot!(simulation)

Save the final state as a 3D snapshot if the run stopped between output times (e.g. at deep equilibrium).
"""
function write_final_snapshot!(simulation)
    haskey(simulation.output_writers, :full_3d) || return nothing
    writer = simulation.output_writers[:full_3d]
    schedule = writer.schedule
    last_write = if schedule isa SpecifiedTimes
        schedule.previous_actuation > 0 ? schedule.times[schedule.previous_actuation] : -Inf
    else
        schedule.first_actuation_time + schedule.actuations * schedule.interval
    end
    simulation.model.clock.time > last_write + 1 && Oceananigans.write_output!(writer, simulation.model)
    return nothing
end

"""
    copy_compressed!(src, dst; deflatelevel)

Copy a NetCDF dataset or group `src` into `dst`, deflating and byte-shuffling its float fields of two or more dimensions.
"""
function copy_compressed!(src, dst; deflatelevel)
    foreach(((k, v),) -> dst.attrib[k] = v, src.attrib)
    unlimited = NCDatasets.unlimited(src.dim)
    foreach(((name, len),) -> defDim(dst, name, name in unlimited ? Inf : len), src.dim)

    for name in keys(src)
        v = src[name].var
        dims = NCDatasets.dimnames(v)
        compress = ndims(v) >= 2 && eltype(v) <: AbstractFloat
        by_frame = compress && last(dims) in unlimited
        options = compress ? (; deflatelevel, shuffle = true) : (;)
        by_frame && (options = merge(options, (; chunksizes = (size(v)[1:(end - 1)]..., 1))))
        out = defVar(dst, name, eltype(v), dims; attrib = collect(v.attrib), options...).var

        if by_frame
            for n in 1:size(v, ndims(v))
                out[ntuple(_ -> :, ndims(v) - 1)..., n] = v[ntuple(_ -> :, ndims(v) - 1)..., n]
            end
        elseif ndims(v) == 0
            out[] = v[]
        else
            ranges = map(n -> 1:n, size(v))
            out[ranges...] = v[ranges...]
        end
    end

    for name in keys(src.group)
        copy_compressed!(src.group[name], defGroup(dst, name); deflatelevel)
    end
    return nothing
end

# The last frame of T in an open NetCDF dataset
last_T_frame(ds) = ds["T"].var[ntuple(_ -> :, ndims(ds["T"]) - 1)..., size(ds["T"], ndims(ds["T"]))]

"""
    compress_netcdf!(path; deflatelevel = 1)

Replace a finished NetCDF file with a compressed copy, once the copy's last frame of T matches; a failure leaves the original.
"""
function compress_netcdf!(path; deflatelevel = 1)
    copy_path = path * ".compressing"
    try
        NCDataset(path) do src
            NCDataset(copy_path, "c") do dst
                copy_compressed!(src, dst; deflatelevel)
            end
        end

        same = NCDataset(path) do a
            NCDataset(b -> size(a["T"]) == size(b["T"]) && isequal(last_T_frame(a), last_T_frame(b)), copy_path)
        end
        same || error("the compressed copy differs from the original")

        before, after = filesize(path), filesize(copy_path)
        mv(copy_path, path; force = true)
        @info "Compressed $(basename(path)): $(round(before / 1e6, digits = 1)) → $(round(after / 1e6, digits = 1)) MB"
    catch err
        @warn "Couldn't compress $(path); keeping the original" exception = err
        isfile(copy_path) && rm(copy_path)
    end
    return nothing
end

"""
    compress_run_output!(simulation, name)

Close the run's NetCDF writers and compress their files.
"""
function compress_run_output!(simulation, name)
    # release the files before replacing them
    for key in (:full_3d, :section, :surface)
        haskey(simulation.output_writers, key) && try
            close(simulation.output_writers[key])
        catch
        end
    end

    for suffix in OUTPUT_SUFFIXES
        path = joinpath(directory, "$(name)$(suffix).nc")
        isfile(path) && compress_netcdf!(path)
    end
    return nothing
end
