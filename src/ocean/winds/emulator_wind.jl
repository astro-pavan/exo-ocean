# CLERO emulator winds for ocean_simulation(...; emulator_wind = true): solve the planet with src/climate/climate_emulator.py (run as a
# subprocess in the Python env that has `clero`), cache the wind file, and turn it into bulk surface stress (bulk_formula.jl).

const EMULATOR_PYTHON = get(ENV, "EXO_EMULATOR_PYTHON", "/data/pt426/ocean-venv/bin/python")
const EMULATOR_SCRIPT = joinpath(REPO_ROOT, "src", "climate", "climate_emulator.py")

# Number as written in a wind file name: rounded to 3 decimals, without a trailing .0
_tag(x) = replace(string(round(Float64(x), digits = 3)), r"\.0$" => "")

"""
    emulator_wind_file(P_rot, T_day, T_night, P0; gcm = "exocam", feh = nothing, tol = 0.1, device = nothing, overwrite = false)

Path of the CLERO wind file for this (P_rot [d], T_day, T_night [°C], P0 [bar]) under `\$EXO_OCEAN_OUTPUT/winds/`. Reuses a cached file
whose attributes match, otherwise runs `climate_emulator.py solve` (with its [Fe/H] fallback). Errors with the emulator's
NoSolutionError message (closest planet and misfit) if no planet reproduces the targets.
"""
function emulator_wind_file(P_rot, T_day, T_night, P0; gcm = "exocam", feh = nothing, tol = 0.1, device = nothing, overwrite = false)
    name = "P$(_tag(P_rot))_Td$(_tag(T_day))_Tn$(_tag(T_night))_P$(_tag(P0))_$(gcm)" * (isnothing(feh) ? "" : "_FeH$(_tag(feh))")
    path = joinpath(directory, "winds", name * ".nc")

    if isfile(path) && !overwrite
        matches = NCDataset(path) do ds
            a = ds.attrib
            haskey(a, "T_day_target_C") && isapprox(a["P_rot_days"], P_rot) && isapprox(a["P0_bar"], P0) &&
                isapprox(a["T_day_target_C"], T_day) && isapprox(a["T_night_target_C"], T_night) && a["GCM"] == gcm
        end
        if matches
            @info "Emulator wind: reusing $(path)"
            return path
        end
        @warn "Emulator wind: $(path) exists but doesn't match the requested planet; re-solving"
    end

    mkpath(dirname(path))
    args = ["solve", "--P_rot=$(P_rot)", "--T_day=$(T_day)", "--T_night=$(T_night)",
        "--P0=$(P0)", "--out=$(path)", "--gcm=$(gcm)", "--tol=$(tol)"]
    isnothing(feh) || push!(args, "--feh=$(feh)")
    isnothing(device) || push!(args, "--device=$(device)")

    @info "Emulator wind: solving the CLERO planet for P_rot = $(P_rot) d, (T_day, T_night) = ($(T_day), $(T_night)) °C, P0 = $(P0) bar..."
    log = IOBuffer()
    proc = run(pipeline(ignorestatus(Cmd([EMULATOR_PYTHON, "-W", "ignore", EMULATOR_SCRIPT, args...])); stdout = log, stderr = log))
    lines = filter(l -> !isempty(l) && !occursin("CUDACachingAllocator", l), split(String(take!(log)), '\n'))
    if proc.exitcode != 0 || !isfile(path)
        reason = something(findlast(l -> occursin("NoSolutionError", l), lines), lastindex(lines))
        error("Emulator wind failed (exit code $(proc.exitcode)) for P_rot = $(P_rot) d, (T_day, T_night) = ($(T_day), $(T_night)) °C, " *
              "P0 = $(P0) bar:\n" * join(lines[max(reason - 2, 1):reason], "\n"))
    end

    foreach(l -> @info("Emulator: " * strip(l)), filter(l -> occursin(r"M_star|T_star|rho_air", l), lines))
    return path
end

"""
    bilinear_periodic(f, lon, lat, λ, φ)

Bilinear interpolation of `f[lon, lat]` at (`λ`, `φ`) (°): periodic in longitude (uniform spacing), clamped in latitude.
"""
function bilinear_periodic(f, lon, lat, λ, φ)
    nλ = length(lon)
    x = mod(λ - lon[1], 360) / (lon[2] - lon[1])
    i0 = floor(Int, x)
    s = x - i0
    i1, i0 = mod(i0 + 1, nλ) + 1, mod(i0, nλ) + 1
    φc = clamp(φ, lat[1], lat[end])
    j1 = clamp(searchsortedfirst(lat, φc), 2, length(lat))
    j0 = j1 - 1
    t = (φc - lat[j0]) / (lat[j1] - lat[j0])
    return (1 - s) * (1 - t) * f[i0, j0] + s * (1 - t) * f[i1, j0] + (1 - s) * t * f[i0, j1] + s * t * f[i1, j1]
end

"""
    emulator_10m_wind(fields, attrs, λ, φ)

Equivalent neutral 10 m wind vector (m/s) and air density (kg/m³) at `λ`, `φ` (°) from the wind file's `fields` and attributes `attrs`
(as `read_emulator_wind`).
"""
function emulator_10m_wind(fields, attrs, λ, φ)
    lon, lat, u, v, ρa = fields
    U = bilinear_periodic(u, lon, lat, λ, φ)
    V = bilinear_periodic(v, lon, lat, λ, φ)
    ρ = bilinear_periodic(ρa, lon, lat, λ, φ)
    z = lowest_level_height(attrs["P0_bar"], ρ, attrs["gravity_m_s2"])
    return neutral_10m_wind(U, V, z)..., ρ
end

"""
    read_emulator_wind(path; P_rot = nothing)

(lon, lat, u, v, ρ_air) of a CLERO wind file, fields (lon, lat), and its global attributes; warns if `P_rot` (days) differs from the file's.
"""
function read_emulator_wind(path; P_rot = nothing)
    fields, attrs = NCDataset(path) do ds
        haskey(ds, "rho_air") && ndims(ds["u_0"]) == 2 ||
            error("$(basename(path)) is not a single-planet wind file; regenerate it with src/climate/climate_emulator.py")
        fields = (Float64.(ds["lon"][:]), Float64.(ds["lat"][:]), Float64.(ds["u_0"][:, :]), Float64.(ds["v_0"][:, :]),
            Float64.(ds["rho_air"][:, :]))
        fields, Dict(ds.attrib)
    end
    isnothing(P_rot) || isapprox(P_rot, attrs["P_rot_days"]; rtol = 1e-3) ||
        @warn "$(basename(path)) is for P_rot = $(attrs["P_rot_days"]) d, not $(P_rot) d"
    return fields, attrs
end

"""
    emulator_wind_stress(path, grid; P_rot = nothing, scale = 1, coupling = 1)

Surface forcing from the CLERO wind file `path`, as `bulk_wind_forcing`: τ = ρ_air C_D(U₁₀) U₁₀² along the lowest-level wind, with U₁₀ the
equivalent neutral 10 m speed. Pass `P_rot` (days) to check the file; `scale` multiplies the stress and `coupling` is s_w.
"""
function emulator_wind_stress(path, grid; P_rot = nothing, scale = 1, coupling = 1)
    fields, attrs = read_emulator_wind(path; P_rot)
    winds = wind_at_velocity_points((λ, φ) -> emulator_10m_wind(fields, attrs, λ, φ), grid)
    forcing, max_stress = bulk_wind_forcing(winds, grid; scale, coupling)

    z = lowest_level_height(attrs["P0_bar"], mean(fields[5]), attrs["gravity_m_s2"])
    @info "Emulator wind stress from $(basename(path)) (P_rot = $(attrs["P_rot_days"]) d, P0 = $(attrs["P0_bar"]) bar, " *
          "T_star = $(round(Int, attrs["T_star_K"])) K, F_star = $(round(Int, attrs["F_star_W_m2"])) W/m², " *
          "CO2 = $(round(attrs["CO2"], sigdigits=3))): max |τ| = $(round(max_stress, sigdigits=3)) N/m² at rest, " *
          "from winds at $(round(Int, z)) m reduced to 10 m"
    return forcing
end

"""
    emulator_attributes(path, scale, wind_current_coupling = 1)

Emulator provenance for the ocean output's global attributes.
"""
function emulator_attributes(path, scale, wind_current_coupling = 1)
    a = NCDataset(ds -> Dict(ds.attrib), path)
    keys_out = ("P0_bar", "M_star_Msun", "T_star_K", "F_star_W_m2", "CO2", "FeH", "GCM", "T_day_emu_C", "T_night_emu_C", "emulator")
    return merge(
        Dict("emulator_wind_file" => path, "wind_stress_scale" => Float64(scale),
            "wind_current_coupling" => Float64(wind_current_coupling)),
        Dict("emulator_" * k => a[k] for k in keys_out if haskey(a, k)))
end
