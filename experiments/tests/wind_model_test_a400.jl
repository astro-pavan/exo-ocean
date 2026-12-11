# How much does the ocean change when the CLERO emulator wind is replaced by the closed-form function wind? P = 10 d, T 30/0 °C, 2 bar, 1 km, 2°, GM-Redi, CATKE, Pr = 1.
# Each wind model runs from the same 2 bar equilibrium snapshot at κ = 1e-4 and at κ = 3e-6, a weakly and a strongly stratified ocean; the donors ran at Pr = 10, so both runs of a pair also adjust to Pr = 1. Analyse with analysis/wind_model_test.py, which compares 5-year means because the flow has large internal variability.
# The runs take turns in 5-year chunks, so each pair reaches the same model time however far the wall-time limit allows. ~7 min/yr each on the A400 (Δt ~2.2 h at Pr = 1).
# "functionco2" is the function wind with the air density of the emulated planet's composition (93% CO₂) instead of pure N₂, to separate the density from the wind pattern.
# "emulator_Tn-20" and "emulator_Tn20" are emulator winds solved for T_night = -20 and +20 °C at the same ΔT = 30 K (a different star and composition), with the
# ocean still relaxed to 30/0 °C: the ocean's sensitivity to the unknown atmospheric state, to set against the function-vs-emulator difference.
#   scripts/launch.sh experiments/tests/wind_model_test_a400.jl [winds...] [cases...]    (defaults: emulator function, both cases; without emulator, runs stop where the emulator runs stopped)
#   e.g. scripts/launch.sh experiments/tests/wind_model_test_a400.jl emulator_Tn-20 emulator_Tn20 kv1e-4    (~6–7 h; both cases don't fit in 12 h)
#launch limit 12h
#launch gpu A400
#launch nice 19
#launch emulator required
#launch size 3 GB
#launch need gmredi_wind2bar_kv1e-4_Pr10.nc
#launch need gmredi_wind2bar_kv3e-6_Pr10.nc
#launch need winds/P10_Td30_Tn0_P2_exocam.nc
include(joinpath(@__DIR__, "..", "..", "src", "ocean", "simulation_sweep.jl"))

const WALL_LIMIT = 11.5 * 3600    # seconds for the whole test
const CHUNK_LIMIT = 120 * 60    # seconds; a chunk this slow (~3× the expected 41 min) drops its run, as a blow-up or error does
const MIN_CHUNK = 10 * 60    # don't start a chunk with less wall time than this left
const CHUNK = 5    # years
const MAX_YEARS = 30    # the wall-time limit normally ends the test first

base = (; resolution = 2.0, n_depth = 16, float_type = Float64, use_GPU = true, vertical_mixing = :catke, horizontal_mixing = :gm_redi,
        surface_pressure = 2, prandtl = 1, max_Δt = 4hours, output_interval = 365days, snapshot_interval = 365days, checkpoint_interval = 5 * 365days)
cases = [("kv1e-4", 1e-4, "gmredi_wind2bar_kv1e-4_Pr10"), ("kv3e-6", 3e-6, "gmredi_wind2bar_kv3e-6_Pr10")]
co2 = NCDataset(ds -> ds.attrib["CO2"], joinpath(directory, "winds", "P10_Td30_Tn0_P2_exocam.nc"))
all_winds = [("emulator", (; emulator_wind = true)), ("function", (; function_wind = true)),
             ("functionco2", (; function_wind = true, air_molar_mass = co2 * 44.0095e-3 + (1 - co2) * N2_MOLAR_MASS)),
             ("emulator_Tn-20", (; emulator_wind = true, emulator_climate = (10.0, -20.0))), ("emulator_Tn20", (; emulator_wind = true, emulator_climate = (50.0, 20.0)))]
unknown = setdiff(ARGS, first.(all_winds), first.(cases))
isempty(unknown) || error("unknown arguments $(unknown); winds are $(first.(all_winds)), cases $(first.(cases))")
selected = filter(in(first.(all_winds)), ARGS)
isempty(selected) && (selected = ["emulator", "function"])
winds = filter(w -> first(w) in selected, all_winds)
any(a -> a in first.(cases), ARGS) && filter!(c -> first(c) in ARGS, cases)
emulator_years(tag) = read_parameters("windmodel_emulator_$(tag)")["finished"]["model_time"] / 365days
target = Dict(tag => "emulator" in selected ? MAX_YEARS : emulator_years(tag) for (tag, _, _) in cases)

run_chunk(name, κ, wind, years; start) = ocean_simulation(name, 10, 1000.0, R_Earth, 30.0, 0.0, years * 365days; base..., wind..., κ_vertical = κ, start...)

t₀ = time()
alive = Dict((tag, w) => true for (tag, _, _) in cases for (w, _) in winds)
expected = Dict(tag => 55.0 * 60 for (tag, _, _) in cases)    # seconds for one chunk of this case, updated as chunks finish
for chunk in 1:(MAX_YEARS ÷ CHUNK), (tag, κ, donor) in cases
    chunk * CHUNK > target[tag] + 0.01 && continue
    if WALL_LIMIT - (time() - t₀) < (length(winds) + 0.2) * expected[tag]    # every wind model of a case gets the chunk, or none does
        @info "Wall-time limit: not starting chunk $(chunk) of the $(tag) pair"
        continue
    end
    for (w, wind) in winds
        alive[(tag, w)] || continue
        remaining = WALL_LIMIT - (time() - t₀)
        remaining < MIN_CHUNK && (@info "Wall-time limit: not starting chunk $(chunk) of $(tag) $(w)"; continue)
        name = "windmodel_$(w)_$(tag)"
        start_chunk = time()
        try
            start = chunk == 1 && !has_checkpoint(name) ? (; initial_snapshot = donor) : (; restart = name)
            run_chunk(name, κ, wind, CHUNK; start = (; start..., wall_time_limit = min(CHUNK_LIMIT, remaining)))
            if blew_up(name)
                alive[(tag, w)] = false
                @error "$(name) blew up in chunk $(chunk); moving on"
            elseif read_parameters(name)["finished"]["stopped_by"] == "wall_time" && remaining > CHUNK_LIMIT
                alive[(tag, w)] = false
                @error "$(name) too slow: chunk $(chunk) hit the $(CHUNK_LIMIT ÷ 60) min limit; moving on"
            end
        catch err
            alive[(tag, w)] = false
            @error "$(name) failed in chunk $(chunk); moving on" exception = (err, catch_backtrace())
        end
        expected[tag] = time() - start_chunk
        @info "$(name): chunk $(chunk) took $(round(expected[tag] / 60, digits = 1)) min; $(round((time() - t₀) / 3600, digits = 2)) h so far"
    end
end
@info "Wind model test finished after $(round((time() - t₀) / 3600, digits = 2)) h; still running at the end: $(join(["$(t) $(w)" for ((t, w), a) in alive if a], ", "))"
