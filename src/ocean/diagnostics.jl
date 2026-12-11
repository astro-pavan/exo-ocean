# Run-time diagnostics: the progress log and the deep-equilibrium stop

const PROGRESS_INTERVAL = 100    # iterations between progress lines
const WIZARD_INTERVAL = 10    # iterations between TimeStepWizard updates

"""
    surface_heat_flux(model, relaxation)

Function of no arguments giving the area-mean net surface heat flux into the ocean (W/m², positive warms) from the SST restoring with
parameters `relaxation`, at the model's current state.
"""
function surface_heat_flux(model, relaxation)
    grid = model.grid
    λ, φ = Array(λnodes(grid, Center())), Array(φnodes(grid, Center()))
    area = diff(sind.(Array(φnodes(grid, Face()))))    # cell area ∝ Δ(sin φ) at uniform Δλ
    weights = [a for _ in λ, a in area] ./ (length(λ) * sum(area))
    T_eq = [equilibrium_temperature(l * π / 180, p * π / 180, relaxation) for l in λ, p in φ]
    Nz = size(grid, 3)
    return () -> rho_seawater * cp_seawater * relaxation.W * sum(weights .* (T_eq .- Array(view(interior(model.tracers.T), :, :, Nz))))
end

"""
    projected_change(T, H)

Gregory-style projection (Gregory et al. 2004, GRL 31, L03205): regress the heat flux `H` on the mean temperature `T`, extrapolate to H = 0,
and return the remaining change T∞ − T[end] (°C) and the mean H. The change is NaN when H doesn't fall as T rises, i.e. no drift is left
to fit, only noise.
"""
function projected_change(T, H)
    b = sum((T .- mean(T)) .* (H .- mean(H))) / sum((T .- mean(T)) .^ 2)
    return (b < 0 ? mean(T) - mean(H) / b - T[end] : NaN), mean(H)
end

"""
    equilibrium_check(tol, window, heat_capacity)

Deep-equilibrium test, as `check!(sim, t, T̄, H)` returning the projected change (°C). Over the last `window` (s) of model time, once the first
window (the fast surface adjustment, which steepens the fit and hides the slow deep drift; Rugenstein et al. 2020, GRL 47, e2019GL083898)
has passed, it stops the run when both the projected remaining change of ⟨T⟩ (if there is drift left to fit) and the change one more
window at the window-mean flux would make are below `tol` (°C). `heat_capacity` is ρ c_p × depth (J/m²/K).
"""
function equilibrium_check(tol, window, heat_capacity)
    history = NTuple{3, Float64}[]
    function check!(sim, t, T̄, H)
        push!(history, (t, T̄, H))
        filter!(s -> t - s[1] <= window, history)
        # slack for progress times that don't fall exactly on whole windows
        (length(history) >= 3 && t >= 1.99 * window && t - history[1][1] >= 0.99 * window) || return NaN

        gap, H̄ = projected_change(getindex.(history, 2), getindex.(history, 3))
        if (!isfinite(gap) || abs(gap) < tol) && abs(H̄) * window / heat_capacity < tol
            @info "Deep equilibrium: projected remaining change of ⟨T⟩ $(round(gap, sigdigits=2)) °C (tolerance $(tol) °C), mean surface " *
                  "heat flux $(round(H̄, sigdigits=2)) W/m² over the last $(round(window / 365days, digits=1)) years. Stopping at $(prettytime(t))."
            sim.running = false
        end
        return gap
    end
    return check!
end

"""
    progress_callback(model, heat_flux, equilibrium)

Callback function that logs the run's progress (Δt, CFL, ⟨T⟩, the surface heat flux `heat_flux()`, ⟨KE⟩), and stops at deep equilibrium
if `equilibrium` is an `equilibrium_check`.
"""
function progress_callback(model, heat_flux, equilibrium)
    mean_T = Field(Average(model.tracers.T))
    mean_KE = Field(Average(@at (Center, Center, Center) (model.velocities.u^2 + model.velocities.v^2 + model.velocities.w^2) / 2))

    function progress(sim)
        compute!(mean_T)
        compute!(mean_KE)
        T̄ = Array(interior(mean_T))[1]
        KE = Array(interior(mean_KE))[1]
        H = heat_flux()
        t = sim.model.clock.time
        gap = isnothing(equilibrium) || !isfinite(T̄) ? NaN : equilibrium(sim, t, T̄, H)

        @info "Time: $(prettytime(t)), Δt: $(prettytime(sim.Δt)), CFL: $(round(AdvectiveCFL(sim.Δt)(sim.model), digits=3)), " *
              "⟨T⟩: $(round(T̄, digits=3)) °C, surface heat flux: $(round(H, sigdigits=3)) W/m², ⟨KE⟩: $(round(KE, sigdigits=3)) m²/s²" *
              (isfinite(gap) ? ", projected ⟨T⟩ change: $(round(gap, sigdigits=2)) °C" : "")
    end
    return progress
end

"""
    add_progress_callbacks!(simulation, relaxation; cfl, max_Δt, equilibrium = nothing)

Log progress every `PROGRESS_INTERVAL` iterations (stopping at deep equilibrium if `equilibrium` is an `equilibrium_check`), and adapt
Δt to the advective `cfl`, up to `max_Δt` (s), every `WIZARD_INTERVAL` iterations.
"""
function add_progress_callbacks!(simulation, relaxation; cfl, max_Δt, equilibrium = nothing)
    model = simulation.model
    progress = progress_callback(model, surface_heat_flux(model, relaxation), equilibrium)
    simulation.callbacks[:progress] = Callback(progress, IterationInterval(PROGRESS_INTERVAL))

    wizard = TimeStepWizard(; cfl, max_change = MAX_Δt_CHANGE, max_Δt)
    simulation.callbacks[:wizard] = Callback(wizard, IterationInterval(WIZARD_INTERVAL))
    return nothing
end
