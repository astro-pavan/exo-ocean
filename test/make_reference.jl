# Write the reference outputs that runtests.jl compares against, from the code as it is now:
#   julia --project=. test/make_reference.jl
# Rerun only after a change that is meant to alter the model's output.
const REFERENCE_DIR = get(ENV, "EXO_OCEAN_TEST_REFERENCE", joinpath(@__DIR__, "reference"))

rm(REFERENCE_DIR; force = true, recursive = true)
mkpath(REFERENCE_DIR)
ENV["EXO_OCEAN_OUTPUT"] = REFERENCE_DIR
include(joinpath(@__DIR__, "cases.jl"))

run_cases()
