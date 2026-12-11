# Physical constants, SI units unless stated

const omega_Earth = 7.29e-5    # rad/s; a planet with rotation period P days has Ω = omega_Earth / P
const R_Earth = 6371000    # m
const solar_constant = 1361    # W/m²
const g_Earth = 9.81    # m/s²
const GAS_CONSTANT = 8.314462618    # J/(mol K)
const ZERO_CELSIUS = 273.15    # K
const PA_PER_BAR = 1e5

# Ocean
const rho_seawater = 1026    # kg/m³
const cp_seawater = 3994.0    # J/(kg K)
const THERMAL_EXPANSION = 2e-4    # 1/K, of the linear equation of state
const C_Bottom_Drag = 1e-2    # quadratic bottom drag coefficient
const Q_surface = 30    # W/(m² K), SST restoring coefficient (Haney 1971)

# Atmosphere
const rho_air = 1.2    # kg/m³
const cp_air = 1004.0    # J/(kg K)
const R_specific_air = 287.0    # J/(kg K), dry air
const C_D_wind = 0.002    # bulk drag coefficient of a prescribed wind_field
const C_surface_drag = 1e-3
const N2_MOLAR_MASS = 28.0134e-3    # kg/mol, the background gas in CLERO (src/climate/climate_emulator.py)
const VON_KARMAN = 0.4
