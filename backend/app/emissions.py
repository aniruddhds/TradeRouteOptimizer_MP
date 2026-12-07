from .schemas import VehicleSpec
from .tomtom_routing import Leg

CO2_PER_KM = 2.68
LOAD_WEIGHT = 0.5

_CURB_MASS_KG = {
    "van": 2500.0,
    "small_truck": 4500.0,
    "ev_van": 3000.0,
}
_DIESEL_CO2_KG_PER_KWH_TRACTION = 3.6 * 2.68 / (35.8 * 0.25)
_EV_CO2_KG_PER_KWH_TRACTION = 0.7 / 0.9
_DESCENT_RECOVERY = {"van": 0.25, "small_truck": 0.25, "ev_van": 0.65}
_MAX_DESCENT_CREDIT_FRACTION = 0.2


def estimate_leg_co2(
    leg: Leg,
    vehicle: VehicleSpec,
    remaining_load_kg: float,
) -> float:
    payload_factor = (
        1 + LOAD_WEIGHT * remaining_load_kg / vehicle.capacity_kg
    )
    flat_road_co2 = CO2_PER_KM * leg.distance_km * payload_factor
    gross_mass_kg = _CURB_MASS_KG[vehicle.type] + remaining_load_kg
    potential_energy_kwh = 9.81 * gross_mass_kg / 3_600_000
    energy_factor = (
        _EV_CO2_KG_PER_KWH_TRACTION
        if vehicle.type == "ev_van"
        else _DIESEL_CO2_KG_PER_KWH_TRACTION
    )
    uphill_co2 = (
        potential_energy_kwh * leg.ascent_m * energy_factor
    )
    downhill_credit = min(
        potential_energy_kwh
        * leg.descent_m
        * energy_factor
        * _DESCENT_RECOVERY[vehicle.type],
        flat_road_co2 * _MAX_DESCENT_CREDIT_FRACTION,
    )
    return max(0.0, flat_road_co2 + uphill_co2 - downhill_credit)
