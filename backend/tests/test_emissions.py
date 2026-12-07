import unittest

from backend.app.emissions import estimate_leg_co2
from backend.app.schemas import VehicleSpec
from backend.app.tomtom_routing import Leg


class ElevationEmissionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.vehicle = VehicleSpec(type="van", capacity_kg=800)

    def test_uphill_increases_emissions_and_downhill_reduces_them(self) -> None:
        flat = estimate_leg_co2(Leg(10, 20), self.vehicle, 200)
        uphill = estimate_leg_co2(
            Leg(10, 20, ascent_m=300), self.vehicle, 200
        )
        downhill = estimate_leg_co2(
            Leg(10, 20, descent_m=300), self.vehicle, 200
        )

        self.assertGreater(uphill, flat)
        self.assertLess(downhill, flat)

    def test_flat_road_estimate_preserves_existing_payload_formula(self) -> None:
        estimate = estimate_leg_co2(Leg(10, 20), self.vehicle, 200)

        self.assertAlmostEqual(estimate, 2.68 * 10 * (1 + 0.5 * 200 / 800))


if __name__ == "__main__":
    unittest.main()
