import unittest
from unittest.mock import patch

from backend.app.elevation import (
    MAX_LOCATIONS_PER_REQUEST,
    elevation_changes,
    fetch_elevations,
    sample_polyline,
)


class ElevationTests(unittest.TestCase):
    def test_samples_single_point_route_without_inventing_a_grade(self) -> None:
        point = (12.9, 77.6)

        self.assertEqual(sample_polyline([point]), [point])

    def test_samples_route_geometry_at_fixed_spacing_and_keeps_endpoints(self) -> None:
        sampled = sample_polyline([(0.0, 0.0), (0.02, 0.0)])

        self.assertEqual(sampled[0], (0.0, 0.0))
        self.assertEqual(sampled[-1], (0.02, 0.0))
        self.assertGreater(len(sampled), 2)

    def test_elevation_changes_sums_climbs_and_descents(self) -> None:
        points = [(0.0, 0.0), (0.0, 0.01), (0.0, 0.02), (0.0, 0.03)]
        elevations = {
            points[0]: 100.0,
            points[1]: 120.0,
            points[2]: 115.0,
            points[3]: 130.0,
        }

        self.assertEqual(elevation_changes(points, elevations), (35.0, 5.0))

    def test_fetch_elevations_splits_requests_at_provider_limit(self) -> None:
        points = [(float(index), 0.0) for index in range(MAX_LOCATIONS_PER_REQUEST + 1)]
        batches = []

        def fake_fetch(batch):
            batches.append(batch)
            return [point[0] for point in batch]

        with patch(
            "backend.app.elevation._fetch_elevation_batch",
            side_effect=fake_fetch,
        ):
            result = fetch_elevations(points)

        self.assertEqual([len(batch) for batch in batches], [100, 1])
        self.assertEqual(result[points[-1]], points[-1][0])


if __name__ == "__main__":
    unittest.main()
