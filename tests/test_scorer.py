import unittest

import numpy as np
import torch

from route_optimizer.policies.scorer import (
    FEATURE_NAMES,
    RouteInputs,
    StopScorer,
    build_route,
    nearest_neighbor_demonstrations,
    stop_features,
)


class ScorerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.inputs = RouteInputs(
            distances_km=np.array(
                [[0.0, 3.0, 5.0], [3.0, 0.0, 2.0], [5.0, 2.0, 0.0]]
            ),
            travel_times_min=np.array(
                [[0.0, 6.0, 10.0], [6.0, 0.0, 4.0], [10.0, 4.0, 0.0]]
            ),
            demand=np.array([0.0, 0.25, 0.5]),
            deadlines_min=np.array([1440.0, 60.0, 90.0]),
        )

    def test_feature_order_and_shape(self) -> None:
        visited = np.array([True, False, False])
        features, visited_mask = stop_features(self.inputs, 0, 0.0, visited)

        self.assertEqual(
            FEATURE_NAMES,
            (
                "travel_time_from_here",
                "distance_from_here",
                "demand_fraction",
                "deadline_slack",
            ),
        )
        self.assertEqual(features.shape, (3, 4))
        np.testing.assert_allclose(
            features[1],
            [0.6, 0.6, 0.25, 60.0 / 1440.0],
            rtol=1e-5,
        )
        np.testing.assert_array_equal(visited_mask, visited)

    def test_demonstration_masks_are_state_snapshots(self) -> None:
        _, visited_rows, actions = nearest_neighbor_demonstrations(self.inputs)

        self.assertEqual(visited_rows.shape, (2, 3))
        np.testing.assert_array_equal(visited_rows[0], [True, False, False])
        self.assertEqual(visited_rows[1].sum(), 2)
        self.assertTrue(all(not visited_rows[row, action] for row, action in enumerate(actions)))

    def test_visited_stops_are_never_selected_and_route_is_permutation(self) -> None:
        scorer = StopScorer()
        with torch.no_grad():
            for parameter in scorer.parameters():
                parameter.zero_()

        visited = torch.tensor([[True, True, False]])
        features = torch.zeros((1, 3, 4))
        selected = int(scorer(features, visited).argmax(dim=1).item())
        self.assertEqual(selected, 2)

        route = build_route(scorer, self.inputs)
        self.assertEqual(route[0], 0)
        self.assertEqual(sorted(route), [0, 1, 2])


if __name__ == "__main__":
    unittest.main()
