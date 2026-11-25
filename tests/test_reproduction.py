import unittest

from route_optimizer.eval.reproduction import select_train_test_routes, within_tolerance


class ReproductionTests(unittest.TestCase):
    def test_split_is_deterministic_and_disjoint(self) -> None:
        routes = {f"route-{index}": object() for index in range(10)}
        first_train, first_test = select_train_test_routes(
            routes, test_route_count=3, seed=1000
        )
        second_train, second_test = select_train_test_routes(
            routes, test_route_count=3, seed=1000
        )

        self.assertEqual([item for item in first_test], [item for item in second_test])
        self.assertEqual(len(first_test), 3)
        self.assertTrue(set(first_train).isdisjoint(first_test))

    def test_tolerance_uses_relative_or_absolute_threshold(self) -> None:
        self.assertTrue(within_tolerance(101.0, 100.0, relative_tolerance=0.01))
        self.assertFalse(within_tolerance(102.0, 100.0, relative_tolerance=0.01))
        self.assertTrue(
            within_tolerance(
                53.0,
                52.0,
                relative_tolerance=0.0,
                absolute_tolerance=1.0,
            )
        )


if __name__ == "__main__":
    unittest.main()
