
"""Unit tests for TSP optimization algorithms."""

import random
import unittest

import numpy as np

from src.tsp_algorithms import (
    calculate_tour_length,
    create_random_route,
    two_opt_swap,
    acceptance_probability,
    create_initial_population,
    evaluate_population,
    tournament_selection,
    order_crossover,
    inversion_mutation,
    simulated_annealing_budgeted,
    genetic_algorithm_budgeted
)


class TestTSPAlgorithms(unittest.TestCase):
    """Test TSP functions and optimization algorithms."""

    def setUp(self):
        """Create a small deterministic TSP problem."""
        random.seed(42)

        self.coordinates = np.array([
            [0, 0],
            [1, 0],
            [1, 1],
            [0, 1]
        ])

        self.distance_matrix = np.linalg.norm(
            self.coordinates[:, None]
            - self.coordinates[None, :],
            axis=2
        )

        self.route = [0, 1, 2, 3]
        self.num_cities = 4

    def test_tour_length(self):
        """Check the distance of a closed square tour."""
        distance = calculate_tour_length(
            self.route,
            self.distance_matrix
        )

        self.assertAlmostEqual(distance, 4.0)

    def test_random_route(self):
        """Ensure random routes contain every city once."""
        route = create_random_route(self.num_cities)

        self.assertEqual(
            sorted(route),
            list(range(self.num_cities))
        )

    def test_two_opt(self):
        """Ensure 2-opt produces a valid route."""
        original_route = self.route.copy()
        new_route = two_opt_swap(self.route)

        self.assertEqual(
            sorted(new_route),
            sorted(self.route)
        )

        self.assertEqual(self.route, original_route)

    def test_acceptance_probability(self):
        """Check acceptance of better and worse routes."""
        self.assertEqual(
            acceptance_probability(100, 90, 10),
            1.0
        )

        probability = acceptance_probability(
            100, 110, 10
        )

        self.assertAlmostEqual(
            probability,
            np.exp(-1)
        )

    def test_population_and_selection(self):
        """Validate population creation and selection."""
        population = create_initial_population(
            10, self.num_cities
        )

        self.assertEqual(len(population), 10)

        for route in population:
            self.assertEqual(
                sorted(route),
                list(range(self.num_cities))
            )

        scores = evaluate_population(
            population,
            self.distance_matrix
        )

        self.assertEqual(len(scores), 10)

        parent = tournament_selection(
            population,
            scores,
            tournament_size=3
        )

        self.assertIn(parent, population)

    def test_crossover_and_mutation(self):
        """Check permutation validity of genetic operators."""
        parent1 = [0, 1, 2, 3]
        parent2 = [3, 2, 0, 1]

        for _ in range(100):
            child = order_crossover(parent1, parent2)

            mutated = inversion_mutation(
                child,
                mutation_rate=1.0
            )

            self.assertEqual(
                sorted(child),
                list(range(self.num_cities))
            )

            self.assertEqual(
                sorted(mutated),
                list(range(self.num_cities))
            )

    def test_simulated_annealing(self):
        """Validate SA results and evaluation budget."""
        route, distance, history, evaluations = (
            simulated_annealing_budgeted(
                self.distance_matrix,
                max_evaluations=100,
                seed=42
            )
        )

        self.assertEqual(evaluations, 100)
        self.assertEqual(len(history), 100)

        self.assertEqual(
            sorted(route),
            list(range(self.num_cities))
        )

        self.assertAlmostEqual(
            distance,
            calculate_tour_length(
                route, self.distance_matrix
            )
        )

        self.assertTrue(
            np.all(np.diff(history) <= 0)
        )

    def test_genetic_algorithm(self):
        """Validate GA results and evaluation budget."""
        route, distance, history, evaluations = (
            genetic_algorithm_budgeted(
                self.distance_matrix,
                max_evaluations=100,
                population_size=10,
                seed=42
            )
        )

        self.assertEqual(evaluations, 100)
        self.assertEqual(len(history), 100)

        self.assertEqual(
            sorted(route),
            list(range(self.num_cities))
        )

        self.assertAlmostEqual(
            distance,
            calculate_tour_length(
                route, self.distance_matrix
            )
        )

        self.assertTrue(
            np.all(np.diff(history) <= 0)
        )

    def test_reproducibility(self):
        """Verify identical results using identical seeds."""
        algorithms = [
            (simulated_annealing_budgeted, {}),
            (
                genetic_algorithm_budgeted,
                {"population_size": 10}
            )
        ]

        for algorithm, parameters in algorithms:
            first = algorithm(
                self.distance_matrix,
                max_evaluations=100,
                seed=42,
                **parameters
            )

            second = algorithm(
                self.distance_matrix,
                max_evaluations=100,
                seed=42,
                **parameters
            )

            self.assertEqual(first[0], second[0])
            self.assertAlmostEqual(first[1], second[1])

            np.testing.assert_allclose(
                first[2], second[2]
            )


if __name__ == "__main__":
    unittest.main()
