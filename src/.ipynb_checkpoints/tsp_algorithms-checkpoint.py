

#"""Shared algorithms and operators for TSP optimization."""

import math
import random
import numpy as np


# 1. Calculate total tour distance
def calculate_tour_length(route, distance_matrix):
    """Calculate the total length of a closed TSP tour."""
    total_distance = 0

    for i in range(len(route)):
        current_city = route[i]
        next_city = route[(i + 1) % len(route)]

        total_distance += distance_matrix[
            current_city, next_city
        ]

    return total_distance


# 2. Generate a random route
def create_random_route(num_cities):
    """Generate a random permutation of city indices."""
    route = list(range(num_cities))
    random.shuffle(route)

    return route


# 3. Simulated Annealing neighbourhood operator
def two_opt_swap(route):
    """Generate a neighbouring route by reversing a segment."""
    new_route = route.copy()

    i, j = sorted(random.sample(range(len(route)), 2))

    new_route[i:j + 1] = reversed(new_route[i:j + 1])

    return new_route


# 4. Simulated Annealing acceptance probability
def acceptance_probability(
    current_distance,
    new_distance,
    temperature
):
    """Calculate the probability of accepting a new solution."""
    if new_distance < current_distance:
        return 1.0

    if temperature <= 0:
        return 0.0

    delta = new_distance - current_distance

    probability = math.exp(-delta / temperature)

    return probability


# 5. Create the initial GA population
def create_initial_population(population_size, num_cities):
    """Generate a population of random TSP routes."""
    population = []

    for _ in range(population_size):
        route = create_random_route(num_cities)
        population.append(route)

    return population


# 6. Evaluate population fitness
def evaluate_population(population, distance_matrix):
    """Calculate the tour length of every individual."""
    return [
        calculate_tour_length(route, distance_matrix)
        for route in population
    ]


# 7. Tournament selection
def tournament_selection(
    population,
    fitness_scores,
    tournament_size=3
):
    """Select the shortest route from a random tournament."""
    selected_indices = random.sample(
        range(len(population)),
        tournament_size
    )

    winner_index = min(
        selected_indices,
        key=lambda index: fitness_scores[index]
    )

    return population[winner_index].copy()


# 8. Order crossover
def order_crossover(parent1, parent2):
    """Create a valid TSP child using order crossover."""
    size = len(parent1)

    start, end = sorted(
        random.sample(range(size), 2)
    )

    child = [None] * size

    # Copy a segment from the first parent
    child[start:end + 1] = parent1[start:end + 1]

    # Read remaining genes from the second parent
    ordered_genes = (
        parent2[end + 1:] + parent2[:end + 1]
    )

    remaining_genes = [
        gene for gene in ordered_genes
        if gene not in child
    ]

    # Fill empty positions in cyclic order
    position = (end + 1) % size

    for gene in remaining_genes:
        child[position] = gene
        position = (position + 1) % size

    return child


# 9. Inversion mutation
def inversion_mutation(route, mutation_rate=0.2):
    """Reverse a random route segment with a given probability."""
    mutated_route = route.copy()

    if random.random() < mutation_rate:

        start, end = sorted(
            random.sample(range(len(route)), 2)
        )

        mutated_route[start:end + 1] = reversed(
            mutated_route[start:end + 1]
        )

    return mutated_route


def simulated_annealing_budgeted(
    distance_matrix,
    max_evaluations=10000,
    initial_temperature=1000,
    min_temperature=0.01,
    seed=42
):
    """Optimize a TSP tour using a fixed evaluation budget."""

    random.seed(seed)

    current_route = create_random_route(len(distance_matrix))

    current_distance = calculate_tour_length(
        current_route, distance_matrix
    )

    best_route = current_route.copy()
    best_distance = current_distance

    evaluations = 1
    history = [best_distance]

    temperature = initial_temperature

    # Calculate cooling rate from the evaluation budget
    cooling_rate = (
        min_temperature / initial_temperature
    ) ** (1 / max(1, max_evaluations - 2))

    while evaluations < max_evaluations:

        new_route = two_opt_swap(current_route)

        new_distance = calculate_tour_length(
            new_route, distance_matrix
        )

        evaluations += 1

        probability = acceptance_probability(
            current_distance,
            new_distance,
            temperature
        )

        if random.random() < probability:
            current_route = new_route
            current_distance = new_distance

        if current_distance < best_distance:
            best_route = current_route.copy()
            best_distance = current_distance

        history.append(best_distance)

        temperature = max(
            min_temperature,
            temperature * cooling_rate
        )

    return best_route, best_distance, history, evaluations

def genetic_algorithm_budgeted(
    distance_matrix,
    max_evaluations=10000,
    population_size=100,
    tournament_size=3,
    crossover_rate=0.9,
    mutation_rate=0.2,
    elite_size=2,
    seed=42
):
    """Optimize a TSP tour using a fixed evaluation budget."""

    random.seed(seed)

    if not 0 <= elite_size < population_size:
        raise ValueError("Invalid elite size.")

    if population_size > max_evaluations:
        raise ValueError("Population exceeds evaluation budget.")

    if not 1 <= tournament_size <= population_size:
        raise ValueError("Invalid tournament size.")

    num_cities = len(distance_matrix)

    population = create_initial_population(
        population_size, num_cities
    )

    fitness_scores = []
    history = []

    evaluations = 0
    best_distance = float("inf")
    best_route = None

    # Evaluate the initial population
    for route in population:

        distance = calculate_tour_length(
            route, distance_matrix
        )

        fitness_scores.append(distance)
        evaluations += 1

        if distance < best_distance:
            best_distance = distance
            best_route = route.copy()

        history.append(best_distance)

    # Main optimization loop
    while evaluations < max_evaluations:

        ranked_indices = np.argsort(fitness_scores)

        # Preserve elite individuals
        new_population = [
            population[i].copy()
            for i in ranked_indices[:elite_size]
        ]

        new_fitness_scores = [
            fitness_scores[i]
            for i in ranked_indices[:elite_size]
        ]

        while (
            len(new_population) < population_size
            and evaluations < max_evaluations
        ):

            parent1 = tournament_selection(
                population,
                fitness_scores,
                tournament_size
            )

            parent2 = tournament_selection(
                population,
                fitness_scores,
                tournament_size
            )

            if random.random() < crossover_rate:
                child = order_crossover(parent1, parent2)
            else:
                child = parent1.copy()

            child = inversion_mutation(
                child, mutation_rate
            )

            child_distance = calculate_tour_length(
                child, distance_matrix
            )

            evaluations += 1

            new_population.append(child)
            new_fitness_scores.append(child_distance)

            if child_distance < best_distance:
                best_distance = child_distance
                best_route = child.copy()

            history.append(best_distance)

        population = new_population
        fitness_scores = new_fitness_scores

    return best_route, best_distance, history, evaluations

