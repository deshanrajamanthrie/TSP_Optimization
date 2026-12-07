
# Travelling Salesman Problem Optimization

## Project Overview

This project investigates two optimization algorithms
for solving the Travelling Salesman Problem (TSP):

- Simulated Annealing (SA)
- Genetic Algorithm (GA)

The objective is to minimize the total distance of a
closed tour that visits every city exactly once before
returning to the starting city.

This project was developed for the AI for Search and
Optimisation module (UFCEL1-15-M) at UWE Bristol.

## Dataset

The dataset contains 50 cities represented by
two-dimensional X and Y coordinates.

Euclidean distance is used to calculate the distance
between cities.

## Algorithms

### Simulated Annealing

- Random initial solution
- 2-opt neighbourhood search
- Probabilistic acceptance
- Geometric cooling schedule
- Best-so-far solution tracking

### Genetic Algorithm

- Permutation representation
- Random initial population
- Tournament selection
- Order crossover
- Inversion mutation
- Elitism

## Experimental Methodology

Both algorithms are evaluated using:

- Problem sizes of 10, 20, 30, 40 and 50 cities
- 30 independent runs per algorithm per problem size
- 10,000 objective function evaluations per run
- Recorded random seeds
- Identical problem instances
- Hyperparameter tuning through grid search

A total of 300 final experimental runs are conducted.

Performance is evaluated using solution quality,
runtime, convergence, robustness and scalability.

## Statistical Analysis

The statistical analysis includes:

- Mean and standard deviation
- Paired samples t-tests
- Holm-adjusted p-values
- Cohen's dz effect sizes
- 95% confidence intervals

## Project Structure

    TSP_Optimization_Project/
    ├── data/
    │   └── cities.csv
    ├── notebooks/
    ├── src/
    │   └── tsp_algorithms.py
    ├── tests/
    │   └── test_tsp_algorithms.py
    ├── results/
    ├── requirements.txt
    ├── .gitignore
    └── README.md

## Installation

Install the required Python dependencies:

    python -m pip install -r requirements.txt

Place the provided cities.csv dataset inside the
data directory if it is not already available.

## Usage

Launch Jupyter Notebook from the project directory:

    jupyter notebook

Open and execute the notebooks in numerical order.

1. Dataset inspection
2. Simulated Annealing
3. Genetic Algorithm
4. Experimental methodology and hyperparameter tuning
5. Performance evaluation
6. Statistical analysis
7. Comparative visualizations

Experimental results and figures are stored in the
results directory.

## Testing

Run the unit tests from the project root:

    python -m unittest discover -s tests -v

Check Python coding standards:

    python -m pycodestyle src/tsp_algorithms.py tests/test_tsp_algorithms.py

## Reproducibility

Random seeds, hyperparameters and computational
environment details are recorded to support
reproducibility.

Tuning seeds are separate from the final experimental
seeds.

## Results

Detailed experimental results are available in the
results directory, including performance summaries,
statistical tests, convergence histories and figures.

## Limitations

The experiments use a single dataset and fixed
subsets for scalability testing. The findings are
therefore specific to the selected problem instances
and computational budget.

## Generative AI Usage

ChatGPT was used to support algorithm understanding,
implementation guidance, debugging, testing and
documentation.

## Author
Rajamanthrilage Deshan Maduranga
