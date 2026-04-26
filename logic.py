from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np


@dataclass
class ACSConfig:
    num_ants: int = 30
    alpha: float = 1.0
    beta: float = 2.0
    evaporation_rate: float = 0.5
    q: float = 100.0
    MAX_ITERATIONS: int = 40


class ACSPathfinder:
    """
    Ant Colony System style solver for TSP-like pathfinding over cities.
    """

    def __init__(
        self,
        cities: Sequence[Tuple[float, float]],
        config: ACSConfig | None = None,
        rng_seed: int | None = None,
    ) -> None:
        self.config = config or ACSConfig()
        self.rng = np.random.default_rng(rng_seed)
        self.iteration: int = 0
        self.best_distance: float = float("inf")
        self.best_tour: List[int] = []
        self.last_tours: List[List[int]] = []
        self.start_city: int = 0
        self.set_cities(cities)

    @staticmethod
    def generate_random_cities(
        count: int = 20,
        width: int = 800,
        height: int = 600,
        margin: int = 50,
        rng_seed: int | None = None,
    ) -> List[Tuple[float, float]]:
        rng = np.random.default_rng(rng_seed)
        xs = rng.uniform(margin, width - margin, size=count)
        ys = rng.uniform(margin, height - margin, size=count)
        return list(zip(xs.tolist(), ys.tolist()))

    def set_cities(self, cities: Sequence[Tuple[float, float]]) -> None:
        self.cities = np.array(cities, dtype=np.float64)
        self.num_cities = len(cities)
        self.start_city = min(self.start_city, max(self.num_cities - 1, 0))
        self.distance_matrix = self._build_distance_matrix(self.cities)
        # Heuristic matrix eta_ij = 1 / d_ij
        self.heuristic_matrix = np.where(
            self.distance_matrix > 0.0, 1.0 / self.distance_matrix, 0.0
        )
        # Start with uniform pheromone level on valid edges.
        self.pheromone_matrix = np.ones_like(self.distance_matrix, dtype=np.float64)
        np.fill_diagonal(self.pheromone_matrix, 0.0)
        self.iteration = 0
        self.best_distance = float("inf")
        self.best_tour = []
        self.last_tours = []

    def set_start_city(self, city_index: int) -> None:
        if self.num_cities == 0:
            self.start_city = 0
            return
        self.start_city = int(np.clip(city_index, 0, self.num_cities - 1))

    @staticmethod
    def _build_distance_matrix(cities: np.ndarray) -> np.ndarray:
        diffs = cities[:, np.newaxis, :] - cities[np.newaxis, :, :]
        dist = np.sqrt(np.sum(diffs * diffs, axis=2))
        return dist

    def _transition_probabilities(
        self, current_city: int, unvisited_mask: np.ndarray
    ) -> np.ndarray:
        """
        Compute transition probabilities:
          p_ij = (tau_ij^alpha * eta_ij^beta) / sum_k(tau_ik^alpha * eta_ik^beta)

        where:
          tau_ij = pheromone on edge (i, j)
          eta_ij = heuristic desirability = 1 / distance(i, j)
        """
        tau = np.power(self.pheromone_matrix[current_city], self.config.alpha)
        eta = np.power(self.heuristic_matrix[current_city], self.config.beta)
        numerators = tau * eta * unvisited_mask
        denom = np.sum(numerators)
        if denom <= 0.0:
            # Fallback: uniform distribution across unvisited cities.
            candidate_count = int(np.sum(unvisited_mask))
            if candidate_count == 0:
                return numerators
            return unvisited_mask / candidate_count
        return numerators / denom

    def _build_single_tour(self, start_city: int | None = None) -> Tuple[List[int], float]:
        if start_city is None:
            start_city = self.start_city
        tour = [start_city]
        visited = np.zeros(self.num_cities, dtype=np.float64)
        visited[start_city] = 1.0

        while len(tour) < self.num_cities:
            current = tour[-1]
            unvisited_mask = 1.0 - visited
            probs = self._transition_probabilities(current, unvisited_mask)
            next_city = int(self.rng.choice(self.num_cities, p=probs))
            tour.append(next_city)
            visited[next_city] = 1.0

        distance = self._tour_distance(tour)
        return tour, distance

    def _tour_distance(self, tour: Sequence[int]) -> float:
        if not tour:
            return 0.0
        idx_from = np.array(tour, dtype=np.int32)
        idx_to = np.roll(idx_from, -1)
        return float(np.sum(self.distance_matrix[idx_from, idx_to]))

    def _evaporate(self) -> None:
        self.pheromone_matrix *= 1.0 - self.config.evaporation_rate
        self.pheromone_matrix = np.clip(self.pheromone_matrix, 1e-6, None)
        np.fill_diagonal(self.pheromone_matrix, 0.0)

    def _deposit_from_all_ants(self, tours: Sequence[Sequence[int]], distances: np.ndarray) -> None:
        deposits = np.zeros_like(self.pheromone_matrix)
        for tour, dist in zip(tours, distances):
            if dist <= 0.0:
                continue
            delta = self.config.q / dist
            idx_from = np.array(tour, dtype=np.int32)
            idx_to = np.roll(idx_from, -1)
            deposits[idx_from, idx_to] += delta
            deposits[idx_to, idx_from] += delta
        self.pheromone_matrix += deposits
        np.fill_diagonal(self.pheromone_matrix, 0.0)

    @property
    def is_completed(self) -> bool:
        return self.iteration >= self.config.MAX_ITERATIONS

    def run_iteration(self) -> None:
        if self.is_completed:
            return

        tours: List[List[int]] = []
        distances = np.zeros(self.config.num_ants, dtype=np.float64)

        for ant in range(self.config.num_ants):
            tour, dist = self._build_single_tour()
            tours.append(tour)
            distances[ant] = dist
            if dist < self.best_distance:
                self.best_distance = dist
                self.best_tour = tour

        # Global pheromone update occurs only after all ants complete tours.
        self.last_tours = tours
        self._evaporate()
        self._deposit_from_all_ants(tours, distances)
        self.iteration += 1
