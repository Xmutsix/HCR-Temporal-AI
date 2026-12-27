"""Small, reproducible evolution strategy for a compact controller genome.

This module deliberately evolves a compact vector, not the entire visual encoder.
The vision/temporal model can later provide features to this controller.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


@dataclass
class EvolutionConfig:
    population_size: int = 8
    elite_count: int = 2
    mutation_sigma: float = 0.08
    mutation_decay: float = 0.995
    seed: int = 42


class EvolutionEngine:
    """Rank-based elitist evolution with bounded, reproducible Gaussian mutation."""

    def __init__(self, genome_size: int, config=None, directory="evolution"):
        if genome_size <= 0:
            raise ValueError("genome_size must be positive")
        self.config = config or EvolutionConfig()
        if self.config.population_size < 2:
            raise ValueError("population_size must be >= 2")
        if not 1 <= self.config.elite_count < self.config.population_size:
            raise ValueError("elite_count must be in [1, population_size)")
        self.genome_size = int(genome_size)
        self.directory = Path(directory)
        self.rng = np.random.default_rng(self.config.seed)
        self.generation = 0
        self.sigma = float(self.config.mutation_sigma)
        self.population = self.rng.normal(
            0.0, 0.05, size=(self.config.population_size, self.genome_size)
        ).astype(np.float32)
        self.fitness = np.full(self.config.population_size, np.nan, dtype=np.float64)
        self.episodes = [None] * self.config.population_size

    def record_result(self, index: int, distance_m: float, coins: int,
                      crashed: bool, fuel_empty: bool, record_bonus: float = 0.0):
        if not 0 <= index < len(self.population):
            raise IndexError(index)
        if distance_m < 0 or coins < 0:
            raise ValueError("distance and coins must be non-negative")
        # Distance dominates; coins are deliberately a small secondary objective.
        # Crashing is recorded but not allowed to outweigh a much longer run.
        coin_weight = 2.0
        crash_penalty = min(float(distance_m) * 0.02, 25.0) if crashed else 0.0
        score = float(distance_m) + coin_weight * int(coins) + float(record_bonus) - crash_penalty
        self.fitness[index] = score
        self.episodes[index] = {
            "distance_m": float(distance_m), "coins": int(coins),
            "crashed": bool(crashed), "fuel_empty": bool(fuel_empty),
            "fitness": score,
        }
        return score

    def next_generation(self):
        if not np.isfinite(self.fitness).all():
            raise RuntimeError("every population member needs a completed episode before selection")
        order = np.argsort(self.fitness)[::-1]
        elites = self.population[order[:self.config.elite_count]].copy()
        next_pop = [g.copy() for g in elites]
        while len(next_pop) < self.config.population_size:
            parent = elites[int(self.rng.integers(0, len(elites)))]
            child = parent + self.rng.normal(
                0.0, self.sigma, size=self.genome_size
            ).astype(np.float32)
            next_pop.append(child.astype(np.float32))
        self.population = np.stack(next_pop)
        self.generation += 1
        self.sigma *= float(self.config.mutation_decay)
        self.fitness.fill(np.nan)
        self.episodes = [None] * self.config.population_size
        return order.tolist()

    def save(self):
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.directory / f"generation_{self.generation:05d}.npz"
        tmp = path.with_suffix(".npz.tmp")
        with open(tmp, "wb") as stream:
            np.savez_compressed(
                stream, population=self.population, fitness=self.fitness,
                generation=np.asarray(self.generation), sigma=np.asarray(self.sigma),
                config=json.dumps(asdict(self.config)),
            )
        os.replace(tmp, path)
        history = self.directory / "episodes.jsonl"
        with history.open("a", encoding="utf-8") as stream:
            for index, episode in enumerate(self.episodes):
                if episode is not None:
                    stream.write(json.dumps({
                        "generation": self.generation, "agent": index, **episode
                    }, ensure_ascii=False) + "\n")
        return path
