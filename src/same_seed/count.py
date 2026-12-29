"""How many repetitions is a group of runs really worth?

The input is a table: one line per run, one column per world (see tap.py). Each cell is the number that the script
of this run gives in this world. If two runs share their luck, their lines go up and down together.
"""

from dataclasses import dataclass

import numpy as np
from scipy.special import stdtrit  # quantiles of the t distribution


@dataclass(frozen=True)
class Worth:
    runs: int
    shared: float  # part of its luck that a run has in common with another run: 0 is nothing, 1 is everything
    runs_error: float  # standard error of shared, because these are only some of all possible runs
    worlds_error: float  # and because these are only some of all possible worlds
    spread: float  # standard deviation of one run over the worlds: how much luck there is

    def range(self) -> tuple[float, float]:
        """95 percent range for the shared luck of all runs of this kind. Rough if there are fewer than 10 runs."""
        reach = np.hypot(stdtrit(self.runs - 1, 0.975) * self.runs_error, 1.96 * self.worlds_error)
        return tuple(float(min(max(end, 0), 1)) for end in (self.shared - reach, self.shared + reach))

    def repetitions(self, runs: int | None = None) -> float:
        """So many independent runs would give an average that is just as certain."""
        n = runs or self.runs
        return n / (1 + (n - 1) * min(max(self.shared, 0), 1))

    def ceiling(self) -> float:
        """More runs of the same kind are never worth more than this."""
        return 1 / self.shared if self.shared > 0 else float("inf")


def never_changes(table: np.ndarray) -> np.ndarray:
    """The runs whose number is the same in every world. They have no luck, so they cannot share it."""
    table = np.asarray(table, dtype=float)
    return np.ptp(table, axis=1) <= 1e-12 * np.abs(table).max(axis=1)


def worth(table: np.ndarray) -> Worth:
    """Shared luck = average covariance of two runs, divided by the average variance of one run.

    The average of N runs then has the variance V * (1 + (N - 1) * shared) / N instead of V / N.
    Both errors are jackknifes: leave out one run (or one world) at a time and look how much the answer moves.
    """
    table = np.asarray(table, dtype=float)
    n, worlds = table.shape
    if n < 3 or worlds < 3:
        raise ValueError("At least 3 runs and 3 worlds are needed")
    if never_changes(table).any():
        raise ValueError("A number that is the same in every world has no luck to share")
    centred = table - table.mean(axis=1, keepdims=True)
    everyone = centred.sum(axis=0)
    own = (centred**2).sum(axis=1)  # variance of each run, times (worlds - 1)
    others = centred @ everyone - own  # sum of its covariances with all other runs, times the same
    shared = others.sum() / own.sum() / (n - 1)

    # Leaving out one run removes its variance once and its covariances twice.
    without_run = (others.sum() - 2 * others) / (own.sum() - own) / (n - 2)
    squares = (centred**2).sum(axis=0)
    without_world = (others.sum() - (everyone**2 - squares)) / (own.sum() - squares) / (n - 1)
    errors = [np.sqrt((len(some) - 1) * some.var()) for some in (without_run, without_world)]
    return Worth(n, float(shared), *map(float, errors), float(np.sqrt(own.mean() / (worlds - 1))))


def equal_pairs(draws: list) -> float:
    """Share of the pairs of runs that drew exactly the same thing."""
    n = len(draws)
    counts: dict = {}
    for draw in draws:
        counts[draw] = counts.get(draw, 0) + 1
    return sum(k * (k - 1) for k in counts.values()) / (n * (n - 1))


def wrong_crowds(table: np.ndarray, truth: float) -> float:
    """In which part of the worlds does the majority of the runs name the wrong side?

    A run votes with the sign of its number, the truth is a sign too, and a crowd that is split in two halves counts
    as half wrong.
    """
    votes = np.sign(np.round(table, 9)).sum(axis=0) * np.sign(truth)
    return float(np.mean((votes < 0) + 0.5 * (votes == 0)))


def own_worlds(table: np.ndarray, crowds: int, rng: np.random.Generator) -> np.ndarray:
    """The repair: every run draws a world for itself. One column for each new crowd.

    Two runs may draw the same world by chance. If we forbid it, a crowd uses up the worlds that we have, and its
    average seems to move less than it does: with as many runs as worlds it would not move at all.
    """
    n, worlds = table.shape
    return np.take_along_axis(np.asarray(table), rng.integers(0, worlds, size=(n, crowds)), axis=1)
