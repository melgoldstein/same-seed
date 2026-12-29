"""Is "worth" what we say it is: the number of independent runs whose average is just as certain?"""

import numpy as np
import pytest

from same_seed.count import Worth, equal_pairs, never_changes, own_worlds, worth, wrong_crowds


def runs(rng, groups, worlds, own=0.0):
    """One line per run. Runs of one group have the same luck, `own` adds luck that nobody shares."""
    shared = rng.normal(size=(max(groups) + 1, worlds))[groups]
    return shared + own * rng.normal(size=(len(groups), worlds))


def test_copies_are_worth_one_run():
    found = worth(runs(np.random.default_rng(1), [0] * 30, 200))
    assert found.shared == pytest.approx(1)
    assert found.repetitions() == pytest.approx(1)
    assert found.ceiling() == pytest.approx(1)
    assert found.range()[0] > 0.99


def test_independent_runs_are_worth_their_number():
    found = worth(runs(np.random.default_rng(2), list(range(30)), 4000))
    assert found.shared == pytest.approx(0, abs=0.01)
    assert found.repetitions() > 24


@pytest.mark.parametrize("groups, own", [([0] * 10 + list(range(1, 11)), 0.0), ([0] * 12, 1.0), ([0, 0, 1, 1, 2], 0.5)])
def test_worth_says_how_certain_the_average_is(groups, own):
    """The check that does not use our formula: how much does the average of all runs really move?"""
    table = runs(np.random.default_rng(3), groups, 40_000, own)
    really = table.var(axis=1).mean() / table.mean(axis=0).var()
    assert worth(table).repetitions() == pytest.approx(really, rel=0.02)


def copies_with_chance(rng, runs_wanted=24):
    return [0 if rng.random() < 0.6 else k for k in range(1, runs_wanted + 1)], 0.0


def one_of_two_seeds(rng, runs_wanted=30):
    return [int(rng.random() < 0.5) for _ in range(runs_wanted)], 0.0


def half_of_the_luck_is_shared(rng, runs_wanted=30):
    return [0] * runs_wanted, 1.0


@pytest.mark.parametrize(
    "kind, truth", [(copies_with_chance, 0.36), (one_of_two_seeds, 0.5), (half_of_the_luck_is_shared, 0.5)]
)
def test_the_range_holds_the_truth_about_as_often_as_it_says(kind, truth):
    rng, hits = np.random.default_rng(4), 0
    for _ in range(300):
        groups, own = kind(rng)
        low, high = worth(runs(rng, groups, 200, own)).range()
        hits += low <= truth <= high
    assert 0.9 <= hits / 300 <= 0.99


def test_the_size_of_the_numbers_does_not_matter():
    table = runs(np.random.default_rng(7), [0, 0, 1, 2], 50)
    plain, tiny = worth(table), worth(table * 1e-12)
    assert (tiny.shared, tiny.runs_error) == pytest.approx((plain.shared, plain.runs_error))


def test_a_run_without_luck_is_refused_and_not_counted_as_independent():
    table = runs(np.random.default_rng(8), [0, 0, 0, 1], 50)
    table[1] = 1e9 + 0.1
    assert never_changes(table).tolist() == [False, True, False, False]
    with pytest.raises(ValueError, match="same in every world"):
        worth(table)
    with pytest.raises(ValueError, match="At least 3"):
        worth(table[:2])


def test_more_runs_of_the_same_kind():
    assert Worth(30, 0.5, 0, 0, 1).repetitions(1000) == pytest.approx(2, abs=0.01)
    assert Worth(30, -0.01, 0, 0, 1).repetitions() == 30
    assert Worth(30, 0.0, 0, 0, 1).ceiling() == float("inf")


def test_equal_pairs():
    assert equal_pairs([1, 1, 1, 1]) == 1
    assert equal_pairs([1, 2, 3, 4]) == 0
    assert equal_pairs([1, 1, 2, 3]) == pytest.approx(1 / 6)


def test_wrong_crowds_counts_a_split_crowd_as_half_wrong():
    table = np.array([[1, -1, 1, 0], [1, -1, -1, 0], [1, 1, 0, 0]])
    assert wrong_crowds(table, truth=+0.2) == (0 + 1 + 0.5 + 0.5) / 4
    assert wrong_crowds(table, truth=-0.2) == (1 + 0 + 0.5 + 0.5) / 4


def test_the_repair_gives_every_run_its_own_luck():
    table = np.arange(12)[:, None] * 100 + np.arange(50)  # tens and ones say which world a number comes from
    crowds = own_worlds(table, 200, np.random.default_rng(5))
    assert crowds.shape == (12, 200)
    assert (crowds // 100 == np.arange(12)[:, None]).all()
    assert np.mean([len(set(column)) for column in (crowds % 100).T]) > 10


@pytest.mark.parametrize("n, worlds", [(20, 20), (12, 200)])
def test_copies_with_seeds_of_their_own_move_like_independent_runs(n, worlds):
    luck = np.random.default_rng(6).normal(size=(1, worlds)).repeat(n, axis=0)
    averages = own_worlds(luck, 20000, np.random.default_rng(7)).mean(axis=0)
    assert averages.std() == pytest.approx(luck[0].std() / n**0.5, rel=0.03)


def test_shared_luck_stays_between_nothing_and_everything():
    luck = np.random.default_rng(8).normal(size=(3, 50))
    opposite = np.concatenate([luck, -luck])  # the average of these six is always 0
    copies = np.repeat(luck[:1], 5, axis=0) + 0.01 * np.random.default_rng(9).normal(size=(5, 50))
    assert worth(opposite).shared < 0 and worth(opposite).repetitions() == 6
    for table in (opposite, copies):
        low, high = worth(table).range()
        assert 0 <= low <= high <= 1
