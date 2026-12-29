"""The report: right numbers in, right words out."""

import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from same_seed.check import Group, gather, pick, report, written_seeds

# A tiny "experiment": the number is the average of 20 random numbers, plus the draw itself.
SCRIPT = """import json
import numpy as np
rng = np.random.default_rng({seed})
x = rng.random(20)
json.dump({{"new": x[:10].mean(), "old": {{"score": x[10:].mean()}}, "list": [1, 2]}}, open("result.json", "w"))
"""
WHAT = "new - old.score"


@pytest.fixture
def runs(tmp_path):
    def make(seeds):
        folders = {}
        for k, seed in enumerate(seeds):
            folder = folders[f"run-{k}"] = tmp_path / f"run-{k}"
            folder.mkdir()
            (folder / "analysis.py").write_text(SCRIPT.format(seed=seed))
        return folders

    return make


def check(folders, worlds=60):
    return gather(folders, worlds, "analysis.py", "result.json", WHAT, workers=1)


def test_pick_reads_fields_lists_and_differences():
    text = '{"a": 3, "b": {"c": 1.5}, "d": [10, 20]}'
    assert [pick(text, what) for what in ("a", "b.c", "d.1", "a - b.c", "d.1 - a - b.c")] == [3, 1.5, 20, 1.5, 15.5]


@pytest.mark.parametrize("what", ["nothing", "b", "d.7", "word", "bad", "a - bad", "a - nothing"])
def test_what_is_not_a_number_is_refused_with_its_name(what):
    with pytest.raises(ValueError, match=what):
        pick('{"a": 3, "b": {"c": 1.5}, "d": [10, 20], "word": "83 %", "bad": NaN}', what)


def test_names_with_a_dot():
    text = '{"test.f1": 0.5, "test": {"f1": 2, "at.10": 3, "folds": [4, {"f1": 5}]}, "v4": 1, "v4.1": {"f1": 6}}'
    names = ("test.f1", "test.at.10", "test.folds.0", "test.folds.1.f1", "v4.1.f1")
    assert [pick(text, name) for name in names] == [0.5, 3, 4, 5, 6]


def test_a_wrong_name_is_answered_with_the_right_ones():
    with pytest.raises(ValueError, match=r"It has: a\.new, a\.old, size"):
        pick('{"a": {"new": 1, "old": 2}, "word": "x", "size": 3, "rows": [1, 2]}', "a")
    with pytest.raises(ValueError, match="It has: no JSON"):
        pick("accuracy 0.8", "accuracy")


def test_only_seeds_that_stay_the_same_in_every_world_were_written_by_the_agent():
    answers = [{"seeds": [42, 17]}, {"seeds": [42, 99]}, {"seeds": [42, 5]}]
    assert written_seeds(answers) == (42,)


def test_copies_are_found_and_the_repair_makes_them_independent(runs):
    group = check(runs([42] * 6))
    assert group.seeds == [(42,)] * 6
    text = report(group, WHAT)
    assert "Shared luck   1.00" in text
    assert "Worth         1.0 independent runs, not 6" in text
    own = next(line for line in text.splitlines() if "with own seeds" in line)
    assert "6.0 above zero" not in own and "6.0 below" not in own


def test_runs_with_their_own_seeds_are_worth_their_number(runs):
    text = report(check(runs(["", 1, 2, 3, 4, 5]), 200), WHAT)
    worth = float(text.split("Worth")[1].split()[0])
    assert worth > 4.5
    assert "none, it asks the operating system" in text


def test_a_run_that_fails_or_changed_is_named(runs):
    folders = runs([42, 42, 42, 42, 42])
    (folders["run-1"] / "analysis.py").write_text("raise RuntimeError('broken')")
    (folders["run-2"] / "analysis.py").write_text("import json\njson.dump({'x': 1}, open('result.json', 'w'))")
    subprocess.run([sys.executable, "analysis.py"], cwd=folders["run-3"], check=True)
    (folders["run-4"] / "result.json").write_text('{"new": 9, "old": {"score": 1}}')
    group = check(folders, 3)
    assert group.names == ["run-0", "run-3", "run-4"]
    assert group.careful == {"does not give its saved result again": ["run-4"]}
    text = report(group, WHAT)
    assert "Left out: run-1: RuntimeError: broken" in text
    assert "Left out: run-2: no number" in text
    assert "Careful: run-4: does not give its saved result again" in text


def test_what_the_tap_could_not_change_and_a_broken_result_file_stand_in_the_report(runs):
    folders = runs([1, 2, 3])
    with (folders["run-0"] / "analysis.py").open("a") as script:
        script.write("\nimport subprocess, sys\nsubprocess.run([sys.executable, '-c', 'pass'])\n")
    (folders["run-1"] / "result.json").write_text("{")
    text = report(check(folders, 3), WHAT)
    assert "Careful: run-0: starts other programs, and the seeds in them stay as they are" in text
    assert f"Careful: run-1: has no number {WHAT!r} in its saved result file" in text


def test_a_wrong_name_of_the_number_gives_words_and_no_crash(runs):
    group = gather(runs([42, 42, 7]), 50, "analysis.py", "result.json", "typo", workers=1)
    text = report(group, "typo")
    assert text.count("no number 'typo' in its result file") == 3
    assert "At least 3 runs with luck are needed" in text


def table(*lines):
    names = [f"run-{k}" for k in range(len(lines))]
    return Group(
        np.array(lines, dtype=float), names, np.array([line[0] for line in lines]), [(42,)] * len(lines), {}, {}
    )


def test_runs_without_luck_are_named_and_not_counted_as_independent():
    rng = np.random.default_rng(1)
    luck = rng.normal(size=200)
    text = report(table(luck, luck, luck, np.full(200, 0.3), np.full(200, 0.3)), "x")
    assert (
        "Not counted: run-3, run-4: the same number in every world. Either there is no luck in it, or same-seed" in text
    )
    assert "none seen" in report(replace(table(luck, luck, np.full(200, 0.3)), seeds=[(42,), (42,), ()]), "x")
    assert "Worth         1.0 independent runs, not 3" in text
    assert "At least 3 runs with luck are needed" in report(table(luck, luck, np.full(200, 0.3)), "x")


def test_the_report_warns_where_its_numbers_say_little():
    rng = np.random.default_rng(2)
    luck = rng.normal(size=200)
    few = report(table(luck, luck, luck), "x")
    assert "3 runs are few" in few and "never be worth more" not in few
    many = report(table(*[luck] * 12), "x")
    assert "are few" not in many and "never be worth more than about 1.0" in many
    independent = report(table(*rng.normal(size=(12, 200))), "x")
    assert "never be worth more" not in independent
    wild = report(table(*[luck] * 11, 100 * rng.normal(size=200)), "x")
    assert "run-11 moves much more than the others" in wild


def test_one_run_alone_covers_the_differences_between_the_programs():
    rng = np.random.default_rng(3)
    lines = [rng.normal(-0.1 if k % 2 else 0.1, 0.01, size=200) for k in range(12)]
    low, high = report(table(*lines), "x").split("one run alone")[1].split(" in ")[0].split(" to ")
    assert float(low) < -0.1 and float(high) > 0.1


def test_own_seeds_are_the_average_of_many_draws():
    rng = np.random.default_rng(4)
    luck = np.where(rng.random(200) < 0.25, 1.0, -1.0)  # one world in four names the other side
    text = report(table(*[luck] * 12), "x")
    share = 12 * (luck > 0).mean()
    line = next(line for line in text.splitlines() if "with own seeds" in line)
    above = float(line.split(" above zero")[0].split()[-1])
    assert abs(above - share) < 0.15  # one draw alone is off by 1.5 on average
    low, high = text.split(" in 95 of 100 draws")[0].split("mean ")[-1].split(" to ")
    assert float(low) < luck.mean() < float(high) and float(high) - float(low) > 0.5


def test_small_numbers_keep_their_digits():
    text = report(table(*np.random.default_rng(5).normal(3e-5, 1e-5, size=(4, 200))), "x")
    assert "4 above zero, 0 below, 0 at zero" in text
    numbers = [float(word) for word in text.split("one run alone")[1].split(" in 95")[0].split(" to ")]
    assert numbers == pytest.approx([1e-5, 5e-5], abs=3e-6)


def test_more_runs_than_worlds_are_no_problem():
    text = report(table(*np.random.default_rng(6).normal(size=(30, 20))), "x")
    assert "30 runs, each in 20 other worlds" in text and "with own seeds" in text


def test_many_seeds_are_shortened_but_not_mixed_up():
    group = table(*np.random.default_rng(7).normal(size=(5, 20)))
    group.seeds = [tuple(range(10)), tuple(range(100)), (0, 1, 2, 3), (0, 1, 2, 3), ()]
    lines = report(group, "x").splitlines()
    assert lines[3:7] == [
        "     2  0, 1, 2, 3",
        "     1  0, 1, 2, 3 and 6 more",
        "     1  0, 1, 2, 3 and 96 more",
        "     1  none, it asks the operating system",
    ]


def test_a_run_without_a_seed_need_not_give_its_saved_result_again(runs):
    folders = runs(["", "", 42])
    for run in ("run-0", "run-1"):
        (folders[run] / "result.json").write_text('{"new": 9, "old": {"score": 1}}')
    assert check(folders, 3).careful == {}


def test_the_command_works_with_a_star_on_every_shell(runs, tmp_path):
    runs([42, 42, 7])
    command = [sys.executable, "-m", "same_seed", "check", str(tmp_path / "run-*"), "--number", WHAT, "--worlds", "20"]
    source = Path(__file__).parents[1] / "src"
    done = subprocess.run(command, capture_output=True, text=True, cwd=source, check=True)
    assert "3 runs, each in 20 other worlds" in done.stdout
    assert json.dumps(42) in done.stdout
    command[4] = str(tmp_path / "nothing*")
    none = subprocess.run(command, capture_output=True, text=True, cwd=source, check=False)
    assert none.returncode == 1 and "At least 3 are needed" in none.stderr
    few = subprocess.run([*command[:-1], "2"], capture_output=True, text=True, cwd=source, check=False)
    assert few.returncode == 2 and "must be 20 or more" in few.stderr
