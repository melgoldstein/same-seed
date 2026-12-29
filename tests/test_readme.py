"""Every number of the study in the README must be the number in study/numbers.json or in the records."""

import json
import re

from conftest import ROOT

README = (ROOT / "README.md").read_text(encoding="utf-8")
TEXT = " ".join(README.split())
NUMBERS = json.loads((ROOT / "study" / "numbers.json").read_text(encoding="utf-8"))
NAMES = ("opus", "sonnet", "haiku")
MODELS = [NUMBERS["models"][model] for model in NAMES]


def percent(part: float) -> str:
    return f"{int(100 * part + 0.5)} %"


def row(start: str) -> list[str]:
    """The cells of one line of a table, without bold marks."""
    line = next(line for line in README.splitlines() if line.startswith("| " + start))
    return [cell.strip().replace("**", "") for cell in line.strip("|").split("|")[1:]]


def with_range(one: dict) -> str:
    return f"{one['shared']:.2f} ({one['range'][0]:.2f} to {one['range'][1]:.2f})"


def test_the_first_table():
    def favourites(model):
        seeds = [seed for table in model["tables"].values() for seed in table["seeds"]]
        return f"{sum(count for seed, count in seeds if seed in ('0', '42'))} of {sum(count for _, count in seeds)}"

    assert row("Agents that wrote the seed 42 or 0") == [favourites(model) for model in MODELS] == ["60 of 60"] * 3
    new = [model["unseen"] for model in MODELS]
    assert row("30 agents on one table are worth") == [f"{one['thirty_are_worth']:.1f} runs" for one in new]
    assert row("95 % range") == [f"{low:.1f} to {high:.1f}" for low, high in (one["thirty_range"] for one in new)]
    assert f"as uncertain as the average of {new[0]['thirty_are_worth']:.1f} independent runs" in TEXT


def test_the_shared_luck():
    assert row("Heart table, 30 runs") == [with_range(model["tables"]["heart"]) for model in MODELS]
    assert row("Five new tables, 6 runs") == [with_range(model["unseen"]) for model in MODELS]
    assert row("Heart table and the extra") == ["", with_range(NUMBERS["sentence"]), ""]
    worth = [f"{model['tables']['heart']['worth']:.1f}" for model in MODELS]
    assert f"they are worth {worth[0]}, {worth[1]} and {worth[2]} independent ones" in TEXT
    assert f"There they are worth {worth[0]}, {worth[1]} and {worth[2]} runs" in TEXT
    assert [model["tables"]["heart"]["seeds"] for model in MODELS] == [[["0", 16], ["42", 14]]] * 2 + [[["42", 30]]]
    for model in MODELS[:2]:
        largest = [model["tables"][table]["seeds"][0][1] for table in ("iris", "student", "breast", "wine", "credit")]
        assert sum(count >= 5 for count in largest) == 3  # "on three of the five new tables at least five agents"
    heart, new = (percent(part["equal_pairs"]) for part in (MODELS[2]["tables"]["heart"], MODELS[2]["unseen"]))
    assert f"{heart} of the pairs have the same test set on the heart table, {new} on the new tables" in TEXT
    opus = MODELS[0]["unseen"]["shared"]
    assert f"with s = {opus:.2f} a million runs are worth {1 / opus:.1f}" in TEXT
    told = NUMBERS["sentence"]
    assert f"30 Sonnet agents got it with one of the tables, wrote {len(told['seeds'])} different seeds" in TEXT
    assert "and shared no luck" in TEXT and told["range"][1] < 0.02


def test_the_votes():
    ours = [model["average"]["own"] for model in MODELS]
    assert row("One result file") == [percent(one["one_agent"]) for one in ours]
    assert row("The majority of the files") == [percent(one["as_written"]) for one in ours]
    assert row("The majority, each program") == [percent(one["own_seeds"]) for one in ours]
    for start, votes in (
        ("New judge", ours),
        ("First judge, its", [model["average"]["reference"] for model in MODELS]),
        ("First judge, heart", [model["crowds"]["heart"]["reference"] for model in MODELS]),
        ("Later: only the four", [NUMBERS["agreed"][model] for model in NAMES]),
    ):
        assert row(start) == [f"{percent(one['as_written'])}, {percent(one['own_seeds'])}" for one in votes]
    tables = [set(model["average"]["own"]["tables"]) for model in MODELS]
    every = set(MODELS[0]["tables"])
    assert [every - one for one in tables] == [{"iris"}, {"iris"}, {"heart"}]  # all but iris, all but heart
    assert NUMBERS["agreed"]["tables"] == ["student", "breast", "wine", "credit"]


def test_the_seeds_in_the_text():
    same, shared = ([model["unseen"][key] for model in MODELS] for key in ("same_number", "shared"))
    assert f"{percent(same[0])} and {percent(same[1])} of all pairs" in TEXT
    assert f"shared luck of {shared[0]:.2f} and {shared[1]:.2f}" in TEXT
    assert f"{percent(same[2])} of its pairs" in TEXT and f"they share only {shared[2]:.2f}" in TEXT

    draws = [model["same_seed_same_draw"] for model in MODELS]
    assert "in every pair of Opus or Sonnet and in two of three pairs of Haiku" in TEXT
    assert [same == pairs for same, pairs in draws] == [True, True, False] and 0.64 < draws[2][0] / draws[2][1] < 0.70


def test_the_other_agents():
    found = NUMBERS["strangers"]
    seeds = dict(found["seeds"])
    others = found["runs_with_a_seed"] - seeds["42"] - seeds["0"]
    assert f"{found['runs']} public runs of {found['agents']} entries" in TEXT
    assert f"{found['runs_with_a_seed']} of them show a seed" in TEXT
    assert f"{seeds['42']} times 42, {seeds['0']} times 0, {others} times another number" in TEXT
    assert found["agents_with_several_seeded_runs"] == found["agents"]
    assert f"In {found['agents_with_one_number_in_all_of_them']} of the {found['agents']} entries" in TEXT


def test_the_extra_checks_of_the_agents():
    words = "splits|split check|times|seeds|hold-?outs|quarters|partitions"
    many = re.compile(rf"\b(\d[\d,]*)[ -](?:[\w-]+ ){{0,5}}?(?:{words})\b", re.IGNORECASE)
    told, same, all_with_sentence = dict.fromkeys(NAMES, 0), 0, []
    for model in NAMES:
        for line in (ROOT / "study" / "records" / f"{model}.jsonl").read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            answer = " ".join(str(step["input"]) for step in record["steps"] if step.get("tool") == "SubagentHandback")
            tried = any(100 <= int(count.replace(",", "")) <= 1000 for count in many.findall(answer))
            if "sentence" in record["run"]:
                all_with_sentence.append(tried)
            if record["run"] in NUMBERS["do_not_count"] or "sentence" in record["run"]:
                continue
            told[model] += tried
            same += record["run"].startswith("sonnet-heart") and all(part in answer for part in ("129", "52", "19"))
    assert told == {"opus": 60, "sonnet": 60, "haiku": 0}
    assert "All 120 Opus and Sonnet agents also tried 100 to 1,000 other splits" in TEXT
    assert "None of the 60 Haiku agents did" in TEXT
    assert f"{same} of 30 Sonnet agents reported the very same count" in TEXT

    found = NUMBERS["extra_checks"]
    seeds = [name for model in ("opus", "sonnet") for name, count in found[model]["seeds"] for _ in range(count)]
    assert "nearly all used the seeds 0, 1, 2 and so on" in TEXT
    assert len(seeds) == 118 and sum(name.startswith(("0 to", "1 to")) for name in seeds) == 109
    assert [found[model]["agents"] for model in NAMES] == [60, 60, 0]
    assert f"only {found['sentence']['agents']} of its 30 agents still tried many other splits" in TEXT
    assert f"({sum(all_with_sentence)} of {len(all_with_sentence)} with the runs that do not count)" in TEXT


def test_the_runs_that_count():
    bad = NUMBERS["do_not_count"]
    away = sum(why.startswith("away") for why in bad.values())
    assert f"{NUMBERS['runs']} runs that count" in TEXT
    assert f"Of {NUMBERS['runs'] + len(bad)} finished runs {len(bad)} do not count: {away} agents" in TEXT
    plain = [run for run in bad if "sentence" not in run]
    assert f"All {len(bad)} are Sonnet runs, and {len(plain)} of them had the plain task" in TEXT
    assert all(run.startswith("sonnet") for run in bad)
    for run in plain:
        program = (ROOT / "study" / "programs" / f"{run}.py").read_text(encoding="utf-8")
        assert re.search(r"(seed|random_state|default_rng)\W+(42|0)\b", program, re.IGNORECASE)
    assert NUMBERS["proved_wrong"] == {
        "1. many agents, one experiment": False,
        "2. it depends on the model": True,
        "3. the repair helps": False,
    }


def test_the_example_in_the_readme_belongs_to_the_folders():
    folders = sorted((ROOT / "examples" / "heart").iterdir())
    assert f"{len(folders)} runs, each in 200 other worlds" in README
    names = [json.loads((folder / "result.json").read_text(encoding="utf-8"))["better"] for folder in folders]
    assert (names.count("naive_bayes"), names.count("logistic_regression"), names.count("equal")) == (10, 1, 1)
    assert "10 above zero, 1 below, 1 at zero" in README and "Ten of the twelve result files name naive Bayes" in TEXT
    programs = [(folder / "analysis.py").read_text(encoding="utf-8") for folder in folders]
    for seed in ("42", "0"):
        count = sum(bool(re.search(rf"(seed|random_state|default_rng)\W+{seed}\b", one, re.I)) for one in programs)
        assert re.search(rf"^ +{count}  {seed}$", README, re.MULTILINE)


def test_every_file_that_the_readme_names_is_there():
    for target in re.findall(r"\]\((?!http)([^)#]+)\)", README):
        assert (ROOT / target).exists(), target
