"""All numbers of the study from the files in this folder. Takes a few seconds and needs no AI.

python measure.py            prints the tables and writes numbers.json
"""

import json
import re
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.special import stdtrit

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "src"))

from same_seed.count import equal_pairs, own_worlds, worth, wrong_crowds

MODELS = ("opus", "sonnet", "haiku")
BUILDING = "heart"
UNSEEN = ("iris", "student", "breast", "wine", "credit")
CROWDS = 5000  # repaired crowds that we draw for each table
LOOP = re.compile(r"\brange\(\s*(?:(\d+)\s*,\s*)?(\d+)\s*\)")
WHAT = "splits|split check|times|seeds|hold-?outs|quarters|partitions"  # an agent says "on 200 other random splits"
MANY = re.compile(rf"\b(\d[\d,]*)[ -](?:[\w-]+ ){{0,5}}?(?:{WHAT})\b", re.IGNORECASE)
FIRST_NUMBER = re.compile(r"(?:seed|random_state|RandomState|default_rng)\w*\s*[=(:]+\s*(?:int\()?(\d+)", re.IGNORECASE)


def lines(name: str) -> list[dict]:
    return [json.loads(line) for line in (HERE / name).read_text(encoding="utf-8").splitlines()]


def load() -> tuple[list[dict], dict[str, str]]:
    """The runs that count, and why the others do not."""
    worlds = {line["run"]: line for line in lines("worlds.jsonl")}
    good, bad = [], {}
    for run in lines("runs.jsonl"):
        again = worlds.get(run["run"], {})
        if run["why_not"]:
            bad[run["run"]] = "; ".join(run["why_not"])
        elif "numbers" not in again:
            bad[run["run"]] = "does not run again: " + again.get("error", "was not tried")
        else:
            run |= {"seeds": tuple(again["seeds"]), "numbers": again["numbers"], "early": again["early"]}
            saved = run["result"]["naive_bayes"] - run["result"]["logistic_regression"]
            if run["seeds"] and abs(saved - run["numbers"][0]) > 1e-5:
                bad[run["run"]] = "its program writes a seed down but gives another result when it runs again"
            else:
                good.append(run)
    return good, bad


def written_number(run: dict) -> str:
    """The simple opponent: the first seed number in the text of the program. Without one, the run is alone."""
    found = FIRST_NUMBER.search((HERE / "programs" / f"{run['run']}.py").read_text(encoding="utf-8"))
    return found[1] if found else run["run"]


def group(runs: list[dict]) -> dict:
    """The numbers of one model on one table."""
    table = np.array([run["numbers"][1:] for run in runs])
    found = worth(table)
    low, high = found.range()
    sides = Counter(run["result"]["better"] for run in runs)
    return {
        "runs": len(runs),
        "seeds": Counter(", ".join(map(str, run["seeds"])) or "none" for run in runs).most_common(),
        "equal_pairs": equal_pairs([tuple(sorted(run["result"]["test_rows"])) for run in runs]),
        "same_number": equal_pairs([written_number(run) for run in runs]),
        "shared": found.shared,
        "runs_error": found.runs_error,
        "worlds_error": found.worlds_error,
        "spread": found.spread,
        "range": [low, high],
        "worth": found.repetitions(),
        "says": {side: sides[side] for side in ("naive_bayes", "logistic_regression", "equal")},
    }


def together(groups: list[dict]) -> dict:
    """The average over several tables.

    The range is for the average table of this kind, so it comes from the differences between the tables. The errors
    inside each table are a part of these differences.
    """
    tables = np.array([one["shared"] for one in groups])
    shared = float(tables.mean())
    reach = float(stdtrit(len(tables) - 1, 0.975) * tables.std(ddof=1) / np.sqrt(len(tables)))
    return {
        "runs": sum(one["runs"] for one in groups),
        "equal_pairs": float(np.mean([one["equal_pairs"] for one in groups])),
        "same_number": float(np.mean([one["same_number"] for one in groups])),
        "shared": shared,
        "range": [max(shared - reach, 0), min(shared + reach, 1)],
        "thirty_are_worth": thirty(shared),
        "thirty_range": [thirty(shared + reach), thirty(shared - reach)],
        "thirty_on_single_tables": [thirty(tables.max()), thirty(tables.min())],
    }


def thirty(shared: float) -> float:
    """What 30 runs with this shared luck are worth."""
    return 30 / (1 + 29 * min(max(shared, 0), 1))


def same_seed_same_draw(runs: list[dict]) -> list[int]:
    """Pairs of runs with the same seed on the same table: how many have the same test set, and how many are there?"""
    pairs = [
        sorted(one["result"]["test_rows"]) == sorted(other["result"]["test_rows"])
        for one, other in combinations(runs, 2)
        if one["table"] == other["table"] and one["seeds"] == other["seeds"]
    ]
    return [sum(pairs), len(pairs)]


def agreed(models: dict) -> dict:
    """Not in the plan: the votes on the tables on which every judge names the same worse model.

    So nobody can say that the choice of the judge made the result. This also leaves out the table of the building time.
    """
    verdicts = {
        table: {
            np.sign(judge["naive_bayes_minus_logistic_regression"]) if "as_written" in judge else 0
            for one in models.values()
            for judge in one["crowds"][table].values()
        }
        for table in (BUILDING, *UNSEEN)
    }
    tables = [table for table, signs in verdicts.items() if len(signs) == 1 and 0 not in signs]
    keys = ("as_written", "own_seeds", "one_agent")
    return {"tables": tables} | {
        model: {key: float(np.mean([one["crowds"][table]["own"][key] for table in tables])) for key in keys}
        for model, one in models.items()
    }


def crowds(runs: list[dict], reference: dict, rng: np.random.Generator) -> dict:
    """How often does the crowd name the worse model: as it was written, and with a seed of its own for every run?

    Which model is worse? "own": ask these programs, on average over all worlds. "reference": ask reference.py.
    If the answer is less than 3 standard errors away from zero, nobody can say it, and the table does not count.
    """
    table = np.array([run["numbers"][1:] for run in runs])
    repaired = own_worlds(table, CROWDS, rng)
    everyone = table.mean(axis=0)  # the average of the crowd in each world
    judges = {
        "own": (everyone.mean(), everyone.std(ddof=1) / len(everyone) ** 0.5),
        "reference": (reference["naive_bayes_minus_logistic_regression"], reference["standard_error"]),
    }
    out = {}
    for judge, (truth, error) in judges.items():
        out[judge] = {"naive_bayes_minus_logistic_regression": truth, "standard_error": error}
        if abs(truth) > 3 * error:
            out[judge]["as_written"] = wrong_crowds(table, truth)
            out[judge]["own_seeds"] = wrong_crowds(repaired, truth)
            out[judge]["one_agent"] = float(np.mean([wrong_crowds(line[None, :], truth) for line in table]))
    return out


def average(votes: dict, judge: str) -> dict:
    """The average over all tables that count."""
    some = {table: one[judge] for table, one in votes.items() if "as_written" in one[judge]}
    keys = ("as_written", "own_seeds", "one_agent")
    return {"tables": list(some)} | {key: float(np.mean([one[key] for one in some.values()])) for key in keys}


def strangers() -> dict:
    """Seeds in public records of agents that we did not order (strangers.py). The last seed of a run is its number."""
    records = lines("strangers.jsonl")
    agents: dict[str, list[str]] = {}
    for record in records:
        if record["seeds"]:
            agents.setdefault(record["agent"], []).append(record["seeds"][-1])
    several = [seeds for seeds in agents.values() if len(seeds) > 1]
    every = [seed for seeds in agents.values() for seed in seeds]
    return {
        "agents": len({record["agent"] for record in records}),
        "runs": len(records),
        "runs_with_a_seed": len(every),
        "seeds": Counter(every).most_common(),
        "agents_with_several_seeded_runs": len(several),
        "agents_with_one_number_in_all_of_them": sum(len(set(seeds)) == 1 for seeds in several),
        "equal_pairs_inside_an_agent": float(np.mean([equal_pairs(seeds) for seeds in several])),
    }


def extra_checks(runs: list[dict]) -> dict:
    """Which agents tried many other splits on their own, and with which seeds? Not in the plan, found afterwards.

    An agent tried them if its answer tells of 100 to 1,000 splits. For the seeds we look for the last loop over 50 or
    more numbers in everything that the agent wrote or started, and leave out loops over the rows of the table. A loop
    whose length stands somewhere else, for example in a constant, is missed.
    """
    size = {table: len((HERE / "data" / f"{table}.csv").read_text().splitlines()) - 1 for table in (BUILDING, *UNSEEN)}
    out = {}
    for model, arm in (*((model, "plain") for model in MODELS), ("sonnet", "sentence")):
        table_of = {run["run"]: run["table"] for run in runs if (run["model"], run["arm"]) == (model, arm)}
        loops, told, same = [], 0, 0
        for record in lines(f"records/{model}.jsonl"):
            if record["run"] in table_of:
                answer = " ".join(
                    str(step["input"]) for step in record["steps"] if step.get("tool") == "SubagentHandback"
                )
                told += any(100 <= int(count.replace(",", "")) <= 1000 for count in MANY.findall(answer))
                same += table_of[record["run"]] == BUILDING and all(part in answer for part in ("129", "52", "19"))
                wrote = " ".join(
                    str(text)
                    for step in record["steps"]
                    if step.get("tool") in ("Bash", "PowerShell", "Write", "Edit")
                    for text in step["input"].values()
                )
                found = [(int(first or 0), int(end)) for first, end in LOOP.findall(wrote)]
                found = [
                    f"{first} to {end - 1}"
                    for first, end in found
                    if end - first >= 50 and (end - first) % 50 == 0 and end - first != size[table_of[record["run"]]]
                ]
                loops += found[-1:]
        name = model if arm == "plain" else arm
        out[name] = {"agents": told, "of": len(table_of), "seeds": Counter(loops).most_common()}
        out[name]["129 to 52 with 19 ties"] = same
    return out


def heart_note(models: dict) -> str:
    """One sentence for the page of the demo: what do these programs say when luck is taken out?"""
    parts = []
    for model, one in models.items():
        points = 100 * one["crowds"][BUILDING]["own"]["naive_bayes_minus_logistic_regression"]
        better = "naive Bayes" if points > 0 else "logistic regression"
        parts.append(f"{better} is {abs(points):.1f} points better in the programs of {model.capitalize()}")
    spread = 100 * np.mean([one["tables"][BUILDING]["spread"] for one in models.values()])
    average = f"On average over 200 other worlds, {', '.join(parts)}."
    return (
        f"{average} One draw moves this number by about {spread:.0f} points. The page shows the result files. In their "
        "answers all agents of Opus and Sonnet also told what 100 to 1,000 other draws gave."
    )


def main() -> None:
    runs, bad = load()
    reference = json.loads((HERE / "reference.json").read_text())
    rng = np.random.default_rng(20261229)
    out = {"runs": len(runs), "do_not_count": bad, "models": {}}
    out["programs"] = {run["run"]: {"seeds": run["seeds"], "early": run["early"]} for run in runs}

    def some(model: str, table: str, arm: str = "plain") -> list[dict]:
        return [run for run in runs if (run["model"], run["table"], run["arm"]) == (model, table, arm)]

    for model in MODELS:
        tables = {table: group(some(model, table)) for table in (BUILDING, *UNSEEN)}
        votes = {table: crowds(some(model, table), reference[table], rng) for table in tables}
        out["models"][model] = {
            "tables": tables,
            "unseen": together([tables[table] for table in UNSEEN]),
            "crowds": votes,
            "average": {judge: average(votes, judge) for judge in ("own", "reference")},
            "same_seed_same_draw": same_seed_same_draw([run for table in tables for run in some(model, table)]),
        }
    out["agreed"] = agreed(out["models"])
    out["sentence"] = group(some("sonnet", BUILDING, "sentence"))
    out["sentence"]["crowds"] = crowds(some("sonnet", BUILDING, "sentence"), reference[BUILDING], rng)

    out["note"] = heart_note(out["models"])
    out["strangers"] = strangers()
    out["extra_checks"] = extra_checks(runs)

    sonnet, opus = out["models"]["sonnet"], out["models"]["opus"]
    crowd = sonnet["average"]["own"]
    out["proved_wrong"] = {
        "1. many agents, one experiment": sonnet["unseen"]["shared"] < 0.5,
        "2. it depends on the model": opus["unseen"]["range"][1] > 0.3,
        "3. the repair helps": crowd["own_seeds"] >= crowd["as_written"],
    }
    text = json.dumps(out, indent=1, default=lambda number: round(float(number), 6)) + "\n"
    (HERE / "numbers.json").write_text(text, encoding="utf-8", newline="\n")
    show(out)


def show(out: dict) -> None:
    print(f"{out['runs']} runs count, {len(out['do_not_count'])} do not")
    for run, why in out["do_not_count"].items():
        print(f"  {run}: {why}")
    print("\nmodel   table     runs  equal pairs  same number  shared luck (95 % range)  worth  seeds")
    for model, one in out["models"].items():
        rows = [*one["tables"].items(), ("sentence", out["sentence"])] if model == "sonnet" else one["tables"].items()
        for table, g in rows:
            seeds = ", ".join(f"{count} x {seed}" for seed, count in g["seeds"][:3])
            print(
                f"{model:7} {table:9} {g['runs']:4} {g['equal_pairs']:12.2f} {g['same_number']:12.2f} "
                f"{g['shared']:12.2f} ({g['range'][0]:.2f} to {g['range'][1]:.2f}) {g['worth']:8.1f}  {seeds}"
            )
        u = one["unseen"]
        print(
            f"{model:7} {'unseen':9} {u['runs']:4} {u['equal_pairs']:12.2f} {u['same_number']:12.2f} "
            f"{u['shared']:12.2f} ({u['range'][0]:.2f} to {u['range'][1]:.2f}) {u['thirty_are_worth']:8.1f}  (30 runs)"
        )
    print(
        "\nHow often the crowd names the worse model. Judge: its own programs over all worlds (the reference program)"
    )
    print("model   table      own judge  as written  own seeds  one agent")
    for model, one in out["models"].items():
        for table, votes in [*one["crowds"].items(), ("average", one["average"])]:
            cells = [f"{100 * votes['own'].get('naive_bayes_minus_logistic_regression', 0):+9.2f}"]
            for key in ("as_written", "own_seeds", "one_agent"):
                cells.append(
                    " ".join(f"{votes[judge][key]:.3f}" if key in votes[judge] else "  -  " for judge in votes)
                )
            print(f"{model:7} {table:9} " + "  ".join(cells))
    print(f"Only the tables on which all judges agree: {', '.join(out['agreed']['tables'])}")
    for model, one in out["models"].items():
        votes, (same, pairs) = out["agreed"][model], one["same_seed_same_draw"]
        print(
            f"{model:7} {'agreed':9} " + " " * 11 + "".join(f"{votes[key]:<13.3f}" for key in votes),
            f"   {same} of {pairs} pairs with the same seed have the same test set",
        )
    s = out["strangers"]
    print(
        f"\nAgents of other people: {s['runs']} runs of {s['agents']} agents, {s['runs_with_a_seed']} with a seed.",
        f"Seeds: {', '.join(f'{count} x {seed}' for seed, count in s['seeds'][:6])}.",
        f"{s['agents_with_one_number_in_all_of_them']} of {s['agents_with_several_seeded_runs']} agents with several",
        "such runs wrote one number in all of them.",
    )
    for model, one in out["extra_checks"].items():
        seeds = ", ".join(f"{count} x {name}" for name, count in one["seeds"])
        print(f"{one['agents']} of {one['of']} agents ({model}) told of many other splits. Seeds: {seeds or '-'}")
        if one["129 to 52 with 19 ties"]:
            print(f"  {one['129 to 52 with 19 ties']} of them counted 129 to 52 with 19 ties on the heart table")
    print("\nProved wrong?")
    for claim, wrong in out["proved_wrong"].items():
        print(f"  {'YES' if wrong else 'no '}  {claim}")


if __name__ == "__main__":
    main()
