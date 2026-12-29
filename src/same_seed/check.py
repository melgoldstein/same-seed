"""Are my runs repetitions or copies? The report for any group of folders with the same kind of script."""

import contextlib
import json
import math
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .count import never_changes, own_worlds, worth
from .crew import run_all
from .tap import plain


@dataclass
class Group:
    table: np.ndarray  # one line per run, one column per world; world 0 is not in it
    names: list[str]
    written: np.ndarray  # the number of each run in world 0
    seeds: list[tuple]  # the seeds that stand in the script of each run
    failed: dict[str, str]  # runs that gave no number, and why
    careful: dict[str, list[str]]  # what the reader must know, and about which runs


def pick(result: str, what: str) -> float:
    """what is one field of the result file ("accuracy", "test.f1") or a difference ("new.f1 - old.f1")."""
    total = 0.0
    try:
        for k, path in enumerate(what.split(" - ")):
            value = float(look_up(json.loads(result), path.strip()))
            total += -value if k else value
    except (LookupError, TypeError, ValueError) as problem:
        raise ValueError(f"no number {what!r} in its result file. It has: {some_of(numbers_in(result))}") from problem
    if not math.isfinite(total):
        raise ValueError(f"{what!r} is {total} in one of the worlds")
    return total


def look_up(value: object, name: str) -> object:
    """ "test.f1" is the field with this whole name, or f1 inside of test. In a list the names are 0, 1, 2 and so on."""
    fields = {str(k): entry for k, entry in enumerate(value)} if isinstance(value, list) else value
    if name in fields:
        return fields[name]
    for first in fields:
        if name.startswith(f"{first}."):
            with contextlib.suppress(LookupError, TypeError):
                return look_up(fields[first], name[len(first) + 1 :])
    raise LookupError(name)


def numbers_in(result: str) -> list[str]:
    """The names of the numbers in a result file, as --number wants them, for somebody who asked for a wrong one."""

    def walk(value: object, name: str) -> list[str]:
        if isinstance(value, dict):
            return [found for key, part in value.items() for found in walk(part, f"{name}.{key}" if name else key)]
        return [name] if isinstance(value, int | float) else []

    try:
        return walk(json.loads(result), "") or ["no number with a name"]
    except ValueError:
        return ["no JSON"]


def written_seeds(answers: list[dict]) -> tuple:
    """The seeds that stand in the script itself.

    Some libraries draw new seeds from the first one, for example one for every tree of a forest. Those change from
    world to world. What the script wrote down is the same in all of them.
    """
    first, *others = [[plain(seed) for seed in answer["seeds"]] for answer in answers[:3]]
    return tuple(dict.fromkeys(seed for seed in first if all(seed in other for other in others)))


def saved_number(path: Path, what: str) -> float | None:
    """The number that the run gave when it really happened. None if there is no such file."""
    if not path.exists():
        return None
    try:
        return pick(path.read_text(encoding="utf-8"), what)
    except (OSError, ValueError):
        return math.nan


def gather(folders: dict[str, Path], worlds: int, script: str, result: str, what: str, **more) -> Group:
    """Run every script in world 0 and in the given number of other worlds."""
    before = {run: saved_number(folder / result, what) for run, folder in folders.items()}
    lines, names, written, seeds, failed, careful = [], [], [], [], {}, {}
    more["read"] = lambda text: pick(text, what)
    for run, answers in run_all(folders, range(worlds + 1), script, result, **more).items():
        if "error" in answers[-1]:
            failed[run] = answers[-1]["error"]
            continue
        numbers = [answer["number"] for answer in answers]
        names.append(run)
        lines.append(numbers[1:])
        written.append(numbers[0])
        seeds.append(written_seeds(answers))
        notes = {note for answer in answers for note in answer["careful"]}
        if before[run] is not None and math.isnan(before[run]):
            notes.add(f"has no number {what!r} in its saved result file")
        elif before[run] is not None and seeds[-1] and not math.isclose(before[run], numbers[0], abs_tol=1e-9):
            notes.add("does not give its saved result again")
        for note in notes:
            careful.setdefault(note, []).append(run)
    return Group(np.array(lines).reshape(len(lines), worlds), names, np.array(written), seeds, failed, careful)


def votes(numbers: np.ndarray, size: float, form: str) -> str:
    """How many runs are above and below zero? With several columns: on average over the columns."""
    signs = np.sign(np.round(numbers / size, 9)).reshape(len(numbers), -1)
    above, below, zero = (format((signs == side).sum(axis=0).mean(), form) for side in (1, -1, 0))
    return f"{above} above zero, {below} below, {zero} at zero"


def some_of(names: list[str]) -> str:
    return ", ".join(names[:5]) + (f" and {len(names) - 5} more" if len(names) > 5 else "")


def in_words(seeds: tuple, fixed: bool) -> str:
    if not seeds:
        return "none seen" if fixed else "none, it asks the operating system"
    return ", ".join(map(str, seeds[:4])) + (f" and {len(seeds) - 4} more" if len(seeds) > 4 else "")


def report(group: Group, what: str) -> str:
    n, worlds = group.table.shape
    still = never_changes(group.table) if n else np.zeros(0, bool)
    lines = [f"{n} runs, each in {worlds} other worlds", ""]
    if n:
        kinds = Counter((seeds, bool(fixed and not seeds)) for seeds, fixed in zip(group.seeds, still, strict=True))
        lines.append("Seed in the script")
        lines += [f"  {count:4}  {in_words(*kind)}" for kind, count in kinds.most_common(5)]
        lines += [f"        and {len(kinds) - 5} more kinds of runs"] * (len(kinds) > 5) + [""]
    lines += [f"Left out: {run}: {why}" for run, why in group.failed.items()]
    if group.failed:
        lines.append(
            "A script runs in a copy of its folder, without arguments, and there is nothing to read from input()."
        )
    lines += [f"Careful: {some_of(runs)}: {note}" for note, runs in sorted(group.careful.items())]
    if still.any():
        same = some_of([name for name, fixed in zip(group.names, still, strict=True) if fixed])
        lines += [
            f"Not counted: {same}: the same number in every world. Either there is no luck in it, or same-seed cannot",
            "reach the luck: a draw that was saved in a file, a random generator of its own, or another library.",
        ]

    moving = group.table[~still]
    if len(moving) < 3:
        return "\n".join([*lines, "At least 3 runs with luck are needed to say how much of it they share."])
    found = worth(moving)
    low, high = found.range()
    lines += [""] * (lines[-1] != "") + [
        f"Shared luck   {max(found.shared, 0):.2f}   (95 % range {low:.2f} to {high:.2f})",
        f"Worth         {found.repetitions():.1f} independent runs, not {len(moving)} (for their average)",
    ]
    if len(moving) < 10:
        lines.append(
            f"Rough         {len(moving)} runs are few. More runs of the same kind may share more luck or less"
        )
    elif low > 0:
        lines.append(f"More runs     of the same kind would never be worth more than about {found.ceiling():.1f}")
    size = moving.var(axis=1)
    if size.max() > 10 * np.median(size):
        wild = [name for name, fixed in zip(group.names, still, strict=True) if not fixed][int(size.argmax())]
        lines.append(f"Careful       {wild} moves much more than the others. The lines above are mostly about it")

    low, high = np.percentile(group.table, [2.5, 97.5])
    biggest = max(float(np.abs(group.table).max()), 1e-300)
    digits = f"+.{min(max(3 - math.floor(math.log10(high - low or biggest)), 0), 15)}f"  # as many as the luck needs
    own = own_worlds(group.table, 1000, np.random.default_rng(0))
    ends = " to ".join(format(end, digits) for end in np.percentile(own.mean(axis=0), [2.5, 97.5]))
    lines += [
        "",
        what,
        f"  as written       mean {group.written.mean():{digits}}   {votes(group.written, biggest, '.0f')}",
        f"  with own seeds   mean {own.mean():{digits}}   {votes(own, biggest, '.1f')}, the average of 1,000 draws",
        f"                   mean {ends} in 95 of 100 draws",
        f"  one run alone    {low:{digits}} to {high:{digits}} in 95 of 100 cases",
    ]
    return "\n".join(lines)


def show_progress(total: int):
    done = []

    def tell(run: str, answers: list[dict]) -> None:
        done.append(run)
        end = "\n" if len(done) == total else ""
        print(f"\r{len(done)} of {total} runs done ", end=end, file=sys.stderr, flush=True)

    return tell
