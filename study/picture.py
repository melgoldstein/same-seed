"""Draws docs/crowd.svg, the moving picture of the README, from real runs of the programs. About one minute, no AI.

Left, all programs that share a number get another one together: 42 becomes 7 for everybody. Right, every program gets a
number of its own. One line is one agent, one mark is one patient in its test set, the colour is its answer.
"""

import sys
from itertools import groupby
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "src"))

from same_seed.demo import Stage

SWAPS = ({"42": 42, "0": 0}, {"42": 7, "0": 1}, {"42": 2026, "0": 5}, {"42": 11, "0": 99})
MODELS = {"opus": "Opus 5.6", "sonnet": "Sonnet 5.6", "haiku": "Haiku 5.5"}
COLOURS = {1: "#c8501e", -1: "#1d6a96", 0: "#a39a8c"}
PATIENTS, ACROSS, LINE, GAP, SECONDS = 303, 1.5, 3.6, 9, 2.8  # pixels for a patient, an agent, between two models
WIDTH, LEFT, RIGHT, TOP = PATIENTS * ACROSS, 96, 604, 156


def stripes(crowd: list[dict]) -> str:
    """The lines of one model. Neighbours with the same test set and the same answer become one thick line."""
    out, y = [], 0
    for (side, rows), block in groupby((run["side"], tuple(run["rows"])) for run in crowd):
        thick = len(list(block))
        d, pen = f"M0 {y + thick / 2:g}", 0
        for _, group in groupby(enumerate(rows), lambda pair: pair[1] - pair[0]):  # patients next to each other
            some = [row for _, row in group]
            d += f"m{some[0] - pen} 0h{len(some)}"
            pen = some[-1] + 1
        out.append(f'<path stroke="{COLOURS[side]}" stroke-width="{thick}" d="{d}"/>')
        y += thick
    return "".join(out)


def votes(crowds: list[list[dict]]) -> str:
    """The answers of all agents as one bar."""
    runs, x, out = [run for crowd in crowds for run in crowd], 0.0, []
    for side in (1, 0, -1):
        count = sum(run["side"] == side for run in runs)
        wide = WIDTH * count / len(runs)
        out.append(f'<rect x="{x:.1f}" width="{wide:.1f}" height="24" fill="{COLOURS[side]}"/>')
        if count >= 5:
            out.append(f'<text x="{x + wide / 2:.1f}" y="17" class="n">{count}</text>')
        x += wide
    return "".join(out)


def panel(x: float, crowds: list[list[dict]], says: str, bottom: float) -> str:
    sets = len({tuple(run["rows"]) for crowd in crowds for run in crowd})
    marks, y = "", TOP
    for crowd in crowds:
        marks += f'<g transform="translate(0 {y:g}) scale({ACROSS} {LINE})">{stripes(crowd)}</g>'
        y += len(crowd) * LINE + GAP
    return (
        f'<g transform="translate({x} 0)"><text y="{TOP - 14}" class="w">{says}</text>'
        f'<text x="{WIDTH}" y="{TOP - 14}" class="w" text-anchor="end">{sets} different test sets</text>'
        f'{marks}<g transform="translate(0 {bottom})">{votes(crowds)}</g></g>'
    )


def main(stage: Stage, target: Path) -> None:
    names = {model: [name for name, run in stage.runs.items() if run["model"] == model] for model in MODELS}
    written = {name: stage.again(name, 0) for some in names.values() for name in some}
    for some in names.values():  # agents that drew the same test set stand together, and they keep this place
        some.sort(key=lambda name: (written[name]["rows"], written[name]["side"]))
    everybody = [name for some in names.values() for name in some]

    height = sum(len(some) * LINE + GAP for some in names.values()) - GAP
    bottom = TOP + height + 14
    scenes = ""
    for turn, swap in enumerate(SWAPS):
        shared = [[stage.again(name, swap) for name in some] for some in names.values()]
        own = [[stage.again(name, 1 + 1000 * turn + everybody.index(name)) for name in some] for some in names.values()]
        says = ", ".join(f"{old} → {new}" for old, new in swap.items()) if turn else "as the agents wrote it"
        both = panel(LEFT, shared, says, bottom) + panel(RIGHT, own, "a new number each", bottom)
        scenes += f'<g class="s s{turn}">{both}</g>'
        print(f"scene {turn + 1} of {len(SWAPS)}")

    y, labels, lines, grounds = TOP, "", "", ""
    for title, some in zip(MODELS.values(), names.values(), strict=True):
        middle = y + len(some) * LINE / 2
        labels += f'<text x="{LEFT - 10}" y="{middle:.1f}" class="m">{title}</text>'
        labels += f'<text x="{LEFT - 10}" y="{middle + 15:.1f}" class="m q">{len(some)} agents</text>'
        for x in (LEFT, RIGHT):
            grounds += f'<rect x="{x}" y="{y:g}" width="{WIDTH}" height="{len(some) * LINE:g}" fill="#f1ebdf"/>'
            lines += "".join(f"M{x} {y + LINE * k:.5g}h{WIDTH}" for k in range(1, len(some)))
        y += len(some) * LINE + GAP
    late = "".join(f".s{k}{{animation-delay:{k * SECONDS:g}s}}" for k in range(1, len(SWAPS)))
    wide, high = RIGHT + WIDTH + 24, bottom + 62
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {wide:g} {high:g}" role="img" aria-labelledby="t">
<title id="t">Left: agents that wrote the same seed change their answer together. Right: with seeds of their own the
answer hardly moves.</title>
<style>
text{{font:15px system-ui,"Segoe UI",sans-serif;fill:#1c1a17}}
.h{{font:600 25px Georgia,"Times New Roman",serif}} .p{{font:600 18px Georgia,"Times New Roman",serif}}
.w{{font:600 15px ui-monospace,Consolas,monospace}} .n{{fill:#fff;font-weight:600;text-anchor:middle}}
.m{{text-anchor:end;font-size:14px}} .q{{fill:#665f55;font-size:12px}} .g{{fill:#3b362f}}
.s{{visibility:hidden;animation:show {len(SWAPS) * SECONDS:g}s step-end infinite}} .s0{{visibility:visible}} {late}
@keyframes show{{0%{{visibility:visible}}{100 / len(SWAPS):g}%{{visibility:hidden}}}}
@media (prefers-reduced-motion:reduce){{.s{{animation:none}}}}
</style>
<rect width="100%" height="100%" rx="12" fill="#fffdf8"/>
<text x="24" y="42" class="h">{len(everybody)} AI agents ran one experiment. Each worked alone.</text>
<g class="g" transform="translate({RIGHT} 70)">
<text x="{24 - RIGHT}">One line is one agent, its marks are the patients in its random test set. Its answer:</text>
<rect y="-11" width="12" height="12" fill="{COLOURS[1]}"/><text x="18">naive Bayes is better</text>
<rect x="180" y="-11" width="12" height="12" fill="{COLOURS[-1]}"/><text x="198">logistic regression is better</text>
</g>
<text x="{LEFT}" y="116" class="p">They wrote the same random seeds</text>
<text x="{RIGHT}" y="116" class="p">The same programs with seeds of their own</text>
{grounds}{scenes}<path d="{lines}" stroke="#fffdf8"/>{labels}
<text x="{LEFT - 10}" y="{bottom + 17:.1f}" class="m">answers</text>
<text x="{LEFT}" y="{bottom + 46:.1f}">One other favourite number, and whole crowds change their answer.</text>
<text x="{RIGHT}" y="{bottom + 46:.1f}">Other numbers again and again, and the answer hardly moves.</text>
</svg>
"""
    target.parent.mkdir(exist_ok=True)
    target.write_text(svg, encoding="utf-8", newline="\n")
    print(f"{target.name}: {len(svg.encode()) // 1000} KB")


if __name__ == "__main__":
    STAGE = Stage(workers=1)
    try:
        main(STAGE, HERE.parent / "docs" / "crowd.svg")
    finally:
        STAGE.close()
