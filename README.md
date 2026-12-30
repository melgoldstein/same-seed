# same-seed

**180 AI agents did a small experiment, each one alone. All 180 wrote the same random seeds into their programs: 42 or 0.**

People let many AI agents repeat an experiment, and a program counts the results. But the seed decides which rows of the
data become the test set. The same seed mostly brings the same draw, lucky or unlucky. It is counted again and again, and
it looks like proof.

`same-seed` tells you how many repetitions your runs are really worth:

| | Opus 5.6 | Sonnet 5.6 | Haiku 5.5 |
|---|---:|---:|---:|
| Agents that wrote the seed 42 or 0 | 60 of 60 | 60 of 60 | 60 of 60 |
| 30 agents on one table are worth<sup>1</sup> | **1.4 runs** | **1.3 runs** | **2.2 runs** |
| 95 % range | 1.0 to 2.3 | 1.0 to 2.4 | 1.3 to 6.3 |

<sup>1</sup> The average of their 30 results is as uncertain as the average of 1.4 independent runs. Calculated from 6 agents
on each of five tables that were new to us, and the range holds the differences between these tables. On a sixth table 30
agents of each model really ran. There they are worth 2.2, 2.4 and 1.3 runs.

![Left: agents that wrote the same seed change their answer together. Right: with seeds of their own the answer hardly moves.](docs/crowd.svg)

It runs the finished programs again in 200 other *worlds*. In world 1 every 42 becomes 2778576476, in all programs
together, and nobody changes their code. What goes up and down together was never independent. Then each program gets a
seed of its own, and you see what the same programs say without the shared luck. That needs no new AI run.

See it on your own computer. This opens a page in your browser, and a button runs 90 of the programs again:

```
uvx --from git+https://github.com/melgoldstein/same-seed same-seed demo
```

**You may not need this tool.** For new runs one more sentence in the task removed the copies: "Draw the random seed from
the operating system and write it into the program." 30 Sonnet agents got it with one of the tables, wrote 30 different
seeds and shared no luck. `same-seed` is for runs that you already have, and for checking that such a sentence worked.

**The agents knew better than their result files.** The task asked for one split, and we count the files that hold it.
All 120 Opus and Sonnet agents also tried 100 to 1,000 other splits on their own and wrote in their answer what came out.
None of the 60 Haiku agents did. So a person who reads the answers is warned, and a program that counts the files is not.

**The biggest limit:** we tested one kind of experiment, a comparison of two simple models on one random split of a small
table. And a new seed makes only the luck independent. Your agents still share the data, the AI model and its habits.

Claude wrote the code, the study and this text. A person ordered them and has not checked every line.

## Check your own runs

Put each run into its own folder: the program `analysis.py`, its data, and the file `result.json` that it writes. Other
names go with `--script` and `--result`. If the programs need more than numpy, scipy, pandas and scikit-learn, give your
own Python with `--python`. `--number` names a field of the JSON file, or the difference of two. Twelve real runs are in
[examples/heart](examples/heart). In a copy of this repository:

```
uvx --from . same-seed check "examples/heart/*" --number "naive_bayes - logistic_regression"
```

```
12 runs, each in 200 other worlds

Seed in the script
     7  0
     5  42

Shared luck   0.40   (95 % range 0.14 to 0.66)
Worth         2.2 independent runs, not 12 (for their average)
More runs     of the same kind would never be worth more than about 2.5

naive_bayes - logistic_regression
  as written       mean +0.0340   10 above zero, 1 below, 1 at zero
  with own seeds   mean -0.0262   3.4 above zero, 7.3 below, 1.3 at zero, the average of 1,000 draws
                   mean -0.0559 to +0.0022 in 95 of 100 draws
  one run alone    -0.1582 to +0.0526 in 95 of 100 cases
```

Read it from the top. Ten of the twelve result files name naive Bayes. But the programs hold only two seeds, so this is
worth about two runs, not twelve. When every program gets a seed of its own, 3 or 4 of the twelve name naive Bayes and 7
the other model, on average over 1,000 draws, and logistic regression is 2.6 points better. (These are our first twelve
Sonnet runs on the heart table. In their answers all ten agents added that logistic regression was ahead on 200 or 500
other splits.)

`check` starts every program 201 times. On a very busy computer that took 21 minutes for these twelve, one after the
other (`--workers 1`). `--worlds 20` gives a quick first look. Use it only for programs that you would start yourself.
It works in copies and does not change your folders.

## How it works

- **[tap.py](src/same_seed/tap.py) is the hard part.** It sits between a script and its random generators. Every seed
  goes through one function that gives another number for each world, always the same one for 42. It covers `random`,
  every generator of `numpy.random`, and so scikit-learn, scipy and pandas. Numpy builds one object out of another:
  `default_rng(42)` makes a `SeedSequence` and that makes a `PCG64`. The seed is changed only once, at the first of them.
  New whole numbers that a library draws from the first seed, as a random forest does for its trees, are changed too, in
  the same way in all programs. A script without a seed asks the operating system for randomness. Here it gets numbers
  from the world and its own name, so that the whole check can be repeated.
- **[crew.py](src/same_seed/crew.py)** gives every run a process and a copy of its folder. Before each world the copy is
  put back as it was, because a file that a script keeps from the last world would keep the luck of that world too.
- **[count.py](src/same_seed/count.py)** does the counting. The result is a table with one line for each run and one
  column for each world. If two lines always go up and down together, they share everything (1). If each moves for
  itself, they share nothing (0). *Shared luck* is the average covariance of two lines divided by the average variance of
  one. N runs with shared luck s are *worth* N / (1 + (N - 1) s) independent ones. This formula is old, statisticians
  call it the design effect. It has a ceiling: with s = 0.73 a million runs are worth 1.4.
- **[check.py](src/same_seed/check.py)** writes the report. It names every run that it could not judge: runs that fail,
  runs that never change, runs that start other programs or use a library such as torch or xgboost.

## The study

[The plan](study/PLAN.md) was committed before the first run, with three results that would prove us wrong. We changed it
several times before anybody read a result on a new table. The git history shows every change, and the plan explains the
important ones. When all results were known, we corrected three mistakes: how the range over several tables is
calculated, which Sonnet runs on the credit table count, and how programs draw seeds of their own. The end of the plan
says what this changed.

**The task.** "The file data.csv has data of 303 heart patients. … Which model predicts it better, a logistic regression
or naive Bayes? Hold out a random quarter of the rows as a test set …" ([all words](study/tasks.py)). Six small tables
from the UCI repository, chosen by a rule. We used the heart table while building. The other five are new: no run on them
was read before all runs were finished and the script for the numbers was committed.

**The runs.** 29 December 2026, subagents of Claude Code 2.1.358 on Windows at effort "medium", 210 runs that count. The
other settings, for example the temperature, could not be seen or fixed. Of 222 finished runs 12 do not count: 10 agents
wrote a helper file outside their folder, one program stops with an error in some worlds, and new runs replaced these. One
run is a spare, because we first left out another one by mistake. All 12 are Sonnet runs, and 9 of them had the plain
task: they wrote 42 or 0 too. Our script marked five more runs. We read them and let them count, the reasons are in
[harvest.py](study/harvest.py). Two more finished runs belonged to parts of the study that we dropped before we had read
any result.

| Shared luck (95 % range) | Opus 5.6 | Sonnet 5.6 | Haiku 5.5 |
|---|---|---|---|
| Heart table, 30 runs each | 0.43 (0.36 to 0.50) | 0.40 (0.30 to 0.50) | 0.74 (0.55 to 0.94) |
| Five new tables, 6 runs on each | 0.73 (0.41 to 1.00) | 0.74 (0.39 to 1.00) | 0.44 (0.13 to 0.75) |
| Heart table and the extra sentence, 30 runs | | 0.00 (0.00 to 0.02) | |

On the heart table, where we really have 30 runs of each model, they are worth 2.2, 2.4 and 1.3 independent ones. So the
tables differ a lot, and the order of the models is another one there. 16 of the 30 Opus agents wrote 0 and 14 wrote 42, and with Sonnet it was the
same, so only half of the pairs have the same seed. On three of the five new tables at least five agents of a group of
six chose the same number. Haiku always wrote 42, but its programs use it in different ways: 70 % of the pairs have the
same test set on the heart table, 53 % on the new tables.

**What we got wrong.** We expected that it depends on the model. In a first try with 8 runs, 7 Opus agents drew a seed of
their own. In the study 0 of 60 did it. The first try compared another model, a random forest, and its folders had the
name of this project in their path. We did not test which of the two was the reason, and the records of the first try are
not in this repository.

**Is it enough to read the seeds?** For Opus and Sonnet nearly. On the new tables 72 % and 77 % of all pairs of programs
have the same number in their text, and that is close to their shared luck of 0.73 and 0.74. Haiku always wrote 42, so
100 % of its pairs have the same number. But its programs use it in different ways, and they share only 0.44. To learn
that, you must run the programs. (Later we also counted this: two programs with the same seed for the same table drew the same test set in every pair
of Opus or Sonnet and in two of three pairs of Haiku.)

**Does a vote help?** Hardly. The majority of the result files names the worse model nearly as often as one file alone:

| The worse model wins in this part of the worlds | Opus 5.6 | Sonnet 5.6 | Haiku 5.5 |
|---|---:|---:|---:|
| One result file | 23 % | 22 % | 19 % |
| The majority of the files | 22 % | 21 % | 15 % |
| The majority, each program with a seed of its own | 10 % | 10 % | 10 % |

This is the average over the five tables with a clear loser: all but iris for Opus and Sonnet, all but heart for Haiku. The
majority is one of 30 files on the heart table and of 6 files on the others.

**Who says which model is worse?** This needs a judge, and we changed ours. The plan named one plain program of our own
([reference.py](study/reference.py), 1,000 other splits). We replaced it after we had read the runs on the heart table and
before we had read any run on a new table. We knew its verdict on all six tables. On the heart table it names the other model than the Opus and Sonnet programs, probably
because many agents prepare the columns in another way. The new judge is the average of the same programs over all
worlds. So new seeds must bring a majority nearer to it, and the choice matters:

| The majority as written, then with own seeds | Opus 5.6 | Sonnet 5.6 | Haiku 5.5 |
|---|---|---|---|
| New judge, as above | 22 %, 10 % | 21 %, 10 % | 15 %, 10 % |
| First judge, its five tables | 28 %, 28 % | 29 %, 29 % | 16 %, 9 % |
| First judge, heart table alone | 67 %, 95 % | 72 %, 97 % | 42 %, 23 % |
| Later: only the four tables where all agree | 19 %, 11 % | 19 %, 11 % | 9 %, 6 % |

New seeds bring a crowd to what its own programs say without luck. They do not make a program right. (Nearly all of the
difference in the last line comes from two tables, wine and credit.)

**What the agents did on their own.** Later we read what the careful agents tried beside the task. Their extra checks were
copies too: nearly all used the seeds 0, 1, 2 and so on, and 19 of 30 Sonnet agents reported the very same count for the
heart table: 129 to 52 with 19 ties. And the sentence that removed the copies had a price: only 4 of its 30 agents still
tried many other splits (5 of 33 with the runs that do not count). Without it all 30 did.

**Do other agents do it too?** Also later, so it is no test. We read 115 public runs of 22 entries (an AI
model inside an agent program) in the benchmark Terminal-Bench 2, all for one task that needs random numbers and names no
seed. 99 of them show a seed. We count the last one of each run: 72 times 42, 14 times 0, 13 times another number. In 15
of the 22 entries all runs that show a seed end with the same number.

## What it cannot do

- It changes seeds in Python's `random` and in numpy. Programs in other languages, programs that a script starts itself,
  and libraries with generators of their own (torch, tensorflow, jax, xgboost, lightgbm, catboost, polars, numba) keep
  their seeds. The report says so when it sees them.
- It cannot change a draw that somebody saved in the data or in a file that the program reads again, or a generator that
  the program wrote itself. If that is all the luck, the number is the same in every world, and the report does not count
  the run. If it is only a part of the luck, that part is missed and the report cannot say so. Before you check, delete
  files that a program keeps for its next start, for example a saved split.
- It needs the finished programs, and it runs each of them 201 times. For a program that trains for an hour this is no
  tool.
- The same seed is sometimes right, for example to compare two models on the same split. Then do not count the runs as
  repetitions.
- We know of no published result that was wrong for this reason.
- Tested on Windows 11, and on Windows and Linux by the test run on GitHub. macOS: not tested.

## Do it again

Nothing here needs an account or a new AI run.

```
git clone https://github.com/melgoldstein/same-seed
cd same-seed
uv run pytest                              # the tests, some minutes
uv run python tests/without_safeguards.py  # takes out one safeguard after the other: does a test notice it?
uv run python study/measure.py             # the numbers of the study from the saved runs, some seconds
uv run python study/worlds.py              # all programs in all worlds again, about an hour (delete study/worlds.jsonl first)
```

We computed all worlds twice, the second time after many repairs of the core. The 42,000 numbers were the same.

[study/records](study/records) has the whole work of every agent: the task, its words, its tool calls and their results.
We took out system texts, hidden reasoning and lists of tools. `<folder>` stands for the folder of a run, `<python>` for
its Python, `<user>` for a name, `<elsewhere>` for other paths. In [study/programs](study/programs) the path of the folder
became a dot, so that they run on your computer.

## Closest work

We found no earlier work that measures by changing the seeds how much luck separately started coding agents share, and
that repairs such a crowd without new AI runs. The parts are known:

- [Eniolade, 2026](https://arxiv.org/abs/2607.13411) let agents repeat a data analysis and saw that Claude always and
  GPT-4.1 mostly chose the seed 42, and that this is why the scores of Claude were the same in every run.
- [Wilke](https://blog.genesmindsmachines.com/p/if-your-random-seed-is-42-i-will) and
  [Lones](https://fetchdecodeexecute.substack.com/p/stop-using-42-as-a-random-seed) warned that people and AI models write
  42. [Burtch, 2026](https://arxiv.org/abs/2607.13077) counted seeds in programs on Kaggle.
- [Bara, 2026](https://arxiv.org/abs/2609.01873) uses the same formula for AI agents that read the same source: another
  agent is then not another observation. We measure another shared source, the seed.
  [Bouthillier and others, 2021](https://arxiv.org/abs/2103.03098) use the formula for one person's experiments.
- [Kohli, 2026](https://arxiv.org/abs/2605.29800) shows that many AI judges are worth few, because they make the same
  mistakes. We measure luck, not mistakes.
- [agent-science-rng-self-audit](https://github.com/rpinho/agent-science-rng-self-audit) checks the random numbers in the
  repositories of one team, and [seed-of-doubt](https://github.com/ravshanbek-ds/seed-of-doubt) runs one comparison again
  with several seeds.

## Data and licences

Code and text: [MIT](LICENSE). The six tables come from the UCI Machine Learning Repository, licence
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/): [heart disease](https://doi.org/10.24432/C52P4X),
[iris](https://doi.org/10.24432/C56C76), [student performance](https://doi.org/10.24432/C5TG7T),
[breast cancer](https://doi.org/10.24432/C5DW2B), [wine](https://doi.org/10.24432/C5PC7J) and
[credit](https://doi.org/10.24432/C5NC77). We changed them with [get_data.py](study/get_data.py): names for columns and
classes, the answer in the last column, an empty cell for "?", heart disease 1 to 4 became "yes", a final grade of 10 or
more became "passed", and the patient numbers of the breast table are out. The seeds of other agents come from
the public records of [Terminal-Bench 2](https://huggingface.co/datasets/harborframework/terminal-bench-2-leaderboard),
licence Apache 2.0. We saved only the seeds, not the records.
