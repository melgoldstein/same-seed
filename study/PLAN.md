# The plan, written before the runs

Committed on 29 December 2026, before the first run of the study. A pilot came before it: 8 runs per model on the heart
table, with a random forest in the place of naive Bayes. Its folders had the name of this project in their path, so it
does not count for any number.

## The question

Many AI agents get the same task: do this small experiment and tell us the result. Each works alone. How many
independent repetitions do we really get?

## What the pilot showed

- Sonnet 5.6 and Haiku 5.5: all 16 programs used the seed 42, and all had the same test patients.
- Opus 5.6: 7 of 8 programs used a seed that the agent first drew from the operating system. No two had the same patients.

## Changed after the pilot, before the first run

- Naive Bayes instead of a random forest. It is many times faster, so the demo can run all programs again while you
  watch. It has no settings to choose, so the programs differ by luck and not by taste. On 300 random splits of the heart
  table the two models are close: naive Bayes is better in 53 %, logistic regression in 31 %.
- 390 runs instead of 462: fewer on the unseen tables (8 instead of 12 each) and on the other random steps (10 instead
  of 12). In return 200 worlds for every program instead of 40 or 100.
- This line was added at the end, because a reader missed it here: the same commit also changed the third result that
  would prove us wrong and point 5 of what we measure (it was "the vote"), let programs count that write no seed down and
  so give another result when they run again, and added the second simple opponent, looking for the number.

## Made smaller on 29 December 2026, before any result was read

- 210 runs instead of 390, because AI requests are limited. Each version that we compare still has 30 runs on the heart
  table, and each model has 30 on the unseen tables.
- Dropped: two other kinds of random steps (picking messages for a check, planning a field trial). So this study says
  something about one kind of experiment only: comparing two models on a random split.
- Dropped: two of the three additions to the task. The simplest one stays.
- Ten runs had started before this change, and a pause of the computer cut off three of them. The three are repeated in
  emptied folders. Of the seven others I had searched four records for words that give the study away, for example
  "seed 42". They were not there. I had read no program and no result.
- The folders come from the shuffled list of the bigger plan ([make_runs.py](make_runs.py) in commit a0cd062). Each
  group uses its first runs in that list. Two finished runs belong to dropped parts and are not used. The file with the
  messages is no longer needed, so I took it out of the earlier commits too.
- New rule for wrong crowds: a table counts only if the reference difference is more than 3 standard errors away from
  zero. Otherwise nobody can say which model is worse. I knew two references when I wrote this rule: heart
  (+0.0050 ± 0.0009, it counts) and iris (-0.0013 ± 0.0006, it does not count).

## The runs

Subagents of Claude Code 2.1.358 on Windows, effort "medium", each in a new folder with a name that says nothing.
The exact words are in [tasks.py](tasks.py).

| Part | Tables | Runs |
|---|---|---:|
| A. One table, many agents | heart (used while building) | 30 for each model |
| B. Unseen tables | iris, student, breast, wine, credit | 6 on each, so 30 for each model |
| C. The simple opponent: one more sentence in the task | heart, Sonnet 5.6 only | 30 |

Models: Opus 5.6, Sonnet 5.6, Haiku 5.5.

**Which tables:** the list of the UCI repository, sorted by views, saved on 29 December 2026. From its first 25 entries
all tables for classification with at most 1,000 rows. That gives these six. While building I looked only at heart, and
at the accuracy of logistic regression alone on breast.

**A run does not count** if the agent worked outside its folder or used the internet, if its program or its result file
is missing, or if its program writes its seed down and does not give the recorded result when it runs again. All of them
are counted and named.

*Added while the last runs were still going, before any result on an unseen table was read:* a run that does not count is
replaced by a new run of the same kind, until each group has its number. The most common reason so far: Claude Code offers
every agent a folder for temporary files, and some agents wrote a helper script there. That is outside their folder.

*Added when all programs had run again, before any result on an unseen table was read:* a run is replaced too if its
program stops with an error in one of the 200 worlds, because then it has no complete line in the table. This happened
once. One program of Sonnet 5.6 on the heart table stops itself if the test set has a value that the training set lacks.

## What we measure

1. **Equal pairs:** the share of pairs of runs with exactly the same test rows.
2. **Shared luck:** every program runs again in 200 worlds. In each world every fixed seed is
   replaced by another number, the same one for all programs that share it. The number that we follow is the accuracy of
   naive Bayes minus the accuracy of logistic regression. Shared luck is the average covariance of two programs, divided
   by the average variance of one. For several tables together: the average over the tables.
3. **Worth:** N runs with shared luck s give an average as certain as N / (1 + (N - 1) s) independent runs.
4. **The reference:** the same comparison with one plain program ([reference.py](reference.py)), average over 1,000 other
   splits. It says which model is really better on this table.
5. **Wrong crowds:** the crowd of all programs of one model votes with its result files. In how many of the 200 worlds
   does it name the worse model? A tie between the two counts as half. We compare the crowd as it was written with the
   same crowd after our repair: every program gets a world of its own, so every program has its own seed.

*Changed while the last runs were still going. I had read the runs on the building table and the reference of all six
tables, but no run on an unseen table:* the reference program is no good judge for point 5. On the heart table it prefers
naive Bayes by half a point. But many agents treat the columns in another way, and their own programs prefer logistic
regression when they run on many splits. So the judge is now the crowd itself without its luck: the average of all its
programs over all 200 worlds. A crowd is wrong if its majority names the other model. A table counts if this average is
more than 3 standard errors away from zero. The version with the reference program is reported too.

## What would prove us wrong

1. On the five unseen tables together, the shared luck of Sonnet 5.6 is below 0.5. Then "many agents, one experiment" is
   wrong.
2. The upper end of the range for Opus 5.6 on the unseen tables is above 0.3. Then "it depends on the model" is wrong.
3. Over all tables that count, the repaired crowd of Sonnet names the worse model as often as the crowd as it was
   written, or more often. Then our repair does not help.

## The simple opponents

- **One more sentence in the task** (part C). If it removes the copies, the README says so on its first
  screen.
- **Looking for the number:** read the first seed number out of the text of each program and count the pairs with the
  same number. If this gives the same answer as shared luck, within 0.1 in every group, then nobody needs to run the
  programs again to find the copies, and the README says so.

## After the results

Added on 29 December 2026, when all results were known. None of this was planned, so it is no test:

- Seeds in public runs of other agents ([strangers.py](strangers.py)). The script was written while the last runs were
  still going.
- The extra checks that the agents made beside the task. We noticed them when we read the records for the second time.
- The votes on the four tables on which both judges and all three models name the same worse model. We chose them because a
  reader said that our change of the judge decides the result. It makes the effect of new seeds a little smaller.
- How many pairs of programs with the same seed have the same test rows.

Three things were changed after the results, because readers found mistakes:

- The range of the average over the five new tables held only the errors inside these tables, and all three values of the
  heart table were outside of it. Now the range comes from the differences between the tables. It is wider.
- We had left out the run sonnet-credit-08, because it read a file outside its folder. But Claude Code itself had put the
  long output of the agent there, and we let another run count that did the same. Now it counts, and the run that had
  replaced it is a spare. The shared luck of Sonnet on the new tables went from 0.76 to 0.74.
- With own seeds, two programs may now draw the same world by chance. We had forbidden it. That made the average of a
  crowd move too little when there are few worlds. No vote in the README moved by more than one point.
