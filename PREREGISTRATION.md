# Preregistration

Status: DRAFT

This file fixes the pass marks, splits and metrics before any held-out session is
read. While the status above is `DRAFT`, every command that would open a held-out
session refuses to run (`src/fus_xsession/eval/guard.py`). To freeze: settle the
open decisions below, revise the pass marks against the reproduced baseline,
change the status line to `Status: FROZEN`, and commit. Held-out access is then
logged to `results/heldout_access.log`.

Nothing below has been run on real data yet.

## Open decisions (must be settled before freezing)

1. **Which session split.** The spec holds out the last 3 sessions per monkey by
   date. With the real session record that gives:

   | Monkey | Held-out | Validation | Problem |
   | --- | --- | --- | --- |
   | P | S20, S22, S24 (all reach) | S16 (8-target), S18 (reach) | No two-target saccade session is tested; the only earlier reach session is used for validation. |
   | L | S19, S21, S23 (all 8-target, plane cor_11) | S15, S17 | No two-target session is tested; one training session exists at that plane. |

   The headline pass marks (9 and 71 trials) are for two-target saccades, so they
   could not be evaluated. The alternative, `splits/bmi2023_by_group.json`, holds
   out the latest sessions within each group of combinable sessions (same animal,
   task, targets, plane): 2 held-out and 1 validation per group, or 1 held-out
   where a group has only 4 sessions. All configs currently point at this one.
   The literal split is kept as `splits/bmi2023_by_monkey.json`.

2. **What stands in for the hand-aligned baseline.** The published alignment was
   done by a person in an interactive tool and the resulting transforms are not
   in the data release. The reuse baseline here uses an automatic intensity-based
   rigid registration instead (`reuse_linear_classical`), and RQ1 is judged
   against both that and the published numbers. A file of manual transforms can
   be supplied through `registration.manual_file` if someone repeats the manual
   step.

3. **How RQ1's "warm-up trials" is counted.** The published 9 and 71 come from
   replaying a session online with retraining after every trial. The calibration
   sweep only tests k = 0, 5, 10, 20, 50, 100, so it cannot resolve 71 from 100.
   Either add sizes (for example 15, 30, 75) or judge RQ1 on online replay.

4. **Paper numbers.** The published values in `baseline/reproduce.py` are copied
   from the spec. Confirm them, the sessions they average over, and the number of
   trials collected before the first prediction (`baseline.min_train`, currently
   30, a placeholder) against the paper's methods.

5. **Which trials count.** Currently every trial whose memory period completed
   (`data.trial_filter: completed`). The alternative is successful trials only.
   In closed-loop sessions success depended on the online decoder being right,
   so "successful only" would select trials the published decoder found easy.

## Research questions and pass marks

Starting values from the spec. Revise after the baseline is reproduced, then freeze.

| ID | Question | Pass mark | Compared conditions |
| --- | --- | --- | --- |
| RQ1 | Can the model line up a new day's images by itself? | With automatic alignment, trials to significance is no more than the hand-aligned baseline: about 9 (monkey P) and 71 (monkey L), two-target saccades. | `reuse_linear_learned`, `deep_pretrained` vs `reuse_linear_classical` and the published numbers |
| RQ2 | Does it work on a new day with no warm-up? | Accuracy at k = 0 on held-out sessions is significantly above chance (p < 0.05). | `deep_pretrained`, `deep_pretrained_token`, `reuse_linear_learned` |
| RQ3 | Does learning from unlabelled images help? | The pretrained model beats the same model without pretraining at k = 10, 20 and 50: the 95% bootstrap interval of the accuracy difference excludes zero at all three. | `deep_pretrained` vs `deep_supervised` |
| RQ4 | Does anything carry over between animals? | A model trained on one monkey needs fewer warm-up trials on the other than starting from scratch. Exploratory; no pass or fail. | `cross_animal` vs `scratch_linear` |

Each question is marked passed, failed or inconclusive. Inconclusive means the
interval that decides it is too wide to say either way. A linear decoder winning
is a valid result and is reported as one.

## Data and splits

- Main data: the 2023 closed-loop release, 24 sessions (11 monkey L, 13 monkey P).
- Session roles: see open decision 1. Manifests are in `splits/`.
- Within a validation or held-out session, trials are taken in order: the first
  100 are the calibration pool and all later trials are the test set. If fewer
  than 20 test trials would remain, the pool shrinks; calibration sizes larger
  than the pool are skipped for that session. The test set is identical for every k.
- A decoder for a session may reuse training-role sessions of the same animal,
  task, number of targets and imaging plane.
- Cross-animal: sources are the other monkey's sessions with the same task and
  number of targets. On held-out sessions, every session of the source monkey is
  used; on validation sessions, only its training sessions.
- Pretraining (masked autoencoder and registration network) reads training-role
  sessions only.
- The 2025 LIP release re-publishes 10 of the 2023 recordings under new session
  numbers (same animal, date and trial count). Any 2025 session recorded on the
  same day as a validation or held-out session is excluded from pretraining.

## Metrics

| Metric | Definition |
| --- | --- |
| Accuracy (2 targets) | Share of test trials with the right direction; chance 50%. |
| Mean angular error (8 targets) | Mean absolute angle between predicted and true direction. Horizontal and vertical components are predicted separately; a combined prediction of "centre" counts as 180 degrees. |
| Trials to significance | Smallest tested k from which every larger tested k is significant. |
| Zero-shot accuracy | Accuracy at k = 0. |

## Statistics

- Significance against chance uses the original study's tests, confirmed from its
  published analysis code: one-sided binomial test for two targets; for eight
  targets, mean angular error against a null of uniformly random directions.
  A label-permutation p-value is reported alongside.
- 95% confidence intervals by bootstrap over test trials (2000 resamples).
- 5 seeds for every condition with a trained network. The linear decoders are
  deterministic given the calibration trials, so they are run once.
- Results are reported per monkey and per session group, never pooled across
  monkeys.
- alpha = 0.05. No correction across the four questions; RQ4 is exploratory.

## Ablations

- Pretraining with and without the shift-and-rotate augmentation.
- Unlabelled data: 25%, 50%, 100%, and 100% plus the 2025 release.
- Images fed to the decoder: 1, 3 or 5.

## Deviations

Record any change made after freezing here, with the date and the reason.
