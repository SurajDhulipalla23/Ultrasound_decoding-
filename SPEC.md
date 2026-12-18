# Project spec: alignment-free cross-session decoding for functional ultrasound

Dec 18, 2026 · @Suraj Dhulipalla

## Summary

Functional ultrasound (fUS) films blood flow in the brain. Blood flow rises where neurons are active, so the film can be used to read what an animal is about to do. This project tests whether a model can keep reading those intentions on a new day, without a person first lining up the images by hand and without a long warm-up.

**Headline claim to test:** a model that learns the image alignment itself needs as few warm-up trials as the published hand-aligned method, and ends up just as accurate.

**Secondary question:** does anything transfer from one animal to the other?

**Scope:** offline analysis of three public Caltech datasets. No new recordings and no animal or human-subjects work.

**Primary output:** one figure per monkey showing accuracy against number of calibration trials on held-out sessions, for the published baseline and the learned model.

## Background

### What the recordings are

- An ultrasound probe sits over an opening in the skull and images one thin slice of brain, about 12.8 mm wide and 16 mm deep.
- It produces 2 images per second. Each pixel shows how much blood is moving there.
- The signal is indirect and slow. Blood flow follows neural activity by a second or more.
- No electrodes enter brain tissue. In monkeys the method still needs a skull opening, because bone blocks most of the ultrasound.

### What the experiment was

In the [2023 Caltech study](https://www.nature.com/articles/s41593-023-01500-7), two monkeys saw a target, held its location in memory, then looked or reached towards it. A decoder read the last three images before the movement and predicted the direction. In closed-loop sessions, that prediction controlled the task directly.

### The problem this project addresses

The probe never lands in exactly the same place twice. Each day the image is slightly shifted or rotated, so a decoder trained on yesterday’s pixels misreads today’s. Two fixes exist:

- **Start from scratch every day.** The decoder needs about 100 warm-up trials before it is useful.
- **Reuse an earlier day.** A person semi-manually shifts and rotates the old images to match the new ones, then the old decoder gives a head start.

For a device someone uses daily, neither a long warm-up nor a technician aligning images is practical.

### What is already known

Reusing an earlier day works. The numbers below are from the 2023 study, for two-direction eye movements, where guessing gives 50%.

| Monkey | Accuracy, from scratch | Accuracy, reusing an earlier day | Trials to beat chance, from scratch | Trials to beat chance, reusing |
| --- | --- | --- | --- | --- |
| P | 75.4% | 80.2% | 40 | 9 |
| L | 62.3% | 66.8% | 103 | 71 |

- The decoder in that study is simple: a linear method (PCA followed by LDA).
- The old decoder alone, with no data from the new day, did not give a significant benefit.
- Only shifts within the image slice were corrected. If the probe imaged a slightly different slice, nothing fixed that.
- A [2025 follow-up](https://www.nature.com/articles/s41467-025-63826-z) on the same monkeys decoded direction across sessions months to years apart.
- A separate Caltech model, [VARS-fUSI](https://www.biorxiv.org/content/10.1101/2025.04.16.649237v1.full), uses deep learning to form the images and generalises across animals. It does not address decoding.

### The gap

No published work found so far combines these three things:

1. A decoder that aligns days automatically, with no human step.
2. A decoder that works on a new day with zero warm-up trials.
3. A test of whether a decoder trained on one animal helps with another.

The literature search behind this was not exhaustive. Check recent preprints before starting.

### Terms used in this document

| Term | Meaning |
| --- | --- |
| Session | One day’s recording from one animal |
| Trial | One remembered target and one movement |
| Decoder | A model that predicts the intended direction from brain images |
| Calibration trials | Trials from the new session used to tune the decoder before it is trusted |
| Registration | Shifting and rotating one day’s images to match another day’s |
| Pretraining | Training a model on earlier data before it sees the new session |
| Self-supervised | Learning from images alone, with no direction labels |
| Held-out | Data the model never saw during training, used only for the final test |

## Research questions

Each question has a pass mark set in advance, so the result cannot be bent to fit afterwards. The marks below are starting values. Revise them once the published baseline is reproduced, then freeze them in `PREREGISTRATION.md`.

| ID | Question in plain words | Pass mark |
| --- | --- | --- |
| RQ1 | Can the model line up a new day’s images by itself? | With automatic alignment, it needs no more warm-up trials than the hand-aligned baseline (about 9 for monkey P, 71 for monkey L). |
| RQ2 | Does it work on a new day with no warm-up at all? | Accuracy on held-out sessions with zero calibration trials is significantly above chance. |
| RQ3 | Does learning from unlabelled images help? | The pretrained model beats the same model without pretraining at 10, 20 and 50 calibration trials. |
| RQ4 | Does anything carry over between animals? | A model trained on one monkey needs fewer warm-up trials on the other than starting from scratch. Exploratory only. |

A simple linear decoder may still win on this much data. That outcome is a valid result and the write-up reports it as one.

## Datasets

All three datasets are public releases from Caltech. The first is the main one; the second adds unlabelled images for pretraining; the third is optional.

| Dataset | What is in it | Size | Licence | Role here |
| --- | --- | --- | --- | --- |
| [Closed-loop BMI](https://data.caltech.edu/records/pa710-cdn95) (2023) | Two macaques, 24 sessions (11 for monkey L, 13 for monkey P), 2 or 8 eye-movement targets, some reach sessions, 2 images per second | 34.3 GB | CC BY-NC 4.0 | Main training and test data |
| [LIP saccade mapping](https://data.caltech.edu/records/p5jan-02r60) (2025) | Two monkeys, memory-guided eye movements, same brain area | 56.5 GB | CC0 | Extra images for pretraining; long-gap test |
| [Human cranial window](https://data.caltech.edu/records/f3y3k-em558) (2024) | One human participant, finger movement, plus rodent recordings | 958 MB | CC BY-NC 4.0 | Optional cross-species check |

### How the data is split

- **Held-out sessions:** for each monkey, the last 3 sessions by date are set aside. They are used once, for the final test.
- **Validation sessions:** the 2 sessions before those are used to choose model settings.
- **Within a held-out session:** the first trials are the calibration pool. The remaining trials are the test set.
- **Cross-animal test:** train on every session from one monkey, test on the held-out sessions of the other.

### Limits

- Labelled data is small. Sessions start with about 100 training trials, so expect a few thousand labelled trials in total.
- Two animals cannot support a general claim about new individuals.
- Each recording is one 2D slice. Shifts out of that slice cannot be corrected.
- Monkey L decodes much worse than monkey P in the published results. Report the two separately.

### Not yet verified

- Trial counts per session and the exact variable layout. The 2023 release is MATLAB files with a PDF describing the variables.
- The number of sessions and file layout in the 2025 release.
- Whether the imaging planes in the 2025 release match the 2023 ones. Both papers name the monkeys L and P.

## Method

The work is four steps. Each one builds on the last, and the first is a check that the published results can be reproduced.

### Step 1: reproduce the published decoder

- Build the linear decoder from the 2023 study: PCA to compress each image, then LDA to pick a direction.
- Reproduce both published settings: from scratch each day, and reusing an earlier day after registration.
- Nothing later is credible until these numbers are close to the paper’s.

### Step 2: learn from unlabelled images

There are far more images than labelled trials, because the probe records continuously. This step uses them.

- Train a small masked autoencoder on short clips from all training sessions. The model sees a clip with patches hidden and learns to fill them in.
- While training, randomly shift and rotate the clips by a few pixels. This imitates the probe landing in a different place each day, so the model learns to ignore it.
- The result is an encoder: a model that turns a clip into a compact summary.

### Step 3: make alignment automatic

Two options, compared against each other:

| Option | How it works |
| --- | --- |
| Learned registration | A small network predicts the shift and rotation that maps a new session onto a reference image, then applies it. No human step. |
| Session token | The model is given each session’s average blood-vessel image as extra input and learns to compensate internally. |

The published semi-manual registration is the reference both are judged against.

### Step 4: decode direction

- Freeze the encoder. Add a small classifier on top that predicts direction from the last three images before movement, as in the original study.
- For a new session, tune only the classifier on k calibration trials. Sweep k over 0, 5, 10, 20, 50 and 100.
- For 8 directions, predict horizontal and vertical components separately and combine them, as the original study does.

## Evaluation

### What is measured

| Metric | Meaning | Why |
| --- | --- | --- |
| Accuracy (2 directions) | Share of test trials with the right direction; chance is 50% | The paper’s main number |
| Mean angular error (8 directions) | Average angle between predicted and true direction | The paper’s 8-direction number |
| Trials to significance | Calibration trials needed before accuracy is reliably above chance | Measures warm-up time |
| Zero-shot accuracy | Accuracy with no calibration trials | The hardest and most practical case |

### What is compared

| Condition | Uses earlier sessions | Alignment | Model |
| --- | --- | --- | --- |
| From scratch (published) | No | None needed | PCA + LDA |
| Hand-aligned reuse (published) | Yes | Semi-manual registration | PCA + LDA |
| Auto-aligned linear | Yes | Learned registration | PCA + LDA |
| Deep, no pretraining | Yes | Learned | Encoder trained on labels only |
| Deep, pretrained | Yes | Learned registration | Pretrained encoder + classifier |
| Deep, pretrained, session token | Yes | Session token | Pretrained encoder + classifier |
| Cross-animal | Other monkey only | Learned | Pretrained encoder + classifier |

The third row matters. It separates the benefit of automatic alignment from the benefit of a deep model.

### Ablations

- Pretraining with and without the shift-and-rotate augmentation.
- Amount of unlabelled pretraining data: 25%, 50%, 100%, and 100% plus the 2025 release.
- Number of images fed to the decoder: 1, 3 or 5.

### Statistics

- At least 5 random seeds per condition.
- Significance against chance by permutation test. Switch to the original study’s test once it is confirmed from the paper’s methods.
- 95% confidence intervals by bootstrap over test trials.
- Results reported per monkey, never pooled.
- Pass marks, splits and metrics are committed in `PREREGISTRATION.md` before the held-out sessions are touched.

## Supporting analyses

These two checks show whether the model is reading brain activity in a sensible way, not just scoring well.

- **How early can direction be read?** Run the decoder at each image during the memory period and plot accuracy against time. The signal lags neural activity and the published system adds about 800 ms of processing delay, so this shows the real speed limit.
- **Where is the model looking?** Compute which pixels most affect the prediction and overlay them on the anatomy. The 2023 study found dorsal LIP and area 7a most informative in its example session. Agreement supports the model; disagreement is worth a paragraph.

## Repository layout

Suggested repository name: `fus-xsession`.

```
fus-xsession/
  README.md              # the question, headline figure, quickstart
  SPEC.md                # this document
  PREREGISTRATION.md     # frozen pass marks, splits, metrics
  pyproject.toml
  Makefile               # make data | baseline | pretrain | eval | figures
  configs/               # one YAML per experiment
  scripts/
    download_data.py     # fetches the Caltech archives, checks sizes
    convert_mat.py       # MATLAB files to a common array format
    make_splits.py       # writes session and trial manifests
  splits/                # committed JSON manifests, no imaging data
  src/fus_xsession/
    data/                # loaders, clip sampling, augmentation
    baseline/            # PCA + LDA, rigid registration
    models/              # masked autoencoder, registration net, classifier
    pretrain.py
    calibrate.py
    eval/                # accuracy, angular error, trials to significance
    analysis/            # decoding onset, attribution maps
  tests/
  notebooks/             # figure generation only
  paper/
  results/               # small CSVs of final metrics
```

Standards:

- `make figures` regenerates every figure from the CSVs in `results/`.
- No imaging data in the repository. Two of the three datasets are non-commercial, so derived data is not redistributed either.
- Every run logs its seed, config and git commit.
- Tests cover the split logic, the baseline decoder and the metrics. One test asserts that calibration and test trials never overlap.
- CI runs lint and tests on small synthetic clips.
- Code under the MIT licence. Each dataset’s licence is listed in the README.

## Milestones

The plan assumes 6 weeks of part-time work and one GPU. The images are small, so compute is not the constraint. Do not start a week until the previous exit criterion is met.

| Week | Work | Exit criterion |
| --- | --- | --- |
| 1 | Download, convert MATLAB files, build loaders and split manifests | Every session loads; trial counts recorded; tests pass |
| 2 | Reproduce the published linear decoder, with and without hand-aligned reuse | Per-monkey accuracy within 5 points of the paper |
| 3 | Masked autoencoder pretraining; automatic registration | Reconstructions look right; auto-aligned linear decoder matches hand-aligned on validation sessions |
| 4 | Classifier and calibration sweep; freeze `PREREGISTRATION.md` | Calibration curves for every condition on validation sessions |
| 5 | Held-out sessions, cross-animal test, ablations, supporting analyses | Final numbers with confidence intervals in `results/` |
| 6 | Write-up and README | `make figures` reproduces every figure from a clean clone |

The human dataset check is optional and adds about a week.

## Risks and fallbacks

| Risk | How it shows up | Fallback |
| --- | --- | --- |
| The linear decoder wins | Deep models do not beat PCA + LDA at any trial count | Report it. Show how the gap changes with the amount of unlabelled data. Keep automatic alignment as the contribution. |
| The baseline does not reproduce | Week 2 exit criterion missed | Check preprocessing against the paper’s methods; contact the authors; report the discrepancy openly |
| Automatic alignment fails on some sessions | Large errors on sessions where the probe imaged a different slice | Flag those sessions using an alignment-quality score; report results with and without them |
| Cross-animal transfer is nil | No benefit over starting from scratch | Report as a negative result with the anatomical differences that likely explain it |
| Too little data for stable conclusions | Wide confidence intervals on 3 held-out sessions | Use leave-one-session-out across all sessions as a secondary analysis |
| Someone has already published this | A recent preprint covers alignment-free fUS decoding | Use their method as a baseline and focus on the calibration curve and cross-animal test |

## Deliverables

- A public repository matching the layout above.
- The headline figure at the top of the README, with a one-sentence claim and its number.
- A 4 to 6 page write-up in `paper/`, with a section on what did not work.
- `PREREGISTRATION.md`, committed before the first held-out evaluation.
- A reproduction table: the paper’s numbers next to this repository’s numbers for the published decoder.

Done means:

- [ ] A clean clone plus `make data && make figures` reproduces every figure.
- [ ] Every number in the write-up traces to a CSV in `results/`.
- [ ] Each research question is marked passed, failed or inconclusive against its frozen pass mark.
- [ ] Results are reported separately for each monkey.
- [ ] CI is green and dataset licences are listed.

## Sources

- [Decoding motor plans using a closed-loop ultrasonic brain-machine interface](https://www.nature.com/articles/s41593-023-01500-7) (Griggs, Norman et al., Nature Neuroscience, 2023); [author copy](https://authors.library.caltech.edu/records/9jqh1-w6t02/preview/s41593-023-01500-7.pdf)
- [Dataset for the 2023 study](https://data.caltech.edu/records/pa710-cdn95) (CaltechDATA)
- [Dataset for the 2025 LIP saccade study](https://data.caltech.edu/records/p5jan-02r60) (CaltechDATA)
- [Dataset for the 2024 human cranial window study](https://data.caltech.edu/records/f3y3k-em558) (CaltechDATA)
- [VARS-fUSI](https://www.biorxiv.org/content/10.1101/2025.04.16.649237v1.full) (bioRxiv, 2025), read from a search summary only
- [Functional ultrasound neuroimaging reveals mesoscopic organization of saccades in the lateral intraparietal area](https://www.nature.com/articles/s41467-025-63826-z) (Nature Communications, 2025), read from a search summary only; the page did not load
