# fus-xsession

Alignment-free cross-session decoding for functional ultrasound.

**Question.** Functional ultrasound can read which way an animal is about to move,
but the probe lands in a slightly different place each day, so a decoder needs
either a long warm-up or a person to line up the images by hand. Can a model that
learns the alignment itself get going on a new day with as few warm-up trials as
the published hand-aligned method, and end up as accurate?

**Status: step 1 done on training and validation sessions; no new-method results
yet.** All 24 sessions of the 2023 release are downloaded and converted, and the
published decoder is reproduced on the 16 training and validation sessions (see
[baseline reproduction](#baseline-reproduction)). No network has been trained on
real data and no held-out session has been decoded, so there is no headline
figure. When there is one it goes here, with a one-sentence claim.

The full plan is in [SPEC.md](SPEC.md). Pass marks, splits and metrics are in
[PREREGISTRATION.md](PREREGISTRATION.md), which still has open decisions.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
make install
make test        # unit and end-to-end tests on synthetic sessions, about 15 seconds
make smoke       # the whole pipeline end to end on tiny synthetic data
```

With the data (34 GB download plus 17 GB once converted):

```bash
make data        # download file by file with CRC checks, convert MATLAB files
make baseline    # step 1: reproduce the published linear decoder
make pretrain    # steps 2-3: registration network and masked autoencoders
make eval        # step 4: every condition, validation sessions
make ablations
make figures     # regenerate every figure from results/*.csv
```

`make pretrain` has only been timed on real images, not run to completion: about
0.5 s per step on an Apple M3 Pro, so roughly 3 hours per encoder and 12 hours
for all four, plus a few minutes for the registration network.

`make heldout` runs the final test. It refuses to run until
`PREREGISTRATION.md` says `Status: FROZEN`.

## How it works

| Step | What | Where |
| --- | --- | --- |
| 1 | Published decoder: PCA then LDA on the last 3 images before movement, replayed trial by trial, from scratch and reusing an earlier session | `baseline/` |
| 2 | Masked autoencoder on unlabelled clips, with random shifts and rotations | `models/mae.py`, `pretrain.py` |
| 3 | Automatic alignment, two options: a network that predicts shift and rotation, or feeding the session's vessel image to the encoder | `models/regnet.py`, `session_token` |
| 4 | Frozen encoder plus a small classifier, tuned on k calibration trials (k = 0 to 100) | `eval/`, `calibrate.py` |

Conditions compared (`eval/runner.py`):

| Name | Reuses earlier sessions | Alignment | Model |
| --- | --- | --- | --- |
| `scratch_linear` | No | None | PCA + LDA |
| `reuse_linear_classical` | Yes | Automatic intensity-based search, standing in for the published manual step | PCA + LDA |
| `reuse_linear_learned` | Yes | Learned | PCA + LDA |
| `deep_supervised` | Yes | Learned | Encoder trained on labels only |
| `deep_pretrained` | Yes | Learned | Pretrained encoder + classifier |
| `deep_pretrained_token` | Yes | Session token | Pretrained encoder + classifier |
| `cross_animal` | Other monkey only | Learned | Pretrained encoder + classifier |
| `reuse_linear_unaligned` | Yes | None (control, not in the spec) | PCA + LDA |

## Baseline reproduction

Run on the 16 training and validation sessions (`make baseline`). Held-out
sessions are converted but have not been decoded. Tables are in
[results/figures](results/figures).

**The decoder matches the published one on most sessions.** Replayed under the
conditions of each day (same reused session, only rewarded trials added, first
prediction where the logged ones start), our PCA + LDA lands within 3 points of
the accuracy logged by the authors' closed-loop decoder on 10 of 16 sessions and
within 5 points on 14. It picks the same direction as the logged prediction on
78% to 94% of trials in two-target sessions and 55% to 87% in eight-target ones.

**The first two sessions do not match.** On S1 and S2 (monkey P, the first two
closed-loop days) our replay is 8 and 17 points more accurate than what was
logged. Those two files also log predictions on a different frame from every
later session, which suggests an earlier version of the real-time software. The
cause is not established.

**Against the paper's averages** (two-target saccades):

| Monkey | Mode | Paper | Logged predictions, scored here | Our replay |
| --- | --- | --- | --- | --- |
| P | From scratch | 75.4%, 40.2 trials (5 sessions) | 73.5%, 38.5 trials (2) | 86.4%, 11.3 trials (3) |
| P | Reusing a session | 80.2%, 9.0 trials (3) | 87.3%, 10 trials (1) | 87.2%, 10 trials (1) |
| L | From scratch | 62.3%, 103.4 trials (5) | 65.8%, 92 trials (1) | 66.6%, 71 trials (3) |
| L | Reusing a session | 66.8%, 71.0 trials (4) | 67.7%, 55.5 trials (2) | 75.3%, 49 trials (2) |

"Trials" is predicted trials until accuracy stays significant, the paper's
measure. The columns are not like for like: the paper averages all five
two-target sessions per monkey, and two of each five are held out here, so
session counts differ. "Our replay" also follows the authors' simulation
settings (every completed trial joins the training set), which gives higher
accuracy than the closed-loop rule. The spec's "within 3 points of the paper"
check can only be made once the held-out sessions are opened.

## What is and is not verified

Verified against the real files:

- All 24 session files download and convert. They are MATLAB v7.3 (HDF5), 2 Hz,
  128 pixels wide and 127 to 137 deep; the pipeline crops to 120 x 128.
- Trial extraction. The frame our decoder input ends on is the frame the
  closed-loop decoder predicted on in 23 of 24 sessions; in S1 the prediction
  was logged one frame later. See `results/session_summary.csv`.
- Paper numbers, session counts and methods, read from the open-access text.
- Task-state codes, the 3x3 target grid, the 60-frame z-score buffer, the disk
  filter and the significance tests, from the authors' published MATLAB code.

Found along the way, and handled:

- A memory period that ends in target acquire and then an abort, with no logged
  prediction, is the animal leaving fixation early. Such trials are excluded.
- The published alignment is itself automatic (intensity-based, rigid), with a
  manual correction only when it fails. The corrections are not released. The
  shifts found between reused sessions are small: under 2 pixels for the
  two-target sessions checked.

- The spec's "last 3 sessions per monkey" split leaves no two-target saccade
  session to test on. A split by session group is the default; see
  PREREGISTRATION.md, open decision 1.
- The 2025 release contains 10 of the same recordings as the 2023 one. Sessions
  that share a day with a validation or held-out session are kept out of pretraining.
- The published manual alignment transforms are not in the release, so that
  baseline uses an automatic registration as a stand-in.

Not verified:

- Why S1 and S2 differ from the logged predictions (above).
- The project record's trial counts. They are 0 to 54 higher than the number of
  completed trials found here, and the rule behind them is not documented.
- The variable layout of the 2025 release. Its converter guesses the image stack
  and converts unlabelled frames only.
- The class-wise PCA option number for number. It is rebuilt from the method's
  description because the authors' version is compiled; on real sessions it and
  plain PCA agree with the logged predictions about equally.
- Any network on real data. The masked autoencoder, registration network and
  classifier have only been run on synthetic sessions, and the defaults in
  `configs/default.yaml` are starting points to tune on validation sessions.
- The human dataset check is not implemented.

## Repository layout

```
configs/               one YAML per experiment, all extending default.yaml
scripts/               download_data.py, convert_mat.py, make_splits.py, make_synthetic.py
splits/                committed session manifests (metadata only)
src/fus_xsession/
  data/                loaders, trial segmentation, clip sampling, rigid transforms, synthetic data
  baseline/            PCA + LDA, online replay, classical registration, reproduction table
  models/              masked autoencoder, registration network, classifier
  pretrain.py          self-supervised training
  calibrate.py         calibration sweeps
  eval/                metrics, significance tests, sweep runner, held-out guard
  analysis/            decoding onset, attribution maps
  figures.py           every figure, from results/*.csv
tests/                 split logic, baseline decoder, metrics, models, end-to-end
notebooks/             figure generation only
paper/                 write-up outline
results/               small CSVs of final metrics, and figures built from them
```

Every run writes its seed, full config and git commit to `runs/<kind>/<name>/`.
Attribution maps are derived from the images, so they are saved under `runs/` and
not committed; `make figures` covers everything that can be rebuilt from CSVs.

## Data and licences

No imaging data, raw or derived, is in this repository.

| Dataset | Licence | Use here |
| --- | --- | --- |
| [Closed-loop BMI, 2023](https://data.caltech.edu/records/pa710-cdn95) | CC BY-NC 4.0 | Main training and test data |
| [LIP saccade mapping, 2025](https://data.caltech.edu/records/p5jan-02r60) | CC0 1.0 | Extra unlabelled images |
| [Human cranial window, 2024](https://data.caltech.edu/records/f3y3k-em558) | CC BY-NC 4.0 | Optional, not implemented |

Session metadata in `splits/` comes from the datasets' project records. The
decoder and preprocessing follow Griggs, Norman et al., *Decoding motor plans
using a closed-loop ultrasonic brain-machine interface*, Nature Neuroscience
2023, and its [analysis code](https://github.com/wsgriggs2/rt_fUS_BMI) (GPL-3.0),
which was read for the data layout and method details; no code was copied.

Code in this repository is under the MIT licence.
