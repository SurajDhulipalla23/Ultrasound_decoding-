# fus-xsession

Alignment-free cross-session decoding for functional ultrasound.

**Question.** Functional ultrasound can read which way an animal is about to move,
but the probe lands in a slightly different place each day, so a decoder needs
either a long warm-up or a person to line up the images by hand. Can a model that
learns the alignment itself get going on a new day with as few warm-up trials as
the published hand-aligned method, and end up as accurate?

**Status: code complete, no results yet.** The whole pipeline runs and is tested
on synthetic data. The real recordings have not been downloaded, so there is no
headline figure and no number to report. When there is one it goes here, with a
one-sentence claim. See [what is verified](#what-is-and-is-not-verified).

The full plan is in [SPEC.md](SPEC.md). Pass marks, splits and metrics are in
[PREREGISTRATION.md](PREREGISTRATION.md), which still has open decisions.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
make install
make test        # unit and end-to-end tests on synthetic sessions, about 15 seconds
make smoke       # the whole pipeline end to end on tiny synthetic data
```

With the data (34 GB download, about 70 GB free disk needed while unpacking):

```bash
make data        # download, verify checksum, convert MATLAB files
make baseline    # step 1: reproduce the published linear decoder
make pretrain    # steps 2-3: registration network and masked autoencoders
make eval        # step 4: every condition, validation sessions
make ablations
make figures     # regenerate every figure from results/*.csv
```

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

## What is and is not verified

Verified by reading the dataset records and archive indexes (no image data downloaded):

- Archive names, sizes and checksums for all three datasets.
- The 2023 release is 24 files `rt_fUS_data_S<n>_R1.mat` plus `project_record.json`
  and a PDF describing the variables. Session counts: 11 for monkey L, 13 for P.
- Per-session task, target count, imaging plane, date and trial count, which is
  what the committed split manifests are built from.
- Task-state codes, the 3x3 target grid, the 60-frame z-score buffer, the disk
  filter and the significance tests, from the authors' published MATLAB code.

Found along the way, and handled:

- The spec's "last 3 sessions per monkey" split leaves no two-target saccade
  session to test on. A split by session group is the default; see
  PREREGISTRATION.md, open decision 1.
- The 2025 release contains 10 of the same recordings as the 2023 one. Sessions
  that share a day with a validation or held-out session are kept out of pretraining.
- The published manual alignment transforms are not in the release, so that
  baseline uses an automatic registration as a stand-in.

Not verified, because it needs the image files:

- That the MATLAB reader handles the real files. Both formats (older binary and
  v7.3/HDF5) are tested against files written to the documented layout, not the
  real ones. Run `python scripts/convert_mat.py --inspect <file>` on the first
  download, then check `data/processed/bmi2023/conversion_report.json`: trial
  counts should be close to the project record, and
  `online_minus_anchor_frames` should be tight around zero.
- Image size, which sets the encoder's input size.
- The variable layout of the 2025 release. Its converter guesses the image stack
  and converts unlabelled frames only.
- The class-wise PCA option, rebuilt from the method's description because the
  authors' version is compiled.
- Any model hyperparameter. Defaults in `configs/default.yaml` are starting points
  to tune on validation sessions.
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
