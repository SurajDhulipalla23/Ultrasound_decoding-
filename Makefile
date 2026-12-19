PY ?= python
EVAL = $(PY) -m fus_xsession.calibrate --config configs/eval.yaml
RAW_BMI = data/raw/bmi2023
ENC = runs/pretrain

.PHONY: help install data splits data-lip baseline pretrain ablation-encoders eval ablations heldout \
        analysis figures smoke test lint clean-smoke

help:
	@echo "make install    editable install with dev tools"
	@echo "make data       download (34 GB), convert and split the 2023 dataset"
	@echo "make baseline   step 1: reproduce the published linear decoder"
	@echo "make pretrain   steps 2-3: registration network and masked autoencoders"
	@echo "make eval       step 4: calibration sweep, all conditions, validation sessions"
	@echo "make ablations  ablation encoders and their sweeps, validation sessions"
	@echo "make heldout    final test; refused until PREREGISTRATION.md is frozen"
	@echo "make analysis   decoding-onset curves"
	@echo "make figures    regenerate every figure from results/*.csv"
	@echo "make smoke      whole pipeline on tiny synthetic data (about a minute)"
	@echo "make test | make lint"

install:
	$(PY) -m pip install -e ".[dev]"

# -- data ---------------------------------------------------------------------------------
# The split manifests in splits/ are committed; `make splits` rebuilds them from the records.
# Streams each file out of the remote archive and checks its CRC; safe to rerun.
data:
	$(PY) scripts/download_data.py --dataset bmi2023 --yes
	$(PY) scripts/convert_mat.py --dataset bmi2023

splits:
	$(PY) scripts/download_data.py --dataset bmi2023 --metadata-only
	$(PY) scripts/download_data.py --dataset lip2025 --metadata-only
	$(PY) scripts/make_splits.py \
		--record "$$(find $(RAW_BMI) -name project_record.json | head -1)" \
		--lip-record "$$(find data/raw/lip2025 -name ProjectRecord_paper.json | head -1)"

data-lip:
	$(PY) scripts/download_data.py --dataset lip2025 --yes
	$(PY) scripts/convert_mat.py --dataset lip2025

# -- experiments --------------------------------------------------------------------------
baseline:
	$(PY) -m fus_xsession.baseline.reproduce --config configs/baseline.yaml

pretrain:
	$(PY) -m fus_xsession.pretrain regnet --config configs/regnet.yaml
	$(PY) -m fus_xsession.pretrain mae --config configs/pretrain.yaml
	$(PY) -m fus_xsession.pretrain mae --config configs/pretrain_token.yaml
	$(PY) -m fus_xsession.pretrain mae --config configs/pretrain_monkeyL.yaml
	$(PY) -m fus_xsession.pretrain mae --config configs/pretrain_monkeyP.yaml

eval:
	$(EVAL) --condition all --split val

ablation-encoders:
	$(PY) -m fus_xsession.pretrain mae --config configs/pretrain_noaug.yaml
	$(PY) -m fus_xsession.pretrain mae --config configs/pretrain_frac25.yaml
	$(PY) -m fus_xsession.pretrain mae --config configs/pretrain_frac50.yaml

SPLIT ?= val
ablations: ablation-encoders
	$(EVAL) --condition deep_pretrained --split $(SPLIT) --variant no-augmentation --encoder $(ENC)/pretrain_noaug/encoder.pt
	$(EVAL) --condition deep_pretrained --split $(SPLIT) --variant data-25pct --encoder $(ENC)/pretrain_frac25/encoder.pt
	$(EVAL) --condition deep_pretrained --split $(SPLIT) --variant data-50pct --encoder $(ENC)/pretrain_frac50/encoder.pt
	$(PY) -m fus_xsession.calibrate --config configs/eval_frames1.yaml --condition deep_pretrained --split $(SPLIT) --variant 1-image
	$(PY) -m fus_xsession.calibrate --config configs/eval_frames5.yaml --condition deep_pretrained --split $(SPLIT) --variant 5-images
	@echo "With the 2025 release converted (make data-lip), also run:"
	@echo "  $(PY) -m fus_xsession.pretrain mae --config configs/pretrain_plus_lip.yaml"
	@echo "  $(EVAL) --condition deep_pretrained --split $(SPLIT) --variant data-plus-2025 --encoder $(ENC)/pretrain_plus_lip/encoder.pt"

heldout:
	$(EVAL) --condition all --split heldout
	$(PY) -m fus_xsession.baseline.reproduce --config configs/baseline.yaml --include-heldout

analysis:
	$(PY) -m fus_xsession.analysis.onset --config configs/baseline.yaml

figures:
	$(PY) -m fus_xsession.figures --results results

# -- checks -------------------------------------------------------------------------------
SMOKE = --config configs/smoke.yaml
smoke:
	$(PY) scripts/make_synthetic.py
	$(PY) -m fus_xsession.baseline.reproduce $(SMOKE)
	$(PY) -m fus_xsession.pretrain regnet $(SMOKE)
	$(PY) -m fus_xsession.pretrain mae $(SMOKE)
	$(PY) -m fus_xsession.pretrain mae $(SMOKE) --name smoke_token --set model.session_token=true
	$(PY) -m fus_xsession.pretrain mae $(SMOKE) --name smoke_L --set "pretrain.monkeys=[L]"
	$(PY) -m fus_xsession.pretrain mae $(SMOKE) --name smoke_P --set "pretrain.monkeys=[P]"
	$(PY) -m fus_xsession.calibrate $(SMOKE) --condition all --split val
	$(PY) -m fus_xsession.analysis.onset $(SMOKE) --offsets -2 9
	$(PY) -m fus_xsession.figures --results runs/smoke/results

test:
	$(PY) -m pytest

lint:
	$(PY) -m ruff check .

clean-smoke:
	rm -rf runs/smoke
