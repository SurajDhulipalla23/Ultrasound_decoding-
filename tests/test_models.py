from __future__ import annotations

import numpy as np
import pytest
import torch

from fus_xsession.data.transforms import invert, random_params, warp
from fus_xsession.eval import deep
from fus_xsession.models.classifier import DirectionHead
from fus_xsession.models.mae import MAE, Encoder, load_encoder, save_encoder
from fus_xsession.models.regnet import RegNet, load_regnet, ncc_loss, save_regnet


def _encoder(session_token=False):
    return Encoder((16, 24), patch=8, dim=32, depth=1, heads=2, session_token=session_token)


@pytest.mark.parametrize("n_frames", [1, 3, 5])
def test_encoder_accepts_clips_of_different_length(n_frames):
    tokens, ctx = _encoder()(torch.randn(2, n_frames, 16, 24))
    assert tokens.shape == (2, n_frames * 6, 32) and ctx is None


def test_session_token_encoder_needs_and_uses_the_map():
    enc = _encoder(session_token=True)
    clip, vmap = torch.randn(2, 3, 16, 24), torch.randn(2, 16, 24)
    tokens, ctx = enc(clip, vmap)
    assert tokens.shape == (2, 18, 32) and ctx.shape == (2, 6, 32)
    assert not torch.allclose(tokens, enc(clip, vmap + 1)[0])
    with pytest.raises(ValueError):
        enc(clip)


def test_patchify_round_trip_and_mask_ratio():
    mae = MAE(_encoder(), dec_dim=32, dec_depth=1)
    clip = torch.randn(2, 3, 16, 24)
    assert torch.allclose(mae.unpatchify(mae.patchify(clip), 3), clip)
    loss, pred, mask = mae(clip, mask_ratio=0.75)
    assert pred.shape == (2, 18, 64) and loss.ndim == 0
    assert torch.all(mask.sum(dim=1) == 18 - round(18 * 0.25))


def test_mae_loss_goes_down_on_a_fixed_batch():
    torch.manual_seed(0)
    mae = MAE(_encoder(), dec_dim=32, dec_depth=1)
    opt = torch.optim.AdamW(mae.parameters(), lr=3e-3)
    # One smooth pattern in every clip, so hidden patches are fully predictable
    # (white noise would not be: its best reconstruction is the mean).
    coarse = torch.randn(1, 1, 2, 3).expand(8, 3, 2, 3)
    clip = torch.nn.functional.interpolate(coarse, size=(16, 24), mode="bilinear")
    losses = []
    for _ in range(80):
        loss, _, _ = mae(clip, mask_ratio=0.5)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert np.mean(losses[-5:]) < 0.5 * np.mean(losses[:5])


def test_encoder_checkpoint_round_trip(tmp_path):
    enc = _encoder(session_token=True).eval()
    save_encoder(enc, tmp_path / "enc.pt", {"crop": [16, 24]})
    loaded, extra = load_encoder(tmp_path / "enc.pt")
    clip, vmap = torch.randn(1, 3, 16, 24), torch.randn(1, 16, 24)
    assert extra["crop"] == [16, 24] and loaded.session_token
    assert torch.allclose(enc(clip, vmap)[0], loaded.eval()(clip, vmap)[0], atol=1e-6)


def test_regnet_starts_at_identity_and_stays_in_range(tmp_path):
    net = RegNet(max_shift_px=6, max_rot_deg=5, width=16)
    a, b = torch.randn(3, 32, 48), torch.randn(3, 32, 48)
    assert torch.all(net(a, b) == 0)  # zero-initialised output layer
    torch.nn.init.normal_(net.head[-1].weight, std=5.0)
    out = net(a, b)
    assert out[:, :2].abs().max() <= 6 and out[:, 2].abs().max() <= np.deg2rad(5)
    assert net.register(a, b, n_iter=2).shape == (3, 3)
    save_regnet(net, tmp_path / "reg.pt")
    assert torch.allclose(load_regnet(tmp_path / "reg.pt")(a, b), net.eval()(a, b), atol=1e-6)


def test_ncc_loss_is_zero_for_identical_images_and_lower_when_aligned():
    img = torch.randn(2, 20, 30)
    valid = torch.ones(2, 20, 30, dtype=torch.bool)
    assert torch.allclose(ncc_loss(img, img, valid), torch.zeros(2), atol=1e-5)
    smooth = torch.nn.functional.avg_pool2d(torch.randn(1, 1, 40, 60), 5, 1, 2)
    p = random_params(1, 4, 3, torch.Generator().manual_seed(0))
    moved = warp(smooth, p[0])
    undone = warp(moved, invert(p)[0])
    ok = torch.ones(1, 40, 60, dtype=torch.bool)
    assert ncc_loss(undone[:, 0], smooth[:, 0], ok) < ncc_loss(moved[:, 0], smooth[:, 0], ok)


@pytest.mark.parametrize("n_targets,labels", [(2, [1, 2, 2, 1]), (8, [1, 3, 6, 9])])
def test_direction_head_maps_raw_labels(n_targets, labels):
    head = DirectionHead(32, n_targets)
    tokens, y = torch.randn(4, 18, 32), torch.tensor(labels)
    assert head.loss(tokens, y).ndim == 0
    pred = head.predict(tokens)
    assert pred.shape == (4,) and pred.min() >= 1 and pred.max() <= (2 if n_targets == 2 else 9)
    if n_targets == 8:
        h, v = head.targets(torch.tensor([1, 3, 6, 9]))
        assert h.tolist() == [0, 2, 2, 2] and v.tolist() == [0, 0, 1, 2]


def test_head_learns_and_calibration_adapts_to_a_shifted_session():
    hc = {"kind": "attn", "epochs": 40, "batch_size": 32, "lr": 3e-3, "weight_decay": 0.0,
          "calib_steps": 60, "calib_lr": 3e-3, "calib_weight": 4.0}
    gen = torch.Generator().manual_seed(0)
    y = np.tile([1, 2], 60)
    sign = torch.from_numpy(np.where(y == 1, 1.0, -1.0)).float()[:, None]
    src = torch.randn(120, 6, 16, generator=gen)
    src[:, 0] += 2 * sign          # old session: direction lives in token 0
    new = torch.randn(120, 6, 16, generator=gen)
    new[:, 0] -= 2 * sign          # new session: same token, opposite sign
    head = deep.train_head(src, y, 2, hc, seed=0, device="cpu")
    assert np.mean(deep.predict(head, src, "cpu") == y) > 0.9
    before = np.mean(deep.predict(head, new[40:], "cpu") == y[40:])
    tuned = deep.calibrate_head(head, src[:0], y[:0], new[:40], y[:40], hc, 0, "cpu")
    after = np.mean(deep.predict(tuned, new[40:], "cpu") == y[40:])
    assert before < 0.3 and after > 0.8
    # No calibration trials: the classifier comes back untouched.
    assert deep.calibrate_head(head, src, y, new[:0], y[:0], hc, 0, "cpu") is head
