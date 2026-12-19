from __future__ import annotations

import numpy as np
import torch
from scipy import ndimage

from fus_xsession.baseline.registration import checked, ncc, register_classical
from fus_xsession.data import synthetic
from fus_xsession.data.transforms import compose, invert, random_params, warp, warp_np


def _smooth(seed=0, shape=(40, 56)):
    rng = np.random.default_rng(seed)
    return torch.from_numpy(ndimage.gaussian_filter(rng.random(shape), 3).astype(np.float32))


def test_translation_moves_content_by_tx_ty():
    img = torch.zeros(1, 1, 32, 48)
    img[0, 0, 10, 20] = 1
    out = warp(img, torch.tensor([3.0, -2.0, 0.0]))
    row, col = np.unravel_index(int(out[0, 0].argmax()), (32, 48))
    assert (row, col) == (8, 23)


def test_invert_undoes_a_transform():
    img = _smooth()[None, None]
    p = torch.tensor([[2.5, -1.5, 0.06]])
    back = warp(warp(img, p[0]), invert(p)[0])
    assert (back - img)[0, 0, 8:-8, 8:-8].abs().max() < 0.01 * img.max()


def test_compose_equals_applying_both():
    img = _smooth(1)[None, None]
    first, second = torch.tensor([[2.0, -1.0, 0.04]]), torch.tensor([[-1.0, 3.0, -0.07]])
    two_steps = warp(warp(img, first[0]), second[0])
    one_step = warp(img, compose(first, second)[0])
    assert (two_steps - one_step)[0, 0, 8:-8, 8:-8].abs().max() < 0.01 * img.max()


def test_numpy_wrapper_matches_torch_and_identity_is_free():
    img = _smooth(2)
    p = (1.5, 2.0, -0.03)
    assert np.allclose(warp_np(img.numpy(), p), warp(img[None, None], torch.tensor(p))[0, 0])
    assert np.array_equal(warp_np(img.numpy(), (0, 0, 0)), img.numpy())
    stack = np.stack([img.numpy()] * 3)
    assert warp_np(stack, p).shape == stack.shape


def test_random_params_respect_their_limits():
    p = random_params(500, 6, 4, torch.Generator().manual_seed(0))
    assert p[:, :2].abs().max() <= 6 and p[:, 2].abs().max() <= np.deg2rad(4)


def test_classical_registration_recovers_a_known_shift_and_rotation():
    rng = np.random.default_rng(3)
    fixed = synthetic.make_anatomy(rng, (48, 64))
    true = np.array([4.0, -3.0, np.deg2rad(3.0)])
    moving = warp_np(fixed, true) + rng.normal(0, 0.02, fixed.shape).astype(np.float32)
    found = register_classical(moving, fixed, max_shift_px=8, max_rot_deg=6)
    expected = invert(torch.tensor(true))[None][0].numpy()
    assert np.abs(found[:2] - expected[:2]).max() < 0.6
    assert abs(np.rad2deg(found[2] - expected[2])) < 0.6
    info = checked(moving, fixed, found)
    assert info["accepted"] and info["ncc_after"] > info["ncc_before"] + 0.2


def test_a_bad_alignment_is_rejected():
    rng = np.random.default_rng(4)
    fixed = synthetic.make_anatomy(rng, (48, 64))
    info = checked(fixed, fixed, (6.0, 6.0, 0.1))
    assert not info["accepted"] and info["params"] == [0.0, 0.0, 0.0]
    assert np.isclose(ncc(fixed, fixed), 1.0)


def test_random_params_are_float32_and_within_range():
    params = random_params(200, 6, 4)
    assert params.dtype == torch.float32  # float64 cannot be moved to Apple's GPU backend
    assert params[:, :2].abs().max() <= 6 and params[:, 2].abs().max() <= np.deg2rad(4) + 1e-6
