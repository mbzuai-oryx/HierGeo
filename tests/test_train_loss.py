import math

import pytest
import torch
import torch.nn.functional as F

from hiergeo.train import multi_positive_loss, scene_id


def test_scene_id():
    assert scene_id("/x/images_batche_1/00964b34_y1536_x1024.png") == "00964b34"
    assert scene_id("abc_def_y0_x512.jpg") == "abc_def"


def test_multi_positive_targets():
    groups = torch.tensor([0, 0, 1])
    big = 20.0
    # logits that agree with the grouping give a near-zero loss
    good = torch.tensor([[big, big, -big], [big, big, -big], [-big, -big, big]])
    bad = -good
    assert multi_positive_loss(good, groups) < 1e-6
    assert multi_positive_loss(bad, groups) > 10.0
    # sigmoid is the default form
    assert torch.equal(multi_positive_loss(good, groups), multi_positive_loss(good, groups, "sigmoid"))


def test_softmax_single_positive_is_clip_loss():
    # with one positive per row and column the loss is the symmetric InfoNCE of CLIP
    torch.manual_seed(0)
    logits = torch.randn(5, 5)
    groups = torch.arange(5)
    labels = torch.arange(5)
    expected = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))
    assert torch.allclose(multi_positive_loss(logits, groups, "softmax"), expected, atol=1e-6)


def test_softmax_multi_positive():
    groups = torch.tensor([0, 0, 1])
    # uniform logits: every positive has probability 1/3 in its row and in its column
    uniform = torch.zeros(3, 3)
    assert math.isclose(multi_positive_loss(uniform, groups, "softmax").item(), math.log(3), rel_tol=1e-6)
    # reference value: log-likelihood averaged over the positives of each row and column
    torch.manual_seed(1)
    logits = torch.randn(3, 3)
    target = (groups[:, None] == groups[None, :]).float()
    row = -(target * F.log_softmax(logits, dim=1)).sum(1) / target.sum(1)
    col = -(target * F.log_softmax(logits, dim=0)).sum(0) / target.sum(0)
    expected = 0.5 * (row.mean() + col.mean())
    assert torch.allclose(multi_positive_loss(logits, groups, "softmax"), expected, atol=1e-6)
    # logits that agree with the grouping score better than logits that contradict it
    big = 20.0
    good = torch.tensor([[big, big, -big], [big, big, -big], [-big, -big, big]])
    assert multi_positive_loss(good, groups, "softmax") < multi_positive_loss(-good, groups, "softmax")
    # rows and columns with two equally likely positives contribute log(2), the others 0
    assert math.isclose(multi_positive_loss(good, groups, "softmax").item(), 2 * math.log(2) / 3, rel_tol=1e-5)


def test_softmax_gradient_and_unknown_kind():
    logits = torch.randn(4, 4, requires_grad=True)
    multi_positive_loss(logits, torch.tensor([0, 0, 1, 2]), "softmax").backward()
    assert torch.isfinite(logits.grad).all()
    with pytest.raises(ValueError):
        multi_positive_loss(logits.detach(), torch.arange(4), "hinge")
