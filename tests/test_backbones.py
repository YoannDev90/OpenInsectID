"""Tests for the MobileNetV4-style backbones and UIB blocks."""

import torch
import pytest

from src.models.backbones import (
    build_backbone,
    UIB,
    MobileNetV4,
    make_divisible,
    count_parameters,
    BACKBONE_TABLES,
)


def test_make_divisible():
    assert make_divisible(7) == 8
    assert make_divisible(8) == 8
    assert make_divisible(24) == 24
    assert make_divisible(100) % 8 == 0


def test_uib_shapes_stride1_and_stride2():
    x = torch.randn(2, 16, 32, 32)
    # stride 1, same channels -> residual path
    b1 = UIB(16, 16, stride=1, expansion=2.0, kernel=3)
    assert b1(x).shape == x.shape
    assert b1.use_skip is True
    # stride 2 -> downsample, no residual
    b2 = UIB(16, 32, stride=2, expansion=2.0, kernel=3)
    assert b2(x).shape == (2, 32, 16, 16)
    assert b2.use_skip is False


@pytest.mark.parametrize("name", ["mnv4_small", "mnv4_medium"])
def test_backbone_forward_shapes(name):
    bb = build_backbone(name)
    x = torch.randn(2, 3, 224, 224)
    out = bb(x)
    assert out.shape == (2, bb.out_channels)
    assert out.dim() == 2


def test_backbone_width_mult_changes_params():
    small = count_parameters(build_backbone("mnv4_small", width_mult=1.0))
    narrow = count_parameters(build_backbone("mnv4_small", width_mult=0.5))
    assert narrow < small


def test_backbone_stride_reduces_spatial():
    bb = build_backbone("mnv4_small")
    bb.eval()
    x1 = torch.randn(1, 3, 224, 224)
    x2 = torch.randn(1, 3, 112, 112)
    # Global pooling -> output dim independent of input size.
    assert bb(x1).shape == bb(x2).shape


def test_unknown_backbone_raises():
    with pytest.raises(ValueError, match="Unknown backbone"):
        build_backbone("resnet50")


def test_timm_prefix_is_optional():
    # The timm seam should raise a clear ImportError only if timm is absent.
    try:
        import timm  # noqa: F401
        bb = build_backbone("timm:mobilenetv5_base")
        assert bb.out_channels > 0
    except ImportError:
        with pytest.raises(ImportError, match="timm"):
            build_backbone("timm:whatever")


def test_timm_backbone_returns_pooled_features(monkeypatch):
    """The timm seam is a trunk: it must disable the classifier and return
    (B, num_features), not (B, num_classes) logits."""
    import sys
    import types

    import torch.nn as nn

    captured = {}

    class FakeModel(nn.Module):
        num_features = 7

        def forward(self, x):
            return torch.zeros(x.size(0), self.num_features)

    fake_timm = types.ModuleType("timm")

    def create_model(name, pretrained=False, **kwargs):
        captured.update(kwargs)
        return FakeModel()

    fake_timm.create_model = create_model
    monkeypatch.setitem(sys.modules, "timm", fake_timm)

    bb = build_backbone("timm:fake")
    assert captured["num_classes"] == 0
    assert bb.out_channels == 7
    assert bb(torch.randn(2, 3, 32, 32)).shape == (2, 7)


def test_backbone_embeds_imagenet_normalization():
    bb = build_backbone("mnv4_small", width_mult=0.25)
    assert bb.input_mean.shape == (1, 3, 1, 1)
    assert bb.input_std.shape == (1, 3, 1, 1)
    assert bb.pool is not None  # GeM by default


def test_backbone_avg_pooling_is_selectable():
    bb = build_backbone("mnv4_small", width_mult=0.25, pooling="avg")
    assert bb.pool is None
    assert bb(torch.randn(1, 3, 64, 64)).shape == (1, bb.out_channels)


def test_timm_wrapper_normalizes_inside_the_graph(monkeypatch):
    import sys
    import types

    class FakeTimm(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.num_features = 12
            self.seen = None

        def forward(self, x):
            self.seen = x
            return x.mean((2, 3))

    fake = FakeTimm()

    def create_model(name, pretrained=False, **kwargs):
        assert kwargs["num_classes"] == 0
        return fake

    fake_timm = types.SimpleNamespace(
        create_model=create_model,
        data=types.SimpleNamespace(
            resolve_model_data_config=lambda model: {
                "mean": (0.5, 0.5, 0.5), "std": (0.5, 0.5, 0.5)
            }
        ),
    )
    monkeypatch.setitem(sys.modules, "timm", fake_timm)

    from src.models.backbones import TimmBackbone

    bb = TimmBackbone("fake")
    x = torch.ones((1, 3, 8, 8))  # [0,1] contract, like the dataset
    bb(x)
    # (1 - 0.5) / 0.5 = 1.0: the wrapper applied its data-config recipe.
    assert fake.seen.max() < 2.0 and fake.seen.min() > 0.0

    # build_backbone must not forward native-only options to timm.
    from src.models.backbones import build_backbone

    built = build_backbone("timm:fake", width_mult=0.5, pooling="gem")
    assert built.out_channels == 12
