"""Tests for ONNX export and dynamic INT8 quantization."""

import torch
import pytest

from src.models import HierarchicalMoE, TaxonomyTree
from src.export.onnx_export import export_module, export_moe
from src.export.quantize import TFLiteINT8Converter, quantize_dynamic_int8


RECORDS = [
    ("Coleoptera", "Carabidae", "Carabus", "Carabus auratus"),
    ("Coleoptera", "Carabidae", "Carabus", "Carabus insulicola"),
    ("Lepidoptera", "Nymphalidae", "Vanessa", "Vanessa atalanta"),
    ("Lepidoptera", "Nymphalidae", "Vanessa", "Vanessa cardui"),
]


@pytest.fixture(scope="module")
def model():
    tree = TaxonomyTree(RECORDS)
    return HierarchicalMoE(tree, backbone_name="mnv4_small", width_mult=0.25)


def test_export_moe_writes_five_modules(tmp_path, model):
    pytest.importorskip("onnx")
    paths = export_moe(model, tmp_path, image_size=224)
    assert set(paths) == {"trunk", "head_order", "head_family", "head_genus", "head_species"}
    for p in paths.values():
        assert p.exists() and p.stat().st_size > 1000
    manifest = (tmp_path / "manifest.json").read_text()
    assert '"ranges"' in manifest and '"labels"' in manifest


def test_onnx_graph_loads_and_runs(tmp_path, model):
    pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    paths = export_moe(model, tmp_path, image_size=224)

    trunk = ort.InferenceSession(str(paths["trunk"]), providers=["CPUExecutionProvider"])
    x = torch.randn(1, 3, 224, 224).numpy()
    feats = trunk.run(None, {"image": x})[0]
    assert feats.shape == (1, model.heads.feature_dim)

    head = ort.InferenceSession(str(paths["head_order"]), providers=["CPUExecutionProvider"])
    logits = head.run(None, {"features": feats})[0]
    assert logits.shape == (1, model.n_orders)


def test_dynamic_int8_quantizes_linear_heads(model):
    pytest.importorskip("torchao")
    head = model.heads.species
    q = quantize_dynamic_int8(head)
    out = q(torch.randn(1, model.heads.feature_dim))
    assert out.shape == (1, model.n_species)
    assert any(
        isinstance(m, torch.nn.Linear)
        and type(m.weight).__module__.startswith("torchao")
        for m in q.modules()
    ), "no module was actually quantized"
    # The input module must not be mutated.
    assert not type(head.weight).__module__.startswith("torchao")


def test_dynamic_int8_quantizes_nested_linears():
    pytest.importorskip("torchao")
    module = torch.nn.Sequential(
        torch.nn.Linear(8, 4), torch.nn.ReLU(), torch.nn.Linear(4, 2)
    )
    q = quantize_dynamic_int8(module)
    assert q(torch.randn(2, 8)).shape == (2, 2)
    quantized = [
        m for m in q.modules()
        if isinstance(m, torch.nn.Linear)
        and type(m.weight).__module__.startswith("torchao")
    ]
    assert len(quantized) == 2


def test_dynamic_int8_rejects_conv_trunk(model):
    with pytest.raises(ValueError, match="convolutional trunks"):
        quantize_dynamic_int8(model.trunk)


def test_tflite_command_never_uses_nuo_for_quantization(tmp_path, monkeypatch):
    import src.export.quantize as quantize

    conv = TFLiteINT8Converter()
    monkeypatch.setattr(quantize, "_is_qdq_model", lambda path: True)

    # Already-QDQ input: onnx2tf preserves it; no -oiqt and no -nuo.
    qdq_cmd = conv._build_command(
        tmp_path / "trunk_int8.onnx", tmp_path / "out", int8=True,
        calibration_dir=None,
    )
    assert "-oiqt" not in qdq_cmd and "-nuo" not in qdq_cmd

    # Float conversion: no quantization flags at all.
    float_cmd = conv._build_command(
        tmp_path / "trunk.onnx", tmp_path / "out", int8=False,
        calibration_dir=None,
    )
    assert "-oiqt" not in float_cmd and "-nuo" not in float_cmd


def test_tflite_command_adds_integer_quantization_with_calibration(
    tmp_path, monkeypatch
):
    import src.export.quantize as quantize

    calib = tmp_path / "calib"
    calib.mkdir()
    (calib / "a.npy").write_bytes(b"x")
    monkeypatch.setattr(quantize, "_onnx_input_name", lambda path: "image")

    cmd = TFLiteINT8Converter()._build_command(
        tmp_path / "trunk.onnx", tmp_path / "out", int8=True,
        calibration_dir=calib,
    )
    assert "-oiqt" in cmd and "-nuo" not in cmd
    i = cmd.index("-cind")
    assert cmd[i + 1] == "image" and cmd[i + 2].endswith("a.npy")


def test_tflite_int8_without_qdq_or_calibration_raises(tmp_path, monkeypatch):
    import src.export.quantize as quantize

    monkeypatch.setattr(quantize, "_is_qdq_model", lambda path: False)
    with pytest.raises(ValueError, match="QDQ"):
        TFLiteINT8Converter()._build_command(
            tmp_path / "trunk.onnx", tmp_path / "out", int8=True,
            calibration_dir=None,
        )


def test_export_module_restores_training_mode(tmp_path):
    pytest.importorskip("onnx")
    module = torch.nn.Sequential(torch.nn.Linear(4, 2))
    module.train()
    export_module(module, tmp_path / "module.onnx", (4,))
    assert module.training


def test_head_export_is_features_to_logits(tmp_path, model):
    """A head must take (1, D) features and emit its global label logits."""
    pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    paths = export_moe(model, tmp_path, image_size=224)
    head = ort.InferenceSession(
        str(paths["head_species"]), providers=["CPUExecutionProvider"]
    )
    assert head.get_inputs()[0].shape == [1, model.heads.feature_dim]
    logits = head.run(
        None, {"features": torch.randn(1, model.heads.feature_dim).numpy()}
    )[0]
    assert logits.shape == (1, model.n_species)


def test_manifest_carries_preprocessing_routing_and_layout(tmp_path, model):
    import json

    pytest.importorskip("onnx")
    export_moe(model, tmp_path, image_size=224)
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["schema_version"] == 2
    assert manifest["preprocessing"]["input_range"] == [0.0, 1.0]
    assert manifest["preprocessing"]["mean"] is not None
    assert manifest["routing"]["beam_width"] >= 1
    assert set(manifest["routing"]["temperatures"]) == {
        "order", "family", "genus", "species"
    }
    assert manifest["head_layout"]["species"]["num_classes"] == model.n_species
    assert len(manifest["taxonomy_hash"]) == 64


def test_head_matrices_include_projection_when_head_dim_is_set(tmp_path):
    import numpy as np

    from src.export import export_head_matrices

    tree = TaxonomyTree(RECORDS)
    m = HierarchicalMoE(
        tree, backbone_name="mnv4_small", width_mult=0.25, head_dim=8
    )
    paths = export_head_matrices(m, tmp_path)
    assert set(paths) == {"order", "family", "genus", "species"}
    arrays = np.load(paths["species"])
    assert arrays["weight"].shape == (m.n_species, 8)
    assert arrays["projection_weight"].shape == (8, m.heads.feature_dim)
