"""INT8 quantization and TFLite conversion (section 5 of the plan).

Two PTQ paths:
- PyTorch dynamic INT8 (fast, weight-only, Linear layers only — use it on the
  cascade heads, not the convolutional trunk).
- ONNX Runtime static INT8 with a calibration set (full PTQ, activation +
  weight), which is the path that maps onto NNAPI/Hexagon DSP on-device.

``TFLiteINT8Converter`` turns a quantized ONNX graph into a ``.tflite`` file
with onnx2tf. For INT8 it either preserves an already-QDQ graph or passes
calibration ``.npy`` files with ``-cind`` + ``-oiqt``; it never uses ``-nuo``
(that flag means "do not run onnxsim", not "keep float").
"""

from __future__ import annotations

import copy
import shutil
import subprocess
from pathlib import Path

import torch
import torch.nn as nn


def quantize_dynamic_int8(module: nn.Module) -> nn.Module:
    """PyTorch dynamic (weight-only) INT8 quantization of Linear layers.

    PyTorch's dynamic quantization only supports Linear/LSTM-style modules, so
    a convolutional trunk cannot be quantized this way. The cascade heads are
    Linear and can be quantized; for the trunk use ``quantize_static_int8``.
    Raises ``ValueError`` instead of silently returning an unchanged module.
    """
    module = copy.deepcopy(module).eval().cpu()
    if not any(isinstance(m, nn.Linear) for m in module.modules()):
        raise ValueError(
            "quantize_dynamic_int8 only supports modules containing nn.Linear "
            "layers; use quantize_static_int8 for convolutional trunks"
        )
    # quantize_dynamic swaps child modules; a bare Linear at the root would be
    # returned unchanged. Wrap it, then unwrap the quantized result.
    wrapped = isinstance(module, nn.Linear)
    container = nn.Sequential(module) if wrapped else module
    quantized = torch.ao.quantization.quantize_dynamic(
        container, {nn.Linear}, dtype=torch.qint8
    )
    return quantized[0] if wrapped else quantized


def _load_onnx(path: str | Path):
    try:
        import onnx
    except ImportError as e:  # pragma: no cover - optional dependency
        raise ImportError(
            "Inspecting an ONNX graph requires 'onnx': pip install onnx"
        ) from e
    return onnx.load(str(path))


def _onnx_input_name(path: str | Path) -> str:
    return _load_onnx(path).graph.input[0].name


def _is_qdq_model(path: str | Path) -> bool:
    """True when the graph already carries INT8 QDQ/QLinear nodes."""
    model = _load_onnx(path)
    return any(
        node.op_type in {"QuantizeLinear", "QLinearConv", "QLinearMatMul"}
        for node in model.graph.node
    )


def quantize_static_int8(
    onnx_path: str | Path,
    out_path: str | Path,
    calibration_images: torch.Tensor,
) -> Path:
    """ONNX Runtime static INT8 PTQ with a calibration image tensor.

    Args:
        onnx_path: source FP32 ``.onnx``.
        out_path: destination ``.onnx``.
        calibration_images: (N, 3, H, W) tensor of representative images.
    """
    try:
        from onnxruntime.quantization import (
            CalibrationDataReader,
            QuantFormat,
            QuantType,
            quantize_static,
        )
        import numpy as np
    except ImportError as e:  # pragma: no cover - optional dependency
        raise ImportError(
            "Static INT8 PTQ requires 'onnxruntime' and 'onnx': "
            "pip install onnx onnxruntime"
        ) from e

    import onnx

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Discover the graph input name.
    model = onnx.load(str(onnx_path))
    input_name = model.graph.input[0].name

    class _Reader(CalibrationDataReader):
        def __init__(self):
            self._i = 0
            self._imgs = calibration_images.detach().cpu()

        def get_next(self):
            if self._i >= len(self._imgs):
                return None
            batch = self._imgs[self._i : self._i + 1].numpy().astype(np.float32)
            self._i += 1
            return {input_name: batch}

    quantize_static(
        model_input=str(onnx_path),
        model_output=str(out_path),
        calibration_data_reader=_Reader(),
        quant_format=QuantFormat.QDQ,
        per_channel=True,
        weight_type=QuantType.QInt8,
        activation_type=QuantType.QUInt8,
    )
    return out_path


class TFLiteINT8Converter:
    """Convert a (quantized) ONNX graph to ``.tflite``.

    Prefers the ``onnx2tf`` CLI when installed. Otherwise raises with the exact
    install/run command so the notebook can print a actionable fallback rather
    than crashing on a missing native dep.
    """

    def __init__(self, onnx2tf_bin: str = "onnx2tf"):
        self.onnx2tf = onnx2tf_bin

    def available(self) -> bool:
        return shutil.which(self.onnx2tf) is not None

    def _build_command(
        self,
        onnx_path: str | Path,
        out_dir: str | Path,
        int8: bool,
        calibration_dir: str | Path | None,
    ) -> list[str]:
        """Build the onnx2tf command.

        ``-oiqt`` is the integer-quantization switch. It needs calibration
        data via ``-cind`` (one ``.npy`` per input, NHWC float32
        ``[N, H, W, 3]``); without it the input graph must already be QDQ.
        ``-nuo`` means "do not run onnxsim", not "keep float", so it is never
        used for quantization control.
        """
        cmd = [self.onnx2tf, "-i", str(onnx_path), "-o", str(out_dir)]
        if not int8:
            if calibration_dir is not None:
                raise ValueError("calibration_dir requires int8=True")
            return cmd

        if calibration_dir is None:
            if not _is_qdq_model(onnx_path):
                raise ValueError(
                    "int8=True without calibration_dir requires an already "
                    "quantized (QDQ) ONNX graph; run quantize_static_int8 first "
                    "or pass calibration_dir with .npy files"
                )
            return cmd

        calibration_files = sorted(Path(calibration_dir).glob("*.npy"))
        if not calibration_files:
            raise FileNotFoundError(
                f"no .npy calibration files in {calibration_dir}"
            )
        input_name = _onnx_input_name(onnx_path)
        for path in calibration_files:
            cmd += ["-cind", input_name, str(path)]
        cmd.append("-oiqt")
        return cmd

    def convert(
        self,
        onnx_path: str | Path,
        out_dir: str | Path,
        int8: bool = True,
        calibration_dir: str | Path | None = None,
    ) -> Path:
        onnx_path = Path(onnx_path)
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        if not self.available():
            raise RuntimeError(
                "onnx2tf not found. Install with:\n"
                "  pip install onnx2tf\n"
                "(it pins its own onnx/onnxruntime/onnxscript stack; no more\n"
                " tflite-support or tensorflow needed) or run the CLI:\n"
                f"  onnx2tf -i {onnx_path} -o {out_dir} "
                "[-oiqt -cind <input> <calibration.npy>]"
            )
        cmd = self._build_command(onnx_path, out_dir, int8, calibration_dir)
        subprocess.run(cmd, check=True)
        # onnx2tf names the output after the input stem.
        candidate = out_dir / f"{onnx_path.stem}.tflite"
        if candidate.exists():
            return candidate
        found = list(out_dir.glob("*.tflite"))
        if not found:
            raise FileNotFoundError(f"onnx2tf produced no .tflite in {out_dir}")
        return found[0]
