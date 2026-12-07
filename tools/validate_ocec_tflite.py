#!/usr/bin/env python3
"""Convert OCEC-S ONNX to TFLite and verify numerical parity.

This script is CI-only. ONNX Runtime and onnx2tf are not Android dependencies.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from ai_edge_litert.interpreter import Interpreter


def concrete_shape(value_info) -> tuple[int, ...]:
    dims = value_info.type.tensor_type.shape.dim
    return tuple(int(dim.dim_value) if dim.dim_value > 0 else 1 for dim in dims)


def make_test_inputs(shape: tuple[int, ...]) -> list[np.ndarray]:
    rng = np.random.default_rng(20261207)
    return [
        np.zeros(shape, dtype=np.float32),
        np.ones(shape, dtype=np.float32),
        rng.uniform(0.0, 1.0, size=shape).astype(np.float32),
        rng.uniform(0.0, 1.0, size=shape).astype(np.float32),
        rng.normal(0.5, 0.25, size=shape).astype(np.float32),
        *[
            rng.uniform(0.0, 1.0, size=shape).astype(np.float32)
            for _ in range(26)
        ],
    ]


def adapt_layout(value: np.ndarray, onnx_shape: tuple[int, ...], tflite_shape: tuple[int, ...]) -> np.ndarray:
    if tuple(value.shape) == tflite_shape:
        return value
    if len(onnx_shape) == 4 and onnx_shape[1] == 3:
        nhwc = np.transpose(value, (0, 2, 3, 1))
        if tuple(nhwc.shape) == tflite_shape:
            return np.ascontiguousarray(nhwc)
    if len(onnx_shape) == 4 and onnx_shape[-1] == 3:
        nchw = np.transpose(value, (0, 3, 1, 2))
        if tuple(nchw.shape) == tflite_shape:
            return np.ascontiguousarray(nchw)
    raise RuntimeError(
        f"Cannot map ONNX input shape {onnx_shape} to TFLite input shape {tflite_shape}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx", required=True, type=Path)
    parser.add_argument("--tflite", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()

    if not args.onnx.is_file() or not args.tflite.is_file():
        raise FileNotFoundError("Both ONNX and TFLite model files must exist.")

    model = onnx.load(str(args.onnx))
    initializer_names = {item.name for item in model.graph.initializer}
    inputs = [item for item in model.graph.input if item.name not in initializer_names]
    if len(inputs) != 1:
        raise RuntimeError(f"Expected one ONNX input, found {len(inputs)}.")
    onnx_input = inputs[0]
    onnx_shape = concrete_shape(onnx_input)
    if len(onnx_shape) != 4:
        raise RuntimeError(f"Expected a rank-4 image input, got {onnx_shape}.")
    if onnx_shape[1] == 3:
        height, width = onnx_shape[2], onnx_shape[3]
    elif onnx_shape[-1] == 3:
        height, width = onnx_shape[1], onnx_shape[2]
    else:
        raise RuntimeError(f"Could not identify RGB channel axis in {onnx_shape}.")

    session = ort.InferenceSession(
        str(args.onnx),
        providers=["CPUExecutionProvider"],
    )
    interpreter = Interpreter(model_path=str(args.tflite), num_threads=1)
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    if len(input_details) != 1 or len(output_details) != 1:
        raise RuntimeError(
            f"Expected one TFLite input/output, got {len(input_details)}/{len(output_details)}."
        )
    input_detail = input_details[0]
    output_detail = output_details[0]
    if input_detail["dtype"] != np.float32:
        raise RuntimeError(f"Expected float32 TFLite input, got {input_detail['dtype']}.")
    tflite_shape = tuple(int(v) for v in input_detail["shape"])
    if tflite_shape[0] != 1:
        raise RuntimeError(f"Expected TFLite batch size 1, got {tflite_shape}.")

    max_abs_error = 0.0
    total_abs_error = 0.0
    total_values = 0
    output_min = float("inf")
    output_max = float("-inf")
    test_inputs = make_test_inputs(onnx_shape)
    for index, onnx_input_value in enumerate(test_inputs):
        expected = session.run(None, {onnx_input.name: onnx_input_value})
        if len(expected) != 1:
            raise RuntimeError(f"Expected one ONNX output, found {len(expected)}.")
        tflite_input_value = adapt_layout(onnx_input_value, onnx_shape, tflite_shape)
        interpreter.set_tensor(input_detail["index"], tflite_input_value)
        interpreter.invoke()
        actual = interpreter.get_tensor(output_detail["index"])
        expected_flat = np.asarray(expected[0], dtype=np.float32).reshape(-1)
        actual_flat = np.asarray(actual, dtype=np.float32).reshape(-1)
        if expected_flat.shape != actual_flat.shape:
            raise RuntimeError(
                f"Output shape mismatch on test {index}: ONNX {expected[0].shape}, "
                f"TFLite {actual.shape}."
            )
        if not np.isfinite(expected_flat).all() or not np.isfinite(actual_flat).all():
            raise RuntimeError(f"Non-finite model output on test {index}.")
        delta = np.abs(expected_flat - actual_flat)
        case_max = float(delta.max(initial=0.0))
        max_abs_error = max(max_abs_error, case_max)
        total_abs_error += float(delta.sum())
        total_values += int(delta.size)
        output_min = min(output_min, float(actual_flat.min(initial=0.0)))
        output_max = max(output_max, float(actual_flat.max(initial=0.0)))
        if not np.allclose(expected_flat, actual_flat, atol=1e-4, rtol=1e-3):
            raise RuntimeError(
                f"ONNX/TFLite mismatch on test {index}: max_abs_error={case_max:.8g}"
            )

    mean_abs_error = total_abs_error / max(total_values, 1)
    report = {
        "model": "PINTO0309/OCEC ocec_s.onnx",
        "onnx_bytes": args.onnx.stat().st_size,
        "tflite_bytes": args.tflite.stat().st_size,
        "onnx_input_name": onnx_input.name,
        "onnx_input_shape": list(onnx_shape),
        "tflite_input_shape": list(tflite_shape),
        "onnx_output_shape": list(expected[0].shape),
        "tflite_output_shape": list(actual.shape),
        "test_cases": len(test_inputs),
        "max_absolute_error": max_abs_error,
        "mean_absolute_error": mean_abs_error,
        "tflite_output_min": output_min,
        "tflite_output_max": output_max,
        "tolerance": {"atol": 1e-4, "rtol": 1e-3},
        "parity_passed": True,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
