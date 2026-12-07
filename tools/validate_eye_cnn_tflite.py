#!/usr/bin/env python3
from __future__ import annotations
import argparse
import numpy as np
import onnxruntime as ort
from ai_edge_litert.interpreter import Interpreter

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx", required=True)
    parser.add_argument("--tflite", required=True)
    args = parser.parse_args()
    session = ort.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])
    interpreter = Interpreter(model_path=args.tflite, num_threads=1)
    interpreter.allocate_tensors()
    inp = interpreter.get_input_details()[0]
    out = interpreter.get_output_details()[0]
    if inp["dtype"] != np.float32 or out["dtype"] != np.float32:
        raise RuntimeError(f"Expected float32 tensors; got {inp['dtype']} -> {out['dtype']}")
    shape = tuple(int(x) for x in inp["shape"])
    if shape not in ((1, 32, 32, 3), (1, 3, 32, 32)):
        raise RuntimeError(f"Unexpected TFLite input shape: {shape}")
    if int(np.prod(out["shape"])) != 2:
        raise RuntimeError(f"Expected two class outputs, got {out['shape']}")
    onnx_input = session.get_inputs()[0]
    rng = np.random.default_rng(20261207)
    cases = [np.zeros((1,3,32,32),np.float32),
             np.full((1,3,32,32),-127/255,np.float32),
             np.full((1,3,32,32),128/255,np.float32)]
    cases += [rng.uniform(-127/255,128/255,(1,3,32,32)).astype(np.float32) for _ in range(32)]
    max_error = 0.0
    for case in cases:
        expected = session.run(None, {onnx_input.name: case})[0].astype(np.float32).reshape(-1)
        tflite_input = np.transpose(case,(0,2,3,1)) if shape == (1,32,32,3) else case
        interpreter.set_tensor(inp["index"], np.ascontiguousarray(tflite_input))
        interpreter.invoke()
        actual = interpreter.get_tensor(out["index"]).astype(np.float32).reshape(-1)
        if expected.size != 2 or actual.size != 2 or not np.isfinite(actual).all():
            raise RuntimeError("Invalid model output tensor")
        error = float(np.max(np.abs(expected-actual)))
        max_error = max(max_error,error)
        if not np.allclose(expected,actual,atol=1e-4,rtol=1e-3):
            raise RuntimeError(f"ONNX/TFLite mismatch: max abs error {error}")
    print({"input_shape":shape,"output_shape":tuple(out["shape"]),
           "tflite_bytes":__import__("os").path.getsize(args.tflite),
           "test_cases":len(cases),"max_abs_error":max_error,
           "class_order":["open","closed"],"parity":"PASS"})

if __name__ == "__main__":
    main()
