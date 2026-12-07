# Native YuNet experiment

This directory contains an isolated ARM64 JNI experiment using the C++ implementation from
[ShiqiYu/libfacedetection](https://github.com/ShiqiYu/libfacedetection).

- The model weights are compiled from the upstream C++ source arrays; no ONNX Runtime,
  OpenCV, TensorFlow Lite, or LiteRT inference runtime is added.
- The implementation returns face boxes, confidence scores, and five localization landmarks.
- It is called only from the recognition experiment runner. It is not referenced by
  ProtectionService or the production sleep-decision path.
- The five landmarks are localization hints only. They must never be treated as evidence
  that either eye is open or closed. Occluded or uncertain eyes remain UNKNOWN.
- This is the upstream C++ YuNet/libfacedetection implementation, not a byte-for-byte
  conversion of OpenCV Zoo's dynamic-input 2026may ONNX model. Detection quality,
  camera-angle coverage, latency, and APK size must be measured before any production use.

The upstream BSD-3-Clause license text is included at
`app/src/main/assets/licenses/LIBFACEDETECTION_LICENSE.txt`.
