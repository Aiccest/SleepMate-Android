# Low-light enhancement experiment

## Scope and safety boundary

This branch adds an isolated grayscale image-processing laboratory and paired-result consistency checker. It is intentionally not called from `ProtectionService`, `CameraExposureController`, `FaceValidationEngine`, or the ML Kit analyzer. No runtime detection behavior changes in this experiment commit.

The lab works on an owned `ByteArray` copy. It does not modify a CameraX `ImageProxy`, and its output must not be used as a standalone sleep/awake decision.

## Implemented experimental methods

- Adaptive gamma correction: bounded global mid-tone lift based on frame mean.
- CLAHE: clipped local histograms with interpolation between neighboring tile maps.
- Retinex: single-scale log reflectance approximation with bounded percentile normalization. It is an alternative illumination-correction mode to gamma, not an unconditional extra pass.
- Bilateral filtering: small-radius spatial/range weighted smoothing.
- Temporal denoising: conservative integer translation search (±2 pixels), followed by a low-weight blend. The caller must pass the previous **enhanced** frame. If dimensions, frame order, or alignment/brightness similarity fail, the previous frame is rejected.

## Paired recognition consistency

`EnhancementConsistencyChecker` compares original and enhanced detector observations only when they refer to the same source frame. It checks face presence, normalized face-box IoU, and the eye-state label. A mismatch or UNKNOWN eye state is reported as non-consistent; the checker does not turn it into OPEN or CLOSED and has no sleep/awake action.

A face absent in both paths is reported as agreement for diagnostic purposes only. It is not evidence of sleep and must never be treated as a valid closed-eye observation.

## Important limitations before runtime integration

1. The current lab is a CPU prototype, not yet benchmarked on the target Xiaomi device.
2. The temporal registration is translation-only, not optical flow; it should be rejected on local motion or scene changes. It must not be assumed safe merely because global mean difference is low.
3. The current grayscale path is suitable for testing the Y/luma plane; integration must preserve the untouched original Y plane for exposure feedback.
4. Dual ML Kit inference and camera-executor scheduling have not been integrated or benchmarked.
5. The current app's original eye-state and technical-invalid classification remain untouched.

## Required validation before any production wiring

- Compare original and enhanced outputs on identical frame IDs and identical orientation/geometry.
- Measure each method and paired ML Kit inference separately on target hardware.
- Test darkness, uneven illumination, sensor noise, motion, face movement, and no-face cases.
- Verify that enhancement-only detections and original/enhanced disagreements never become sleep evidence.
- Keep the 5-minute wait, 8-second stillness gate, 10-second camera window, existing eye thresholds, and all existing detection counters unchanged.

This is an experimental foundation only. Do not merge this branch into `main` or the exposure PR until the device tests and code review are complete.
