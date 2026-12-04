# Low-light and strong-light image-processing experiment

## Scope and safety boundary

This branch contains isolated grayscale/luma image-processing experiments and paired-result consistency diagnostics. They are not called from `ProtectionService`, `CameraExposureController`, `FaceValidationEngine`, or the ML Kit analyzer. No runtime detection behavior changes.

All algorithms operate on owned byte-array copies. They do not mutate a CameraX `ImageProxy`. Enhanced images are diagnostic/experimental inputs only and must never create standalone sleep/awake evidence.

## Low-light methods

- Adaptive gamma correction: bounded global mid-tone lift based on frame mean.
- CLAHE: clipped local histograms with interpolation between neighboring tile maps.
- Retinex: single-scale log reflectance approximation with bounded percentile normalization. It is an alternative illumination-correction mode to gamma, not an unconditional extra pass.
- Bilateral filtering: small-radius spatial/range weighted smoothing.
- Temporal denoising: conservative integer translation search (±2 pixels), followed by a low-weight blend. The caller must pass the previous **enhanced** frame. If dimensions, frame order, or alignment/brightness similarity fail, the previous frame is rejected.

## Strong-light methods

- Highlight quality assessment: mean, P95/P99, global clipped-pixel ratio, and optional clipped-pixel ratio in a caller-supplied face/eye region.
- Soft highlight shoulder: compresses upper luminance while leaving values below the configured shoulder unchanged.
- Restrained local-detail preservation: adds back a small, bounded high-frequency residual after tone compression.

This is not clipped-detail reconstruction. If the sensor has already saturated the eye region, software cannot recreate the lost eyelid/iris information. Such frames must remain quality-limited; a processed image must not be treated as proof that the original detail was recovered.

The strong-light module does not automatically identify the face or eye ROI. A future analyzer integration would have to pass a region derived from a valid original-frame face detection, not a region invented from enhancement-only detections.

## Paired recognition consistency

`EnhancementConsistencyChecker` compares original and enhanced detector observations only when they refer to the same source frame. It checks face presence, normalized face-box IoU, and the eye-state label. A mismatch or UNKNOWN eye state is reported as non-consistent; the checker does not turn it into OPEN or CLOSED and has no sleep/awake action.

A face absent in both paths is reported as agreement for diagnostic purposes only. It is not evidence of sleep and must never be treated as a valid closed-eye observation.

## Important limitations before runtime integration

1. These are CPU prototypes, not yet benchmarked on the target Xiaomi device.
2. The temporal registration is translation-only, not optical flow; it must be rejected on local motion or scene changes.
3. The grayscale path is suitable for testing the Y/luma plane; integration must preserve the untouched original Y plane for exposure feedback.
4. Dual ML Kit inference and camera-executor scheduling have not been integrated or benchmarked.
5. The strong-light shoulder cannot recover physically clipped sensor data.
6. The current app's original eye-state and technical-invalid classification remain untouched.

## Required validation before any production wiring

- Compare original and processed outputs on identical frame IDs and identical orientation/geometry.
- Measure each method and paired ML Kit inference separately on target hardware.
- Test darkness, uneven illumination, specular reflection, hard sunlight, backlight, sensor clipping, motion, and no-face cases.
- Verify that enhancement-only detections and original/processed disagreements never become sleep evidence.
- Keep the 5-minute wait, 8-second stillness gate, 10-second camera window, existing eye thresholds, and all existing detection counters unchanged.

This is an experimental foundation only. Do not merge this branch into `main` or the exposure PR until the device tests and code review are complete.
