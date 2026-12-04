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

## Bilateral local tone-mapping experiment

`BilateralToneMappingLab` is a separate Durand-Dorsey-inspired luma-plane experiment:

1. Downsample the Y/luma plane to reduce CPU cost.
2. Estimate an edge-preserving illumination/base layer with spatial and intensity (range) weights.
3. Upsample the base layer and apply a bounded highlight shoulder to that base only.
4. Restore a capped high-frequency residual from the original luma plane.

This is a reduced-resolution bilateral-base prototype, not a full HDR reconstruction or a claim of recovering clipped data. It is intentionally kept separate from `StrongLightEnhancementLab` so both methods can be compared on the same input frames. Its output must not be used as standalone eye-state evidence.

Diagnostics include processing time, mean and P95 luminance, and the ratio of pixels at/above the clipping threshold before and after processing.

## Paired recognition consistency

`EnhancementConsistencyChecker` compares original and enhanced detector observations only when they refer to the same source frame and matched face box. It records left-eye and right-eye states independently, including each path's ML Kit open-eye probability, and reports which eye disagrees.

A frame where both paths miss the face is reported as `BOTH_FACE_MISSING`, with `faceDetectionAgreement=true` but `recognitionComparable=false`. This is detector agreement only, not a successful recognition result and never evidence of closed eyes or sleep. Missing/UNKNOWN eye states are reported as non-comparable rather than being counted as agreement.

The checker is diagnostic only. It does not convert probability values into eye states, change the app's 0.25/0.25 thresholds, or create sleep/awake evidence.

## On-device sample capture (local-only)

The Settings entry **图像识别实验** opens an isolated CameraX front-camera capture screen. It is not part of the protection service or its camera analyzer.

- Captures are written as JPEG files under the app-private `filesDir/recognition_experiment_samples` directory, with a small local properties sidecar for capture rotation and manual labels.
- Samples are not written to the public gallery or MediaStore and are not uploaded. The manifest already disables Android app backup (`allowBackup=false`).
- Each sample can be manually labeled for lighting condition (dark/bright/backlit/normal/other) and left-eye/right-eye state (OPEN/CLOSED/UNCERTAIN). Labels must describe the capture environment and visible ground truth, not the detector output.
- The screen provides an explicit delete-all action for local samples.
- Capture is blocked while the formal protection service is running, to avoid competing for the camera. The experiment screen does not stop or reconfigure that service.
- This first capture stage collects and labels source images only. It does not yet run the enhancement variants or paired ML Kit comparison; those are a separate next stage and must remain diagnostic-only.

## Local paired ML Kit recognition comparison

The experiment screen can now run a selected, manually annotated sample through three independent still-image paths:

1. Original captured bitmap.
2. Luminance-only adaptive gamma + CLAHE output (converted to grayscale for detection).
3. Luminance-only single-scale Retinex + CLAHE output (converted to grayscale for detection).

Each path uses the same ML Kit accurate face detector options, including eye-open classification, and the same 0.25 diagnostic threshold. This threshold is used only to label the experiment result; it does not change or call the production sleep/awake decision logic. The original bitmap is retained unchanged while enhancement works on a separate grayscale luminance copy. The capture store reads the JPEG EXIF rotation metadata (falling back to the capture display rotation only if metadata is absent). For memory safety, analysis uses a proportionally downscaled copy capped at 1280 pixels on the longest edge; all three paths use that same upright copy, dimensions, and normalized face-box coordinates. The original full-resolution JPEG remains untouched on disk.

The current comparison is intentionally conservative: no eligible face is recorded as a miss; multiple eligible faces make that path technically invalid rather than guessing which face is the subject. Left/right eye predictions are compared separately against the sample's manual ground-truth labels. UNKNOWN is excluded from accuracy rather than counted as correct. Face-box IoU and cross-path agreement are diagnostics only; agreement is not treated as correctness.

This is a first per-sample diagnostic, not yet a dataset-level benchmark. It does not yet calculate aggregate face-detection rate, false-open/false-closed rates, confidence intervals, or per-lighting-condition accuracy. The monochrome output also means this stage evaluates luminance enhancement, not any possible benefit from color processing. Results are displayed locally in the experiment screen; no result or image is uploaded and none is connected to formal protection.

## Important limitations before runtime integration

1. These are CPU prototypes, not yet benchmarked on the target Xiaomi device.
2. The temporal registration is translation-only, not optical flow; it must be rejected on local motion or scene changes.
3. The grayscale path is suitable for testing the Y/luma plane; integration must preserve the untouched original Y plane for exposure feedback.
4. Dual ML Kit inference and camera-executor scheduling have not been integrated or benchmarked.
5. The strong-light shoulder and bilateral local tone mapping cannot recover physically clipped sensor data.
6. The current app's original eye-state and technical-invalid classification remain untouched.

## Required validation before any production wiring

- Compare original, highlight-compressed, and bilateral-tone-mapped outputs on identical frame IDs and identical orientation/geometry.
- Include uniform black/white/gray frames, hard edges and thin eyelid-like lines, specular highlights, hard sunlight, backlight, and clipped eye-region samples.
- Confirm that dark and mid-tone regions are not lifted by the strong-light methods, edge detail is not blurred, and clipped pixels are not described as recovered detail.
- Measure each method and paired ML Kit inference separately on target hardware.
- Test darkness, uneven illumination, specular reflection, hard sunlight, backlight, sensor clipping, motion, and no-face cases.
- Verify that enhancement-only detections and original/processed disagreements never become sleep evidence.
- Keep the 5-minute wait, 8-second stillness gate, 10-second camera window, existing eye thresholds, and all existing detection counters unchanged.

This is an experimental foundation only. Do not merge this branch into `main` or the exposure PR until the device tests and code review are complete.
