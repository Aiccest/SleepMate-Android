package com.sleepmate.app

import kotlin.math.abs

/**
 * Converts strong image-space facial geometry into one bounded posture correction.
 * Missing or weak evidence never triggers a blind rotation scan.
 */
internal object FaceOrientationRecoveryPolicy {
    private const val MIN_SIDEWAYS_ROLL_DEGREES = 60f
    private const val MAX_HALF_TURN_EYE_LINE_ANGLE_DEGREES = 25f

    fun quarterTurnForSideLying(eyeLineAngleDegrees: Float?): Int? {
        val angle = eyeLineAngleDegrees?.takeIf { it.isFinite() } ?: return null
        val magnitude = abs(angle)
        if (magnitude < MIN_SIDEWAYS_ROLL_DEGREES || magnitude > 90f) return null
        return if (angle > 0f) -90 else 90
    }

    /**
     * Detect an upside-down face from the reversed eye → nose → mouth order.
     * Both separations must be meaningful relative to face height so missing,
     * noisy, or nearly horizontal landmarks cannot trigger a half-turn.
     */
    fun halfTurnForUpsideDown(
        eyeCenterY: Float?,
        noseY: Float?,
        mouthY: Float?,
        faceHeight: Float?,
        eyeLineAngleDegrees: Float?
    ): Int? {
        val eyeLineAngle = eyeLineAngleDegrees?.takeIf { it.isFinite() } ?: return null
        if (abs(eyeLineAngle) > MAX_HALF_TURN_EYE_LINE_ANGLE_DEGREES) return null
        val eyeY = eyeCenterY?.takeIf { it.isFinite() } ?: return null
        val nose = noseY?.takeIf { it.isFinite() } ?: return null
        val mouth = mouthY?.takeIf { it.isFinite() } ?: return null
        val height = faceHeight?.takeIf { it.isFinite() && it > 0f } ?: return null
        val noseAboveEyes = (eyeY - nose) / height
        val mouthAboveNose = (nose - mouth) / height
        return if (noseAboveEyes >= 0.025f && mouthAboveNose >= 0.015f) 180 else null
    }

    /**
     * Preserve bidirectional recovery when no face is found. Once a face exists,
     * only try a correction supported by its measured facial geometry.
     */
    fun recoveryRotations(
        firstFaceCount: Int,
        postureCorrection: Int?,
        noFaceRotation: Int = 270
    ): List<Int> {
        if (firstFaceCount == 0) {
            val direction = normalizeCameraRotationDegrees(noFaceRotation)
            return if (direction == 90 || direction == 270) listOf(direction) else emptyList()
        }
        val correction = postureCorrection
            ?.let(::normalizeCameraRotationDegrees)
            ?.takeIf { it == 90 || it == 180 || it == 270 }
        return correction?.let(::listOf) ?: emptyList()
    }

    /** Alternate no-face probing direction so each frame performs at most one recovery inference. */
    fun nextNoFaceRecoveryRotation(currentRotation: Int): Int =
        when (normalizeCameraRotationDegrees(currentRotation)) {
            270 -> 90
            90 -> 270
            else -> 270
        }

    /**
     * Lock a single successful direction directly. If multiple directions succeed,
     * use mapped facial ordering only when exactly one candidate is upright.
     * Ambiguous or incomplete geometry must not choose an arbitrary coordinate space.
     */
    fun uniqueSuccessfulRotation(
        rotations: List<Int>,
        uprightCandidates: List<Boolean> = emptyList()
    ): Int? {
        val selectedIndex = when {
            rotations.size == 1 -> 0
            rotations.size > 1 && uprightCandidates.size == rotations.size ->
                uprightCandidates.indexOf(true).takeIf { index ->
                    index >= 0 && uprightCandidates.count { it } == 1
                }
            else -> null
        } ?: return null
        return rotations[selectedIndex]
            .let(::normalizeCameraRotationDegrees)
            .takeIf { it == 90 || it == 180 || it == 270 }
    }

    /** A posture correction is valid only for the CameraX base rotation it was learned in. */
    fun shouldResetLockedRotation(lockedBaseRotation: Int, currentBaseRotation: Int): Boolean =
        lockedBaseRotation != normalizeCameraRotationDegrees(currentBaseRotation)

    /** Count consecutive no-face frames; a detected face resets the sequence. */
    fun nextMissingFaceFrameCount(current: Int, faceDetected: Boolean, releaseAfter: Int = 3): Int {
        if (releaseAfter <= 0) return 0
        return if (faceDetected) 0 else (current + 1).coerceAtMost(releaseAfter)
    }
    fun shouldReleaseLockedRotation(missingFrames: Int, releaseAfter: Int = 3): Boolean =
        releaseAfter > 0 && missingFrames >= releaseAfter
}
