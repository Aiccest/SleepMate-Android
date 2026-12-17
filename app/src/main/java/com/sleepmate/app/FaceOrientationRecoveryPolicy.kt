package com.sleepmate.app

import kotlin.math.abs

/**
 * Converts strong image-space facial geometry into one bounded posture correction.
 * Missing or weak evidence never triggers a blind rotation scan.
 */
internal object FaceOrientationRecoveryPolicy {
    private const val MIN_SIDEWAYS_ROLL_DEGREES = 60f
    private const val MAX_HALF_TURN_EYE_LINE_ANGLE_DEGREES = 25f
    private const val ORIENTATION_HYSTERESIS_DEGREES = 8
    private const val LOCK_RELEASE_MISSING_FACE_FRAMES = 3

    /**
     * Map OrientationEventListener degrees to CameraX target rotation.
     * Unknown/out-of-range readings must not overwrite a valid camera orientation.
     */
    fun cameraTargetRotationForDeviceOrientation(orientationDegrees: Int): Int? =
        cameraTargetRotationForDeviceOrientation(orientationDegrees, null)

    /** Keep the current quadrant until the reading clears the 45-degree boundary by 8 degrees. */
    fun cameraTargetRotationForDeviceOrientation(
        orientationDegrees: Int,
        currentRotation: Int?
    ): Int? {
        if (orientationDegrees !in 0..359) return null
        val candidate = when (orientationDegrees) {
            in 45 until 135 -> 3 // Surface.ROTATION_270
            in 135 until 225 -> 2 // Surface.ROTATION_180
            in 225 until 315 -> 1 // Surface.ROTATION_90
            else -> 0
        }
        val currentCenter = when (currentRotation) {
            0 -> 0
            3 -> 90
            2 -> 180
            1 -> 270
            else -> return candidate
        }
        val angularDistance = kotlin.math.abs(((orientationDegrees - currentCenter + 540) % 360) - 180)
        return if (angularDistance <= 45 + ORIENTATION_HYSTERESIS_DEGREES) currentRotation else candidate
    }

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
        firstEligibleFaceCount: Int,
        postureCorrection: Int?
    ): List<Int> {
        if (firstEligibleFaceCount == 0) return listOf(270, 90)
        if (firstEligibleFaceCount != 1) return emptyList()
        val correction = postureCorrection
            ?.let(::normalizeCameraRotationDegrees)
            ?.takeIf { it == 90 || it == 180 || it == 270 }
        return correction?.let(::listOf) ?: emptyList()
    }

    /**
     * Lock only when exactly one recovery direction produced a valid face.
     * Zero or multiple successful directions remain unresolved; facial ordering
     * must not be used to break a dual-success tie.
     */
    fun uniqueSuccessfulRotation(
        rotations: List<Int>,
        hasTechnicalError: Boolean = false,
        hasAmbiguousResult: Boolean = false
    ): Int? {
        if (hasTechnicalError || hasAmbiguousResult || rotations.size != 1) return null
        return rotations.single()
            .let(::normalizeCameraRotationDegrees)
            .takeIf { it == 90 || it == 180 || it == 270 }
    }


    /**
     * A physical-orientation callback may be superseded after its value is read
     * but before the camera executor applies it. Reject that stale queued update;
     * the newer callback has already queued the latest rotation.
     */
    fun isCurrentPhysicalOrientationRequest(
        requestedRotation: Int,
        requestedGeneration: Long,
        currentRotation: Int,
        currentGeneration: Long
    ): Boolean =
        requestedRotation == currentRotation &&
            requestedGeneration == currentGeneration &&
            requestedRotation in 0..3

    /** A posture correction is valid only for the CameraX base rotation it was learned in. */
    fun shouldResetLockedRotation(lockedBaseRotation: Int, currentBaseRotation: Int): Boolean =
        lockedBaseRotation != normalizeCameraRotationDegrees(currentBaseRotation)

    /** Count consecutive frames with no eligible face; any positive face count resets the sequence. */
    fun nextMissingFaceFrameCount(current: Int, eligibleFaceCount: Int): Int =
        if (eligibleFaceCount > 0) 0 else (current + 1).coerceAtMost(LOCK_RELEASE_MISSING_FACE_FRAMES)

    fun shouldReleaseLockedRotation(missingFrames: Int): Boolean =
        missingFrames >= LOCK_RELEASE_MISSING_FACE_FRAMES
}
