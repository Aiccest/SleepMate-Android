package com.sleepmate.app

/**
 * Compares awake and UNKNOWN evidence on the same basis.
 *
 * The alternative awake rule is intended to require at least as many
 * both-eyes-open frames as UNKNOWN frames; comparing ratios with different
 * denominators can incorrectly promote sparse awake evidence.
 */
internal object AwakeConfirmationPolicy {
    fun openEvidenceAtLeastAsCommonAsUnknown(
        bothEyesOpenFrames: Int,
        unknownFrames: Int
    ): Boolean = bothEyesOpenFrames >= unknownFrames
}
