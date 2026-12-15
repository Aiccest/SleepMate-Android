package com.sleepmate.app

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class AwakeConfirmationPolicyTest {
    @Test
    fun requiresOpenEvidenceToMatchUnknownFrameCount() {
        assertFalse(AwakeConfirmationPolicy.openEvidenceAtLeastAsCommonAsUnknown(4, 5))
        assertTrue(AwakeConfirmationPolicy.openEvidenceAtLeastAsCommonAsUnknown(5, 5))
        assertTrue(AwakeConfirmationPolicy.openEvidenceAtLeastAsCommonAsUnknown(6, 5))
    }

    @Test
    fun handlesEmptyEvidenceWithoutInventingAwakeEvidence() {
        assertTrue(AwakeConfirmationPolicy.openEvidenceAtLeastAsCommonAsUnknown(0, 0))
        assertFalse(AwakeConfirmationPolicy.openEvidenceAtLeastAsCommonAsUnknown(0, 1))
    }
}
