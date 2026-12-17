package com.sleepmate.app

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class ProtectionDesiredStateWriterTest {
    private class FakePreferences(
        initial: Boolean? = null
    ) : ProtectionDesiredStatePreferences {
        private var value: Boolean? = initial
        var commitResult = true
        var commitFailure: Throwable? = null
        var restoreFailure: Throwable? = null
        var corruptRead = false

        override fun contains(key: String): Boolean = value != null

        override fun getBoolean(key: String, defaultValue: Boolean): Boolean {
            if (corruptRead) throw ClassCastException("wrong stored type")
            return value ?: defaultValue
        }

        override fun commitBoolean(key: String, value: Boolean): Boolean {
            // SharedPreferences updates its in-memory map before disk persistence;
            // model that even when commit reports failure.
            this.value = value
            commitFailure?.let { throw it }
            return commitResult
        }

        override fun restoreBoolean(key: String, hadStoredValue: Boolean, previousValue: Boolean) {
            restoreFailure?.let { throw it }
            value = if (hadStoredValue) previousValue else null
        }

        fun storedValue(): Boolean? = value
    }

    @Test
    fun successfulCommitPersistsRequestedValue() {
        val preferences = FakePreferences(initial = false)

        ProtectionDesiredStateWriter(preferences, "protection_enabled").setDesired(true)

        assertEquals(true, preferences.storedValue())
    }

    @Test
    fun falseCommitRollsBackPreviousEnabledValue() {
        val preferences = FakePreferences(initial = true).apply { commitResult = false }

        try {
            ProtectionDesiredStateWriter(preferences, "protection_enabled").setDesired(false)
            throw AssertionError("Expected persistence failure")
        } catch (expected: IllegalStateException) {
            assertEquals("Unable to persist protection desired state", expected.message)
        }

        assertEquals(true, preferences.storedValue())
    }

    @Test
    fun falseCommitRestoresAbsenceInsteadOfWritingDefaultFalse() {
        val preferences = FakePreferences().apply { commitResult = false }

        try {
            ProtectionDesiredStateWriter(preferences, "protection_enabled").setDesired(true)
            throw AssertionError("Expected persistence failure")
        } catch (_: IllegalStateException) {
            // Expected.
        }

        assertNull(preferences.storedValue())
    }

    @Test
    fun thrownCommitFailureRollsBackAndPropagatesOriginalFailure() {
        val original = SecurityException("storage unavailable")
        val preferences = FakePreferences(initial = true).apply { commitFailure = original }

        try {
            ProtectionDesiredStateWriter(preferences, "protection_enabled").setDesired(false)
            throw AssertionError("Expected commit failure")
        } catch (actual: SecurityException) {
            assertTrue(actual === original)
        }

        assertEquals(true, preferences.storedValue())
    }

    @Test
    fun rollbackFailureDoesNotReplaceOriginalCommitFailure() {
        val original = IllegalStateException("commit failed")
        val preferences = FakePreferences(initial = true).apply {
            commitFailure = original
            restoreFailure = UnsupportedOperationException("rollback failed")
        }

        try {
            ProtectionDesiredStateWriter(preferences, "protection_enabled").setDesired(false)
            throw AssertionError("Expected commit failure")
        } catch (actual: IllegalStateException) {
            assertTrue(actual === original)
        }
    }

    @Test
    fun fatalRollbackErrorIsNotSwallowed() {
        val preferences = FakePreferences(initial = true).apply {
            commitFailure = IllegalStateException("commit failed")
            restoreFailure = AssertionError("fatal rollback failure")
        }

        try {
            ProtectionDesiredStateWriter(preferences, "protection_enabled").setDesired(false)
            throw AssertionError("Expected fatal rollback failure")
        } catch (expected: AssertionError) {
            assertEquals("fatal rollback failure", expected.message)
        }
    }

    @Test
    fun corruptStoredValueUsesDisabledRollbackBaselineAndCanBeRepaired() {
        val preferences = FakePreferences(initial = true).apply {
            corruptRead = true
            commitResult = false
        }
        var invalidReadReported = false

        try {
            ProtectionDesiredStateWriter(preferences, "protection_enabled").setDesired(false) {
                invalidReadReported = it is ClassCastException
            }
            throw AssertionError("Expected persistence failure")
        } catch (_: IllegalStateException) {
            // Expected.
        }

        assertTrue(invalidReadReported)
        assertFalse(preferences.storedValue() ?: false)
    }
}
