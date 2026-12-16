package com.sleepmate.app

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class FaceValidationEngineTest {

    private fun face(
        left: Float,
        top: Float,
        right: Float,
        bottom: Float
    ) = MlKitFaceBox(
        score = 1f,
        left = left,
        top = top,
        right = right,
        bottom = bottom,
        keypoints = emptyList()
    )

    @Test
    fun mlKitValidationAcceptsAValidFaceAtTheMinimumWidthRatio() {
        val result = FaceValidationEngine().validateMlKitFrameDetailed(
            candidates = listOf(face(0f, 0f, 32f, 80f)),
            frameWidth = 640,
            frameHeight = 480
        )

        assertEquals(setOf(0), result.acceptedIndexes)
        assertTrue(result.candidates.single().accepted)
        assertEquals(null, result.candidates.single().rejectionReason)
        assertEquals(0.05f, result.candidates.single().faceWidthRatio!!, 0.0001f)
    }

    @Test
    fun mlKitValidationRejectsNonFiniteAndDegenerateBounds() {
        val result = FaceValidationEngine().validateMlKitFrameDetailed(
            candidates = listOf(
                face(Float.NaN, 0f, 100f, 100f),
                face(10f, 10f, Float.POSITIVE_INFINITY, 100f),
                face(20f, 20f, 20f, 100f)
            ),
            frameWidth = 640,
            frameHeight = 480
        )

        assertTrue(result.acceptedIndexes.isEmpty())
        assertEquals(
            listOf("invalid_face_bounds", "invalid_face_bounds", "invalid_face_bounds"),
            result.candidates.map { it.rejectionReason }
        )
    }

    @Test
    fun targetTrackingNeverCountsNonFiniteFaceBoundsEvenIfIndexIsMarkedAccepted() {
        val engine = FaceValidationEngine()
        val invalid = face(Float.NaN, 100f, 220f, 220f)
        val valid = face(100f, 100f, 220f, 220f)

        repeat(2) {
            assertEquals(
                null,
                engine.targetMlKitIndexForFrame(
                    candidates = listOf(invalid),
                    acceptedIndexes = setOf(0),
                    poseData = emptyList()
                )
            )
        }

        // Invalid geometry must not contribute to the three-frame stable lock.
        assertEquals(null, engine.targetMlKitIndexForFrame(listOf(valid), setOf(0), emptyList()))
        assertEquals(null, engine.targetMlKitIndexForFrame(listOf(valid), setOf(0), emptyList()))
        assertEquals(0, engine.targetMlKitIndexForFrame(listOf(valid), setOf(0), emptyList()))
    }

    @Test
    fun defaultMlKitValidationKeepsStrictFrameBoundaryWithOnePixelAllowance() {
        val result = FaceValidationEngine().validateMlKitFrameDetailed(
            candidates = listOf(
                face(-1f, 0f, 80f, 100f),
                face(-2f, 0f, 80f, 100f),
                face(560f, 0f, 641f, 100f),
                face(560f, 0f, 642f, 100f)
            ),
            frameWidth = 640,
            frameHeight = 480
        )

        assertEquals(setOf(0, 2), result.acceptedIndexes)
        assertEquals("face_bounds_exceed_image", result.candidates[1].rejectionReason)
        assertEquals("face_bounds_exceed_image", result.candidates[3].rejectionReason)
    }

    @Test
    fun experimentVisibleAreaThresholdCanAcceptPartialFaceCrop() {
        val strict = FaceValidationEngine().validateMlKitFrameDetailed(
            candidates = listOf(face(-20f, 0f, 80f, 100f)),
            frameWidth = 640,
            frameHeight = 480
        )
        val experiment = FaceValidationEngine(minimumVisibleAreaRatio = 0.75f)
            .validateMlKitFrameDetailed(
                candidates = listOf(face(-20f, 0f, 80f, 100f)),
                frameWidth = 640,
                frameHeight = 480
            )

        assertFalse(strict.candidates.single().accepted)
        assertEquals("face_bounds_exceed_image", strict.candidates.single().rejectionReason)
        assertTrue(experiment.candidates.single().accepted)
    }


    @Test
    fun technicalFailureBreaksInitialStableAcquisitionSequence() {
        val engine = FaceValidationEngine()
        val candidate = face(100f, 100f, 220f, 220f)

        assertEquals(null, engine.targetMlKitIndexForFrame(listOf(candidate), setOf(0), emptyList()))
        assertEquals(null, engine.targetMlKitIndexForFrame(listOf(candidate), setOf(0), emptyList()))

        // A technical failure is not a face-missing frame, but it invalidates
        // the unconfirmed consecutive-hit sequence.
        engine.onTechnicalFailure()

        assertEquals(null, engine.targetMlKitIndexForFrame(listOf(candidate), setOf(0), emptyList()))
        assertEquals(null, engine.targetMlKitIndexForFrame(listOf(candidate), setOf(0), emptyList()))
        assertEquals(0, engine.targetMlKitIndexForFrame(listOf(candidate), setOf(0), emptyList()))
    }

    @Test
    fun technicalFailureDoesNotDiscardAnAlreadyLockedTarget() {
        val engine = FaceValidationEngine()
        val candidate = face(100f, 100f, 220f, 220f)

        repeat(2) {
            assertEquals(null, engine.targetMlKitIndexForFrame(listOf(candidate), setOf(0), emptyList()))
        }
        assertEquals(0, engine.targetMlKitIndexForFrame(listOf(candidate), setOf(0), emptyList()))
        val lockedGeneration = engine.trackingGeneration()

        engine.onTechnicalFailure()

        assertEquals(lockedGeneration, engine.trackingGeneration())
        assertEquals(0, engine.targetMlKitIndexForFrame(listOf(candidate), setOf(0), emptyList()))
        assertEquals(lockedGeneration, engine.trackingGeneration())
    }

    @Test
    fun technicalFailureBreaksReacquisitionSequenceAndKeepsGateActive() {
        val engine = FaceValidationEngine()
        val original = face(100f, 100f, 220f, 220f)
        val returningFace = face(350f, 120f, 470f, 240f)

        repeat(2) {
            assertEquals(null, engine.targetMlKitIndexForFrame(listOf(original), setOf(0), emptyList()))
        }
        assertEquals(0, engine.targetMlKitIndexForFrame(listOf(original), setOf(0), emptyList()))
        repeat(2) {
            assertEquals(null, engine.targetMlKitIndexForFrame(emptyList(), emptySet(), emptyList()))
        }
        assertTrue(engine.isTargetLockLost())
        val lostGeneration = engine.trackingGeneration()

        assertEquals(null, engine.targetMlKitIndexForFrame(listOf(returningFace), setOf(0), emptyList()))
        engine.onTechnicalFailure()
        assertEquals(lostGeneration, engine.trackingGeneration())

        assertEquals(null, engine.targetMlKitIndexForFrame(listOf(returningFace), setOf(0), emptyList()))
        assertEquals(null, engine.targetMlKitIndexForFrame(listOf(returningFace), setOf(0), emptyList()))
        assertEquals(0, engine.targetMlKitIndexForFrame(listOf(returningFace), setOf(0), emptyList()))
    }

    @Test
    fun technicalFailureBreaksConsecutiveLockedTargetMisses() {
        val engine = FaceValidationEngine()
        val original = face(100f, 100f, 220f, 220f)
        val otherPerson = face(380f, 100f, 500f, 220f)

        repeat(2) {
            assertEquals(null, engine.targetMlKitIndexForFrame(listOf(original), setOf(0), emptyList()))
        }
        assertEquals(0, engine.targetMlKitIndexForFrame(listOf(original), setOf(0), emptyList()))
        val lockedGeneration = engine.trackingGeneration()

        // One genuine no-match frame consumes the single tolerated miss.
        assertEquals(null, engine.targetMlKitIndexForFrame(listOf(otherPerson), setOf(0), emptyList()))
        assertFalse(engine.isTargetLockLost())
        engine.onTechnicalFailure()

        // The failed frame interrupts the consecutive-miss run. A later
        // no-match is a fresh first miss, not evidence of sustained loss.
        assertEquals(null, engine.targetMlKitIndexForFrame(listOf(otherPerson), setOf(0), emptyList()))
        assertFalse(engine.isTargetLockLost())
        assertEquals(lockedGeneration, engine.trackingGeneration())

        // A real matching frame recovers the existing lock without a new epoch.
        assertEquals(0, engine.targetMlKitIndexForFrame(listOf(original), setOf(0), emptyList()))
        assertEquals(lockedGeneration, engine.trackingGeneration())
    }

    @Test
    fun lockedTargetReturnsAfterOneMissWithoutChangingEvidenceGeneration() {
        val engine = FaceValidationEngine()
        val original = face(100f, 100f, 220f, 220f)
        val otherPerson = face(380f, 100f, 500f, 220f)

        repeat(2) {
            assertEquals(null, engine.targetMlKitIndexForFrame(listOf(original), setOf(0), emptyList()))
        }
        assertEquals(0, engine.targetMlKitIndexForFrame(listOf(original), setOf(0), emptyList()))
        val lockedGeneration = engine.trackingGeneration()

        assertEquals(null, engine.targetMlKitIndexForFrame(listOf(otherPerson), setOf(0), emptyList()))
        assertEquals(0, engine.targetMlKitIndexForFrame(listOf(original), setOf(0), emptyList()))
        assertFalse(engine.isTargetLockLost())
        assertEquals(lockedGeneration, engine.trackingGeneration())
    }

    @Test
    fun lockedTargetDoesNotSwitchToAContainingFaceWithWeakOverlap() {
        val engine = FaceValidationEngine()
        val original = face(100f, 100f, 220f, 220f)
        // A much larger, differently scaled face can contain the old box and
        // still exceed the old 0.20 IoU threshold (IoU = 0.25).
        val competingFace = face(70f, 70f, 310f, 310f)

        repeat(2) {
            assertEquals(null, engine.targetMlKitIndexForFrame(listOf(original), setOf(0), emptyList()))
        }
        assertEquals(0, engine.targetMlKitIndexForFrame(listOf(original), setOf(0), emptyList()))

        // Weak geometric overlap is not enough to transfer the locked identity.
        assertEquals(null, engine.targetMlKitIndexForFrame(listOf(competingFace), setOf(0), emptyList()))
        assertFalse(engine.isTargetLockLost())
    }

    @Test
    fun lockedTargetDoesNotSwitchToASeparateAcceptedFaceDuringMissTolerance() {
        val engine = FaceValidationEngine()
        val original = face(100f, 100f, 220f, 220f)
        val otherPerson = face(380f, 100f, 500f, 220f)

        repeat(2) {
            assertEquals(null, engine.targetMlKitIndexForFrame(listOf(original), setOf(0), emptyList()))
        }
        assertEquals(0, engine.targetMlKitIndexForFrame(listOf(original), setOf(0), emptyList()))

        // The other person's face is accepted, but does not geometrically match
        // the locked target; it must not be returned as the current target.
        assertEquals(null, engine.targetMlKitIndexForFrame(listOf(otherPerson), setOf(0), emptyList()))
        assertFalse(engine.isTargetLockLost())
    }

    @Test
    fun targetTrackingGenerationChangesWhenTrackIsLostAndWhenTrackingResets() {
        val engine = FaceValidationEngine()
        val original = face(100f, 100f, 220f, 220f)
        val initialGeneration = engine.trackingGeneration()

        repeat(2) {
            assertEquals(null, engine.targetMlKitIndexForFrame(listOf(original), setOf(0), emptyList()))
        }
        assertEquals(0, engine.targetMlKitIndexForFrame(listOf(original), setOf(0), emptyList()))
        // The initial lock starts a clean evidence epoch after pre-lock UNKNOWN frames.
        assertTrue(engine.trackingGeneration() > initialGeneration)
        val lockedGeneration = engine.trackingGeneration()

        // A tolerated miss does not change the subject's evidence generation.
        assertEquals(null, engine.targetMlKitIndexForFrame(emptyList(), emptySet(), emptyList()))
        assertEquals(lockedGeneration, engine.trackingGeneration())

        // Once the old track is actually lost, the next frame belongs to a new evidence epoch.
        repeat(2) {
            assertEquals(null, engine.targetMlKitIndexForFrame(emptyList(), emptySet(), emptyList()))
        }
        assertTrue(engine.isTargetLockLost())
        assertTrue(engine.trackingGeneration() > lockedGeneration)

        val lostGeneration = engine.trackingGeneration()
        assertEquals(null, engine.targetMlKitIndexForFrame(listOf(original), setOf(0), emptyList()))
        assertEquals(lostGeneration, engine.trackingGeneration())
        assertEquals(null, engine.targetMlKitIndexForFrame(listOf(original), setOf(0), emptyList()))
        assertEquals(0, engine.targetMlKitIndexForFrame(listOf(original), setOf(0), emptyList()))
        assertTrue(engine.trackingGeneration() > lostGeneration)
        val reacquiredGeneration = engine.trackingGeneration()

        engine.resetTracking()
        assertTrue(engine.trackingGeneration() > reacquiredGeneration)
    }

    @Test
    fun lostTargetCanBeReacquiredAfterThreeStableSingleFaceFrames() {
        val engine = FaceValidationEngine()
        val original = face(100f, 100f, 220f, 220f)
        val returningFace = face(350f, 120f, 470f, 240f)

        repeat(2) {
            assertEquals(null, engine.targetMlKitIndexForFrame(listOf(original), setOf(0), emptyList()))
        }
        assertEquals(0, engine.targetMlKitIndexForFrame(listOf(original), setOf(0), emptyList()))

        // A sustained empty scene marks the old geometric track as lost.
        repeat(3) {
            assertEquals(null, engine.targetMlKitIndexForFrame(emptyList(), emptySet(), emptyList()))
        }
        assertTrue(engine.isTargetLockLost())

        // A returning or repositioned single face is not trusted immediately:
        // the shared initial-acquisition stability gate must pass again.
        assertEquals(null, engine.targetMlKitIndexForFrame(listOf(returningFace), setOf(0), emptyList()))
        assertFalse(engine.isTargetLockLost())
        assertEquals(null, engine.targetMlKitIndexForFrame(listOf(returningFace), setOf(0), emptyList()))
        assertEquals(0, engine.targetMlKitIndexForFrame(listOf(returningFace), setOf(0), emptyList()))
    }

    @Test
    fun lostTargetDoesNotReacquireInMultiFaceScene() {
        val engine = FaceValidationEngine()
        val original = face(100f, 100f, 220f, 220f)
        val first = face(100f, 100f, 220f, 220f)
        val second = face(360f, 100f, 480f, 220f)

        repeat(2) {
            assertEquals(null, engine.targetMlKitIndexForFrame(listOf(original), setOf(0), emptyList()))
        }
        assertEquals(0, engine.targetMlKitIndexForFrame(listOf(original), setOf(0), emptyList()))
        repeat(2) {
            assertEquals(null, engine.targetMlKitIndexForFrame(emptyList(), emptySet(), emptyList()))
        }
        assertTrue(engine.isTargetLockLost())

        repeat(4) {
            assertEquals(
                null,
                engine.targetMlKitIndexForFrame(
                    listOf(first, second),
                    setOf(0, 1),
                    emptyList()
                )
            )
            assertTrue(engine.isTargetLockLost())
        }

        // Once the scene is unambiguous, a fresh three-frame acquisition is allowed.
        assertEquals(null, engine.targetMlKitIndexForFrame(listOf(first), setOf(0), emptyList()))
        assertEquals(null, engine.targetMlKitIndexForFrame(listOf(first), setOf(0), emptyList()))
        assertEquals(0, engine.targetMlKitIndexForFrame(listOf(first), setOf(0), emptyList()))
    }

    @Test
    fun reacquisitionAmbiguityIncludesVisibleSizeAndBoundaryRejectionsOnly() {
        val engine = FaceValidationEngine()
        val result = engine.validateMlKitFrameDetailed(
            candidates = listOf(
                face(100f, 100f, 220f, 220f),
                face(500f, 100f, 520f, 130f),
                face(-20f, 100f, 80f, 220f),
                face(700f, 100f, 800f, 220f),
                face(Float.NaN, 0f, 100f, 100f)
            ),
            frameWidth = 640,
            frameHeight = 480
        )

        assertEquals(setOf(0), result.acceptedIndexes)
        assertEquals(
            setOf(1, 2),
            engine.reacquisitionAmbiguousIndexes(
                listOf(
                    face(100f, 100f, 220f, 220f),
                    face(500f, 100f, 520f, 130f),
                    face(-20f, 100f, 80f, 220f),
                    face(700f, 100f, 800f, 220f),
                    face(Float.NaN, 0f, 100f, 100f)
                ),
                result,
                640,
                480
            )
        )
    }

    @Test
    fun reacquisitionKeepsCheckingRejectedCompetitorsUntilStableLock() {
        val engine = FaceValidationEngine()
        val original = face(100f, 100f, 220f, 220f)
        val returningFace = face(350f, 120f, 470f, 240f)
        val smallCompetitor = face(500f, 100f, 520f, 130f)

        repeat(2) {
            assertEquals(null, engine.targetMlKitIndexForFrame(listOf(original), setOf(0), emptyList()))
        }
        assertEquals(0, engine.targetMlKitIndexForFrame(listOf(original), setOf(0), emptyList()))
        repeat(2) {
            assertEquals(null, engine.targetMlKitIndexForFrame(emptyList(), emptySet(), emptyList()))
        }
        assertTrue(engine.isTargetLockLost())

        // The first returning frame starts reacquisition but cannot lock yet.
        assertEquals(null, engine.targetMlKitIndexForFrame(listOf(returningFace), setOf(0), emptyList()))
        assertFalse(engine.isTargetLockLost())

        // A rejected but visible competitor appears during the stability gate.
        // It must invalidate the partial hit sequence instead of being ignored.
        assertEquals(
            null,
            engine.targetMlKitIndexForFrame(
                listOf(returningFace, smallCompetitor),
                setOf(0),
                emptyList(),
                reacquisitionAmbiguousIndexes = setOf(1)
            )
        )

        // The returning face must now complete a fresh three-frame sequence.
        assertEquals(null, engine.targetMlKitIndexForFrame(listOf(returningFace), setOf(0), emptyList()))
        assertEquals(null, engine.targetMlKitIndexForFrame(listOf(returningFace), setOf(0), emptyList()))
        assertEquals(0, engine.targetMlKitIndexForFrame(listOf(returningFace), setOf(0), emptyList()))
    }

    @Test
    fun lostTargetDoesNotReacquireWhenARejectedButVisibleFaceRemains() {
        val engine = FaceValidationEngine()
        val original = face(100f, 100f, 220f, 220f)
        val returningFace = face(350f, 120f, 470f, 240f)
        val smallCompetitor = face(500f, 100f, 520f, 130f)

        repeat(2) {
            assertEquals(null, engine.targetMlKitIndexForFrame(listOf(original), setOf(0), emptyList()))
        }
        assertEquals(0, engine.targetMlKitIndexForFrame(listOf(original), setOf(0), emptyList()))
        repeat(2) {
            assertEquals(null, engine.targetMlKitIndexForFrame(emptyList(), emptySet(), emptyList()))
        }
        assertTrue(engine.isTargetLockLost())

        val ambiguousIndexes = setOf(1)
        repeat(4) {
            assertEquals(
                null,
                engine.targetMlKitIndexForFrame(
                    listOf(returningFace, smallCompetitor),
                    setOf(0),
                    emptyList(),
                    reacquisitionAmbiguousIndexes = ambiguousIndexes
                )
            )
            assertTrue(engine.isTargetLockLost())
        }

        // Once the rejected competitor disappears, the same single-face stability gate applies.
        assertEquals(null, engine.targetMlKitIndexForFrame(listOf(returningFace), setOf(0), emptyList()))
        assertEquals(null, engine.targetMlKitIndexForFrame(listOf(returningFace), setOf(0), emptyList()))
        assertEquals(0, engine.targetMlKitIndexForFrame(listOf(returningFace), setOf(0), emptyList()))
    }

    @Test
    fun lockedTargetFollowsItsGeometryWhenCandidateOrderAndFaceCountChange() {
        val engine = FaceValidationEngine()
        val original = face(100f, 100f, 220f, 220f)
        val additional = face(360f, 100f, 480f, 220f)

        repeat(2) {
            assertEquals(
                null,
                engine.targetMlKitIndexForFrame(
                    candidates = listOf(original),
                    acceptedIndexes = setOf(0),
                    poseData = emptyList()
                )
            )
        }
        assertEquals(
            0,
            engine.targetMlKitIndexForFrame(
                candidates = listOf(original),
                acceptedIndexes = setOf(0),
                poseData = emptyList()
            )
        )

        // A second face appears and ML Kit returns it before the locked face.
        assertEquals(
            1,
            engine.targetMlKitIndexForFrame(
                candidates = listOf(additional, original),
                acceptedIndexes = setOf(0, 1),
                poseData = emptyList()
            )
        )

        // Candidate ordering changes again; the original target remains index 0.
        assertEquals(
            0,
            engine.targetMlKitIndexForFrame(
                candidates = listOf(original, additional),
                acceptedIndexes = setOf(0, 1),
                poseData = emptyList()
            )
        )
    }


    @Test
    fun lockedTargetReturnsUnknownWhenRejectedVisibleFaceOverlapsAcceptedMatch() {
        val engine = FaceValidationEngine()
        val original = face(0f, 100f, 120f, 220f)
        // This large box is mostly outside the frame (visible area < 0.45),
        // but still overlaps the old target strongly enough to be a competitor.
        val boundaryRejectedCompetitor = face(-160f, 100f, 120f, 220f)

        repeat(2) {
            assertEquals(null, engine.targetMlKitIndexForFrame(listOf(original), setOf(0), emptyList()))
        }
        assertEquals(0, engine.targetMlKitIndexForFrame(listOf(original), setOf(0), emptyList()))

        // Index 0 is accepted and matches the old box, but index 1 represents
        // a geometrically visible face rejected by the size/boundary gate.
        // It overlaps the old target, so choosing index 0 would be a guess.
        val validation = engine.validateMlKitFrameDetailed(
            listOf(original, boundaryRejectedCompetitor),
            frameWidth = 640,
            frameHeight = 480
        )
        assertEquals(setOf(0), validation.acceptedIndexes)
        val rejectedVisibleIndexes = engine.reacquisitionAmbiguousIndexes(
            listOf(original, boundaryRejectedCompetitor),
            validation,
            frameWidth = 640,
            frameHeight = 480
        )
        assertEquals(setOf(1), rejectedVisibleIndexes)
        assertEquals(
            null,
            engine.targetMlKitIndexForFrame(
                candidates = listOf(original, boundaryRejectedCompetitor),
                acceptedIndexes = validation.acceptedIndexes,
                poseData = emptyList(),
                reacquisitionAmbiguousIndexes = rejectedVisibleIndexes
            )
        )
        assertFalse(engine.isTargetLockLost())

        // The ambiguity consumes only the existing one-frame miss tolerance.
        assertEquals(0, engine.targetMlKitIndexForFrame(listOf(original), setOf(0), emptyList()))
        assertFalse(engine.isTargetLockLost())
    }

    @Test
    fun distantRejectedVisibleFaceDoesNotBlockLockedTargetMatch() {
        val engine = FaceValidationEngine()
        val original = face(100f, 100f, 220f, 220f)
        // A similarly boundary-rejected face is visible but geometrically distant.
        val distantRejectedFace = face(500f, 100f, 820f, 220f)

        repeat(2) {
            assertEquals(null, engine.targetMlKitIndexForFrame(listOf(original), setOf(0), emptyList()))
        }
        assertEquals(0, engine.targetMlKitIndexForFrame(listOf(original), setOf(0), emptyList()))
        val lockedGeneration = engine.trackingGeneration()

        val validation = engine.validateMlKitFrameDetailed(
            listOf(original, distantRejectedFace),
            frameWidth = 640,
            frameHeight = 480
        )
        assertEquals(setOf(0), validation.acceptedIndexes)
        val rejectedVisibleIndexes = engine.reacquisitionAmbiguousIndexes(
            listOf(original, distantRejectedFace),
            validation,
            frameWidth = 640,
            frameHeight = 480
        )
        assertEquals(setOf(1), rejectedVisibleIndexes)
        assertEquals(
            0,
            engine.targetMlKitIndexForFrame(
                candidates = listOf(original, distantRejectedFace),
                acceptedIndexes = validation.acceptedIndexes,
                poseData = emptyList(),
                reacquisitionAmbiguousIndexes = rejectedVisibleIndexes
            )
        )
        assertFalse(engine.isTargetLockLost())
        assertEquals(lockedGeneration, engine.trackingGeneration())
    }

    @Test
    fun lockedTargetRejectsStrongMatchWhenSecondFaceIsJustBelowStrongThreshold() {
        val engine = FaceValidationEngine()
        val original = face(100f, 100f, 220f, 220f)
        // Relative to the original 120x120 box, these produce IoU values
        // of approximately 0.38 and 0.30 respectively. The second candidate
        // is below the 0.35 continuation threshold but remains plausible.
        val barelyStrongMatch = face(154f, 100f, 274f, 220f)
        val nearThresholdCompetitor = face(165f, 100f, 285f, 220f)

        repeat(2) {
            assertEquals(null, engine.targetMlKitIndexForFrame(listOf(original), setOf(0), emptyList()))
        }
        assertEquals(0, engine.targetMlKitIndexForFrame(listOf(original), setOf(0), emptyList()))
        val lockedGeneration = engine.trackingGeneration()

        assertEquals(
            null,
            engine.targetMlKitIndexForFrame(
                candidates = listOf(barelyStrongMatch, nearThresholdCompetitor),
                acceptedIndexes = setOf(0, 1),
                poseData = emptyList()
            )
        )
        assertFalse(engine.isTargetLockLost())
        assertEquals(lockedGeneration, engine.trackingGeneration())

        // A clear frame resets the one-frame miss tolerance before checking
        // the same ambiguous pair in reversed ML Kit candidate order.
        assertEquals(0, engine.targetMlKitIndexForFrame(listOf(original), setOf(0), emptyList()))
        assertFalse(engine.isTargetLockLost())
        assertEquals(lockedGeneration, engine.trackingGeneration())

        // Candidate order must not affect the ambiguity decision.
        assertEquals(
            null,
            engine.targetMlKitIndexForFrame(
                candidates = listOf(nearThresholdCompetitor, barelyStrongMatch),
                acceptedIndexes = setOf(0, 1),
                poseData = emptyList()
            )
        )
        assertFalse(engine.isTargetLockLost())
    }

    @Test
    fun rejectedNearThresholdFaceAlsoMakesStrongLockedMatchAmbiguous() {
        val engine = FaceValidationEngine()
        val original = face(100f, 100f, 220f, 220f)
        val barelyStrongMatch = face(154f, 100f, 274f, 220f)
        // This oversized, partly off-frame box has about 0.23 IoU with the
        // locked box and visible-area ratio below the 0.45 boundary gate.
        val rejectedCompetitor = face(-300f, 100f, 220f, 220f)

        repeat(2) {
            assertEquals(null, engine.targetMlKitIndexForFrame(listOf(original), setOf(0), emptyList()))
        }
        assertEquals(0, engine.targetMlKitIndexForFrame(listOf(original), setOf(0), emptyList()))
        val lockedGeneration = engine.trackingGeneration()

        val validation = engine.validateMlKitFrameDetailed(
            listOf(barelyStrongMatch, rejectedCompetitor),
            frameWidth = 640,
            frameHeight = 480
        )
        assertEquals(setOf(0), validation.acceptedIndexes)
        val rejectedIndexes = engine.reacquisitionAmbiguousIndexes(
            listOf(barelyStrongMatch, rejectedCompetitor),
            validation,
            frameWidth = 640,
            frameHeight = 480
        )
        assertEquals(setOf(1), rejectedIndexes)

        assertEquals(
            null,
            engine.targetMlKitIndexForFrame(
                candidates = listOf(barelyStrongMatch, rejectedCompetitor),
                acceptedIndexes = validation.acceptedIndexes,
                poseData = emptyList(),
                reacquisitionAmbiguousIndexes = rejectedIndexes
            )
        )
        assertFalse(engine.isTargetLockLost())
        assertEquals(lockedGeneration, engine.trackingGeneration())
    }

    @Test
    fun lockedTargetReturnsUnknownWhenMultipleFacesMatchItsBox() {
        val engine = FaceValidationEngine()
        val original = face(100f, 100f, 220f, 220f)
        val overlapping = face(110f, 100f, 230f, 220f)

        repeat(2) {
            assertEquals(null, engine.targetMlKitIndexForFrame(listOf(original), setOf(0), emptyList()))
        }
        assertEquals(0, engine.targetMlKitIndexForFrame(listOf(original), setOf(0), emptyList()))

        // Both accepted candidates overlap the old target above the IoU threshold.
        // The engine must not guess which one is the monitored person.
        assertEquals(
            null,
            engine.targetMlKitIndexForFrame(
                candidates = listOf(original, overlapping),
                acceptedIndexes = setOf(0, 1),
                poseData = emptyList()
            )
        )
        assertFalse(engine.isTargetLockLost())

        // One ambiguous frame consumes the existing single-miss tolerance.
        // A clear continuation of the original target can still recover the lock.
        assertEquals(0, engine.targetMlKitIndexForFrame(listOf(original), setOf(0), emptyList()))
        assertFalse(engine.isTargetLockLost())
    }

    @Test
    fun lockedFaceRemainsTargetWhenContoursTemporarilyDisappear() {
        val engine = FaceValidationEngine()
        val original = face(100f, 100f, 220f, 220f)
        val competitor = face(360f, 100f, 480f, 220f)
        val completePose = MlKitFacePose(
            eulerXDegrees = 0f,
            eulerYDegrees = 0f,
            eulerZDegrees = 0f,
            leftEyeContour = List(6) { MlKitFacePoint(120f + it, 140f) },
            rightEyeContour = List(6) { MlKitFacePoint(180f + it, 140f) },
            leftEyeCenterFromContour = true,
            rightEyeCenterFromContour = true,
            uprightOrderValid = true
        )
        val incompletePose = completePose.copy(
            leftEyeContour = emptyList(),
            rightEyeContour = emptyList()
        )

        repeat(2) {
            assertEquals(
                null,
                engine.targetMlKitIndexForFrame(
                    candidates = listOf(original),
                    acceptedIndexes = setOf(0),
                    poseData = listOf(completePose),
                    requireCompleteContours = true
                )
            )
        }
        assertEquals(
            0,
            engine.targetMlKitIndexForFrame(
                candidates = listOf(original),
                acceptedIndexes = setOf(0),
                poseData = listOf(completePose),
                requireCompleteContours = true
            )
        )

        // The locked person remains detected but temporarily loses both contours.
        // The box tracker keeps the same identity; contour completeness is diagnostic only.
        assertEquals(
            0,
            engine.targetMlKitIndexForFrame(
                candidates = listOf(original, competitor),
                acceptedIndexes = setOf(0, 1),
                poseData = listOf(incompletePose, completePose),
                requireCompleteContours = true
            )
        )

        // Once the original face's contours recover, the same identity is returned.
        assertEquals(
            0,
            engine.targetMlKitIndexForFrame(
                candidates = listOf(original, competitor),
                acceptedIndexes = setOf(0, 1),
                poseData = listOf(completePose, completePose),
                requireCompleteContours = true
            )
        )
    }

    @Test
    fun initialMultiFaceFrameDoesNotCreateCompetingTracksOrLockEitherFace() {
        val engine = FaceValidationEngine()
        val first = face(80f, 100f, 200f, 220f)
        val second = face(360f, 100f, 480f, 220f)

        repeat(3) {
            assertEquals(
                null,
                engine.targetMlKitIndexForFrame(
                    candidates = listOf(first, second),
                    acceptedIndexes = setOf(0, 1),
                    poseData = emptyList()
                )
            )
        }

        // Once the scene contains exactly one accepted face, acquisition starts
        // from a clean sequence and still requires three consecutive frames.
        assertEquals(null, engine.targetMlKitIndexForFrame(listOf(first), setOf(0), emptyList()))
        assertEquals(null, engine.targetMlKitIndexForFrame(listOf(first), setOf(0), emptyList()))
        assertEquals(0, engine.targetMlKitIndexForFrame(listOf(first), setOf(0), emptyList()))
    }

    @Test
    fun mlKitValidationRejectsInvalidFrameDimensions() {
        val result = FaceValidationEngine().validateMlKitFrameDetailed(
            candidates = listOf(face(0f, 0f, 100f, 100f)),
            frameWidth = 0,
            frameHeight = 480
        )

        assertTrue(result.acceptedIndexes.isEmpty())
        assertEquals("invalid_frame_dimensions", result.candidates.single().rejectionReason)
    }

    @Test
    fun lockedTargetDoesNotGuessWhenTwoFacesCrossItsPreviousBox() {
        val engine = FaceValidationEngine()
        val original = face(100f, 100f, 220f, 220f)
        val crossingFromLeft = face(60f, 100f, 180f, 220f)
        val crossingFromRight = face(140f, 100f, 260f, 220f)

        repeat(2) {
            assertEquals(null, engine.targetMlKitIndexForFrame(listOf(original), setOf(0), emptyList()))
        }
        assertEquals(0, engine.targetMlKitIndexForFrame(listOf(original), setOf(0), emptyList()))
        val lockedGeneration = engine.trackingGeneration()

        // Both crossing faces overlap the old target box with IoU above 0.20.
        // Even though neither should be selected by candidate order, the engine
        // must report UNKNOWN rather than guessing which person is the original.
        assertEquals(
            null,
            engine.targetMlKitIndexForFrame(
                candidates = listOf(crossingFromLeft, crossingFromRight),
                acceptedIndexes = setOf(0, 1),
                poseData = emptyList()
            )
        )
        assertFalse(engine.isTargetLockLost())
        assertEquals(lockedGeneration, engine.trackingGeneration())

        // Reverse ML Kit's candidate order on the next ambiguous frame. The
        // second consecutive ambiguous observation loses the old geometric lock;
        // it must not silently transfer the lock to either crossing face.
        assertEquals(
            null,
            engine.targetMlKitIndexForFrame(
                candidates = listOf(crossingFromRight, crossingFromLeft),
                acceptedIndexes = setOf(0, 1),
                poseData = emptyList()
            )
        )
        assertTrue(engine.isTargetLockLost())
        assertTrue(engine.trackingGeneration() > lockedGeneration)
    }

    @Test
    fun lockedTargetSurvivesModeratePositionAndScaleVariation() {
        val engine = FaceValidationEngine()
        val original = face(100f, 100f, 220f, 220f)

        repeat(2) {
            assertEquals(null, engine.targetMlKitIndexForFrame(listOf(original), setOf(0), emptyList()))
        }
        assertEquals(0, engine.targetMlKitIndexForFrame(listOf(original), setOf(0), emptyList()))

        // The same face shifts modestly and its detected box grows. The overlap
        // remains above the locked-track threshold, so tracking must continue.
        val shiftedAndScaled = face(125f, 115f, 265f, 255f)
        assertEquals(
            0,
            engine.targetMlKitIndexForFrame(listOf(shiftedAndScaled), setOf(0), emptyList())
        )

        // A rolled-face bounding box can become broader/taller without a camera
        // coordinate-space change. A centered 170px box still overlaps strongly.
        val rolledFaceBox = face(110f, 100f, 280f, 270f)
        assertEquals(
            0,
            engine.targetMlKitIndexForFrame(listOf(rolledFaceBox), setOf(0), emptyList())
        )
        assertFalse(engine.isTargetLockLost())
    }

}
