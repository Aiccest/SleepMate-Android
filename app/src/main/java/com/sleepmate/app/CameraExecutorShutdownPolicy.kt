package com.sleepmate.app

/**
 * CameraX may still deliver analyzer callbacks while a lifecycle-bound use case
 * is detaching. Keep its executor alive until the binding is confirmed detached
 * and every callback already admitted to ML Kit has completed.
 */
internal fun shouldShutdownCameraExecutor(
    detectorClosing: Boolean,
    inFlightDetectorTasks: Int,
    cameraAnalysisDetached: Boolean
): Boolean = detectorClosing && inFlightDetectorTasks == 0 && cameraAnalysisDetached

/**
 * A destroyed LifecycleOwner also detaches its CameraX use cases. A provider
 * query returning false is an independent confirmation when explicit unbind fails.
 */
internal fun isCameraAnalysisDetached(
    unbindSucceeded: Boolean,
    providerReportsDetached: Boolean
): Boolean = unbindSucceeded || providerReportsDetached
