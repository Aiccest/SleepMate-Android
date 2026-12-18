package com.sleepmate.app

import androidx.camera.core.Preview
import androidx.camera.view.transform.OutputTransform
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.asStateFlow

/**
 * Process-local handoff between the experiment screen and the service-owned
 * formal camera session. It carries presentation only; it never changes the
 * protection-enabled or service-running state.
 */
@androidx.annotation.OptIn(markerClass = [androidx.camera.view.TransformExperimental::class])
internal data class ExperimentRecognitionFrame(
    val timestampNs: Long,
    val sourceTransform: OutputTransform?,
    val targetFace: MlKitFaceBox?,
    val diagnostic: String,
    val exposureDiagnostic: String
)

internal object RecognitionExperimentBridge {
    private val mutableSurfaceProvider = MutableStateFlow<Preview.SurfaceProvider?>(null)
    private val mutableFrame = MutableStateFlow<ExperimentRecognitionFrame?>(null)
    private val mutableStatus = MutableStateFlow("等待实验页请求正式摄像头识别流程")

    val surfaceProvider = mutableSurfaceProvider.asStateFlow()
    val frame = mutableFrame.asStateFlow()
    val status = mutableStatus.asStateFlow()

    fun attachSurfaceProvider(provider: Preview.SurfaceProvider?) {
        mutableSurfaceProvider.value = provider
    }

    fun publishFrame(frame: ExperimentRecognitionFrame) {
        mutableFrame.value = frame
        mutableStatus.value = "正式摄像头识别流程运行中"
    }

    fun publishStatus(value: String) {
        mutableStatus.value = value
    }

    fun clearFrame() {
        mutableFrame.value = null
    }
}
