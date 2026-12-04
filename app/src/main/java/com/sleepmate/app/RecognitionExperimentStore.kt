package com.sleepmate.app

import android.content.Context
import androidx.exifinterface.media.ExifInterface
import java.io.File
import java.util.Properties

internal enum class SampleEyeLabel(val storedValue: String, val displayName: String) {
    OPEN("OPEN", "睁开"),
    CLOSED("CLOSED", "闭合"),
    UNCERTAIN("UNCERTAIN", "无法确认");

    companion object {
        fun fromStored(value: String?): SampleEyeLabel =
            entries.firstOrNull { it.storedValue == value } ?: UNCERTAIN
    }
}

internal enum class SampleLightingCondition(val storedValue: String, val displayName: String) {
    DARK("DARK", "暗光"),
    BRIGHT("BRIGHT", "强光"),
    BACKLIT("BACKLIT", "逆光"),
    NORMAL("NORMAL", "正常光"),
    OTHER("OTHER", "其他");

    companion object {
        fun fromStored(value: String?): SampleLightingCondition =
            entries.firstOrNull { it.storedValue == value } ?: OTHER
    }
}

internal data class RecognitionExperimentSample(
    val id: String,
    val imageFile: File,
    val capturedAtMillis: Long,
    val rotationDegrees: Int,
    val lightingCondition: SampleLightingCondition,
    val leftEye: SampleEyeLabel,
    val rightEye: SampleEyeLabel,
    val annotated: Boolean
)

/**
 * Samples are kept in app-internal storage (filesDir), never in shared media,
 * MediaStore, cloud storage, or the normal SleepMate log.
 */
internal class RecognitionExperimentStore(context: Context) {
    private val directory = File(context.filesDir, DIRECTORY_NAME)

    fun createCaptureFile(): File {
        if (!directory.exists() && !directory.mkdirs()) {
            throw IllegalStateException("无法创建实验样本目录")
        }
        val id = "sample_${System.currentTimeMillis()}_${(0..9999).random().toString().padStart(4, '0')}"
        return File(directory, "$id.jpg")
    }

    fun registerCapture(
        imageFile: File,
        rotationDegrees: Int,
        lightingCondition: SampleLightingCondition
    ): RecognitionExperimentSample {
        require(imageFile.isFile && imageFile.length() > 0L) { "采集照片为空" }
        val id = imageFile.nameWithoutExtension
        val properties = Properties().apply {
            setProperty("capturedAtMillis", System.currentTimeMillis().toString())
            val exifRotation = runCatching { ExifInterface(imageFile).rotationDegrees }
                .getOrDefault(rotationDegrees)
            setProperty("rotationDegrees", exifRotation.toString())
            setProperty("lightingCondition", lightingCondition.storedValue)
            setProperty("leftEye", SampleEyeLabel.UNCERTAIN.storedValue)
            setProperty("rightEye", SampleEyeLabel.UNCERTAIN.storedValue)
            setProperty("annotated", "false")
        }
        writeProperties(id, properties)
        return readSample(imageFile, properties)
    }

    fun listSamples(): List<RecognitionExperimentSample> {
        if (!directory.exists()) return emptyList()
        return directory.listFiles()
            ?.filter { it.isFile && it.extension.equals("jpg", ignoreCase = true) }
            ?.mapNotNull { image ->
                runCatching {
                    val properties = readProperties(image.nameWithoutExtension)
                    readSample(image, properties)
                }.getOrNull()
            }
            ?.sortedByDescending { it.capturedAtMillis }
            ?: emptyList()
    }

    fun saveLabels(
        id: String,
        leftEye: SampleEyeLabel,
        rightEye: SampleEyeLabel,
        lightingCondition: SampleLightingCondition
    ) {
        require(id.matches(Regex("sample_[A-Za-z0-9_]+"))) { "无效样本编号" }
        val image = File(directory, "$id.jpg")
        require(image.isFile) { "样本不存在" }
        val properties = readProperties(id)
        properties.setProperty("leftEye", leftEye.storedValue)
        properties.setProperty("rightEye", rightEye.storedValue)
        properties.setProperty("lightingCondition", lightingCondition.storedValue)
        properties.setProperty("annotated", "true")
        writeProperties(id, properties)
    }

    fun deleteAll(): Int {
        if (!directory.exists()) return 0
        val files = directory.listFiles() ?: return 0
        var deleted = 0
        files.forEach { if (it.isFile && it.delete()) deleted++ }
        return deleted
    }

    private fun readProperties(id: String): Properties {
        val file = File(directory, "$id.properties")
        return Properties().apply {
            if (file.isFile) file.inputStream().use(::load)
        }
    }

    private fun writeProperties(id: String, properties: Properties) {
        if (!directory.exists() && !directory.mkdirs()) {
            throw IllegalStateException("无法创建实验标注目录")
        }
        File(directory, "$id.properties").outputStream().use {
            properties.store(it, "SleepMate local recognition experiment sample")
        }
    }

    private fun readSample(image: File, properties: Properties) = RecognitionExperimentSample(
        id = image.nameWithoutExtension,
        imageFile = image,
        capturedAtMillis = properties.getProperty("capturedAtMillis")?.toLongOrNull()
            ?: image.lastModified(),
        rotationDegrees = properties.getProperty("rotationDegrees")?.toIntOrNull() ?: 0,
        lightingCondition = SampleLightingCondition.fromStored(properties.getProperty("lightingCondition")),
        leftEye = SampleEyeLabel.fromStored(properties.getProperty("leftEye")),
        rightEye = SampleEyeLabel.fromStored(properties.getProperty("rightEye")),
        annotated = properties.getProperty("annotated") == "true"
    )

    private companion object {
        const val DIRECTORY_NAME = "recognition_experiment_samples"
    }
}
