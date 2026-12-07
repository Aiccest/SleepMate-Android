
import java.net.URL
import java.security.MessageDigest

plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.plugin.compose")
}

val targetAbis = providers.gradleProperty("targetAbi").orNull ?: "arm64-v8a"

val yuNetModelDirectory = layout.buildDirectory.dir("generated/yunet-assets")
val downloadYuNetModel by tasks.registering {
    val modelFile = yuNetModelDirectory.map { it.file("face_detection_yunet_2026may.onnx") }
    outputs.file(modelFile)
    doLast {
        val output = modelFile.get().asFile
        if (!output.exists() || output.length() != 229738L) {
            output.parentFile.mkdirs()
            val source = URL("https://media.githubusercontent.com/media/opencv/opencv_zoo/47534e27c9851bb1128ccc0102f1145e27f23f98/models/face_detection_yunet/face_detection_yunet_2026may.onnx")
            source.openConnection().apply { setConnectTimeout(30000); setReadTimeout(60000) }.getInputStream().use { input ->
                output.outputStream().use { fileOutput -> input.copyTo(fileOutput) }
            }
        }
        val digest = MessageDigest.getInstance("SHA-256")
            .digest(output.readBytes()).joinToString("") { "%02x".format(it) }
        check(output.length() == 229738L && digest == "ebafce4e3c118d6554634be5c27ab333b4c047a9a8c3faf1d7cf93101c22f0f0") {
            "YuNet model checksum/size verification failed"
        }
    }
}

android {
    namespace = "com.sleepmate.app"
    compileSdk = 37
    defaultConfig {
        applicationId = "com.sleepmate.app"
        minSdk = 28
        targetSdk = 33
        ndk {
            // Release targets 64-bit ARM phones only.
            abiFilters += targetAbis.split(",").map { it.trim() }
        }
        versionCode = 5
        versionName = "1.3.1"
    }
    signingConfigs {
        create("release") {
            val keystorePath = System.getenv("SLEEPMATE_STORE_FILE")
            storeFile = if (keystorePath.isNullOrBlank()) file("missing-release-keystore.jks") else file(keystorePath)
            storePassword = System.getenv("SLEEPMATE_STORE_PASSWORD")
            keyAlias = System.getenv("SLEEPMATE_KEY_ALIAS")
            keyPassword = System.getenv("SLEEPMATE_KEY_PASSWORD")
        }
    }
    buildTypes {
        getByName("release") {
            signingConfig = signingConfigs.getByName("release")
            isMinifyEnabled = true
            isShrinkResources = false
            proguardFiles(getDefaultProguardFile("proguard-android-optimize.txt"), "proguard-rules.pro")
        }
    }
    sourceSets.getByName("main").assets.srcDir(yuNetModelDirectory)
    buildFeatures { compose = true }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
}

dependencies {
    implementation(platform("androidx.compose:compose-bom:2024.12.01"))
    implementation("androidx.activity:activity-compose:1.10.0")
    implementation("androidx.compose.ui:ui")
    implementation("androidx.compose.ui:ui-tooling-preview")
    implementation("androidx.compose.material3:material3")
    implementation("androidx.core:core-ktx:1.15.0")
    implementation("androidx.lifecycle:lifecycle-runtime-ktx:2.8.7")
    implementation("androidx.lifecycle:lifecycle-service:2.8.7")
    implementation("androidx.camera:camera-core:1.4.1")
    implementation("androidx.camera:camera-camera2:1.4.1")
    implementation("androidx.camera:camera-lifecycle:1.4.1")
    implementation("com.google.mlkit:face-detection:16.1.7")
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.32.0")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.9.0")
    debugImplementation("androidx.compose.ui:ui-tooling")
}

tasks.named("preBuild").configure { dependsOn(downloadYuNetModel) }
