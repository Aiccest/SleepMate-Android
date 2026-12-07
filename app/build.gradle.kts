
import java.net.URL
import java.security.MessageDigest

plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.plugin.compose")
}

val targetAbis = providers.gradleProperty("targetAbi").orNull ?: "arm64-v8a"
val generatedMediaPipeAssets = layout.buildDirectory.dir("generated/mediaPipeFaceAssets")

val prepareMediaPipeFaceModel by tasks.registering {
    val modelFile = generatedMediaPipeAssets.map { it.file("blaze_face_short_range.tflite") }
    outputs.file(modelFile)
    doLast {
        val destination = modelFile.get().asFile
        val expectedSha256 = "b4578f35940bf5a1a655214a1cce5cab13eba73c1297cd78e1a04c2380b0152f"
        fun sha256(file: java.io.File): String =
            MessageDigest.getInstance("SHA-256").digest(file.readBytes())
                .joinToString("") { byte -> "%02x".format(byte.toInt() and 0xff) }

        if (!destination.isFile || destination.length() < 100_000L || sha256(destination) != expectedSha256) {
            destination.parentFile.mkdirs()
            destination.delete()
            val modelUrl = "https://huggingface.co/litert-community/MediaPipe-FaceDetector-BlazeFace-Short-Range/resolve/main/blaze_face_short_range.tflite?download=true"
            URL(modelUrl).openConnection().apply {
                connectTimeout = 30_000
                readTimeout = 90_000
                useCaches = false
            }.getInputStream().use { input ->
                destination.outputStream().use { output -> input.copyTo(output) }
            }
        }
        if (destination.length() < 100_000L || sha256(destination) != expectedSha256) {
            throw GradleException("MediaPipe BlazeFace model download failed SHA-256 validation.")
        }
        logger.lifecycle("Prepared MediaPipe BlazeFace short-range model (${destination.length()} bytes; SHA-256 verified)")
    }
}

android {
    namespace = "com.sleepmate.app"
    compileSdk = 37
    ndkVersion = "27.2.12479018"
    externalNativeBuild {
        cmake { path = file("src/main/cpp/CMakeLists.txt"); version = "3.22.1" }
    }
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
        externalNativeBuild {
            cmake { cppFlags += listOf("-std=c++11") }
        }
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
    buildFeatures { compose = true }
    sourceSets.getByName("main").assets.srcDir(generatedMediaPipeAssets.get().asFile)
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
}

tasks.named("preBuild").configure {
    dependsOn(prepareMediaPipeFaceModel)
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
    implementation("org.tensorflow:tensorflow-lite:2.16.1")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.9.0")
    debugImplementation("androidx.compose.ui:ui-tooling")
}
