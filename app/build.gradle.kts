
import java.net.URL

plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.plugin.compose")
}

val targetAbis = providers.gradleProperty("targetAbi").orNull ?: "arm64-v8a"
val generatedEyeAssets = layout.buildDirectory.dir("generated/openClosedEyeAssets")

val prepareOpenClosedEyeModel by tasks.registering {
    outputs.dir(generatedEyeAssets)
    doLast {
        val assetDir = generatedEyeAssets.get().asFile
        val packagedModel = assetDir.resolve("open_closed_eye.tflite")
        if (packagedModel.isFile && packagedModel.length() > 0L) return@doLast

        val archive = temporaryDir.resolve("open-closed-eye-resources.tar.gz")
        val extracted = temporaryDir.resolve("open-closed-eye-resources").apply { mkdirs() }
        val modelArchiveUrl = "https://s3.ap-northeast-2.wasabisys.com/pinto-model-zoo/192_open-closed-eye-0001/resources.tar.gz"
        URL(modelArchiveUrl).openConnection().apply {
            connectTimeout = 30_000
            readTimeout = 90_000
        }.getInputStream().use { input ->
            archive.outputStream().use { output -> input.copyTo(output) }
        }

        project.ant.invokeMethod(
            "untar",
            mapOf("src" to archive.absolutePath, "dest" to extracted.absolutePath, "compression" to "gzip")
        )

        val candidates = extracted.walkTopDown()
            .filter { it.isFile && it.extension.equals("tflite", ignoreCase = true) }
            .toList()
        val selectedModel = candidates.firstOrNull {
            it.name.contains("float32", ignoreCase = true) || it.parentFile?.name?.contains("FP32", ignoreCase = true) == true
        } ?: candidates.minByOrNull { it.length() }
            ?: throw GradleException("The Open-Closed Eye model archive contains no .tflite model.")

        assetDir.mkdirs()
        selectedModel.copyTo(packagedModel, overwrite = true)
        logger.lifecycle("Prepared Open-Closed Eye TFLite model: ${selectedModel.relativeTo(extracted)} (${packagedModel.length()} bytes)")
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
    sourceSets.getByName("main").assets.srcDir(generatedEyeAssets)
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
}

tasks.named("preBuild").configure {
    dependsOn(prepareOpenClosedEyeModel)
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
