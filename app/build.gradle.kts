plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.plugin.compose")
}

val targetAbis = providers.gradleProperty("targetAbi").orNull ?: "arm64-v8a"

android {
    namespace = "com.sleepmate.app"
    compileSdk = 37
    defaultConfig {
        applicationId = "com.sleepmate.app"
        minSdk = 23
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
            // Android 6 (API 23) requires the legacy v1/JAR signature scheme.
            // Keep v2 enabled as well for newer Android versions.
            enableV1Signing = true
            enableV2Signing = true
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
    implementation("androidx.camera:camera-view:1.4.1")
    implementation("com.google.mlkit:face-detection:16.1.7")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.9.0")
    debugImplementation("androidx.compose.ui:ui-tooling")
}
