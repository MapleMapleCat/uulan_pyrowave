import java.util.Properties

plugins {
    alias(libs.plugins.android.application)
    alias(libs.plugins.kotlin.compose)
}

// The app's own version (version.properties next to settings.gradle.kts), released with
// android-v* tags independently of the desktop apps. versionCode = major * 10000 + minor * 100
// + patch: it only ever grows, as Android requires of an update.
val appVersion: Triple<Int, Int, Int> = run {
    val file = rootProject.file("version.properties")
    val props = Properties().apply { file.inputStream().use { load(it) } }
    val name = props.getProperty("versionName")?.trim() ?: throw GradleException("$file: no versionName")
    val (major, minor, patch) = Regex("(\\d{1,4})\\.(\\d{1,2})\\.(\\d{1,2})").matchEntire(name)?.destructured
        ?: throw GradleException("$file: versionName must be major.minor.patch, minor and patch below 100: $name")
    Triple(major.toInt(), minor.toInt(), patch.toInt())
}

// Release key: Android only installs an update signed with the same key as the installed
// app, so every release has to be signed with this one key (the debug key differs per
// machine). From the environment (CI, the ANDROID_KEYSTORE* secrets), else keystore.properties
// next to settings.gradle.kts, else ~/uulan-android-release.properties (where the key was
// made); without it the release APK is left unsigned instead of being signed with a debug key.
val releaseKey = run {
    val props = Properties()
    listOf(rootProject.file("keystore.properties"), File(System.getProperty("user.home"), "uulan-android-release.properties"))
        .firstOrNull { it.isFile }?.inputStream()?.use { props.load(it) }
    fun value(env: String, prop: String) = System.getenv(env)?.takeIf { it.isNotBlank() } ?: props.getProperty(prop)
    val file = value("UULAN_ANDROID_KEYSTORE", "storeFile")
    file?.let {
        mapOf(
            "storeFile" to it,
            "storePassword" to value("UULAN_ANDROID_KEYSTORE_PASSWORD", "storePassword"),
            "keyAlias" to value("UULAN_ANDROID_KEY_ALIAS", "keyAlias"),
            "keyPassword" to value("UULAN_ANDROID_KEY_PASSWORD", "keyPassword"),
        )
    }
}

android {
    namespace = "com.uulan.app"
    compileSdk {
        version = release(37) {
            minorApiLevel = 2
        }
    }

    defaultConfig {
        // The app's identity on devices and in stores: it can never change once published.
        // Same reverse domain as the desktop apps (io.github.jizizr.uulan); the Kotlin package
        // (namespace) is separate and stays com.uulan.app.
        applicationId = "io.github.jizizr.uulan"
        minSdk = 26
        targetSdk = 35
        versionCode = appVersion.first * 10000 + appVersion.second * 100 + appVersion.third
        val nightlySha = System.getenv("UULAN_NIGHTLY_SHA")?.trim()?.takeIf { it.isNotEmpty() }
        versionName = buildString {
            append("${appVersion.first}.${appVersion.second}.${appVersion.third}")
            if (nightlySha != null) append("-nightly ($nightlySha)")
        }
        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
        ndk {
            abiFilters += listOf("arm64-v8a", "x86_64")
        }
    }

    signingConfigs {
        if (releaseKey != null) {
            create("release") {
                storeFile = rootProject.file(releaseKey.getValue("storeFile")!!)
                storePassword = releaseKey["storePassword"]
                keyAlias = releaseKey["keyAlias"]
                keyPassword = releaseKey["keyPassword"]
            }
        }
    }

    buildTypes {
        release {
            // R8: without it the whole of Compose and miuix is packed, used or not.
            isMinifyEnabled = true
            isShrinkResources = true
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro",
            )
            signingConfig = if (releaseKey != null) signingConfigs.getByName("release") else null
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    buildFeatures {
        compose = true
        buildConfig = true
    }

    packaging {
        jniLibs {
            // The Rust libraries compressed: the APK is downloaded from GitHub as it is, no store
            // packs it for the way.
            useLegacyPackaging = true
        }
    }
}

dependencies {
    implementation(libs.androidx.core.ktx)
    implementation(libs.androidx.activity.compose)
    implementation(libs.androidx.lifecycle.runtime.ktx)
    implementation(libs.kotlinx.coroutines.android)

    implementation(libs.miuix.ui)
    implementation(libs.miuix.preference)
    implementation(libs.miuix.icons.symbol)

    testImplementation(libs.junit)
    testImplementation(libs.org.json)
}
