pluginManagement {
    includeBuild("gradle-plugin")
    repositories {
        google()
        mavenCentral()
        gradlePluginPortal()
    }
}

dependencyResolutionManagement {
    @Suppress("UnstableApiUsage")
    repositories {
        google()
        mavenCentral()
    }
}

plugins {
    id("org.gradle.toolchains.foojay-resolver-convention") version "1.0.0"
}

rootProject.name = "nanowasm-kmp"

include(":lib")
include(":lib:worker")
include(":lib:guest-runtime")

enableFeaturePreview("TYPESAFE_PROJECT_ACCESSORS")
