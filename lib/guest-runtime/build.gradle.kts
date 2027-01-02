import org.jetbrains.kotlin.gradle.ExperimentalWasmDsl

plugins {
    alias(libs.plugins.kotlinMultiplatform)
    `maven-publish`
}

group = property("GROUP").toString()
version = providers.gradleProperty("VERSION")
    .orElse(providers.environmentVariable("NANOWASM_KMP_VERSION"))
    .orElse("0.1.7")
    .get()

kotlin {
    @OptIn(ExperimentalWasmDsl::class)
    wasmWasi {
        nodejs()
    }

    sourceSets.wasmWasiMain.dependencies {
        api(libs.kotlin.coroutines.core)
        api(libs.kotlin.serialization.cbor)
        api(libs.kotlinx.io.core)
    }
}
