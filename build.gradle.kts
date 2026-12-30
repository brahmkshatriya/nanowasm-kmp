import org.gradle.api.provider.Provider
import org.gradle.api.publish.PublishingExtension
import org.gradle.api.publish.maven.MavenPublication
import org.gradle.api.tasks.bundling.Jar
import org.gradle.kotlin.dsl.configure
import org.gradle.kotlin.dsl.register
import org.gradle.kotlin.dsl.withType

plugins {
    alias(libs.plugins.kotlinMultiplatform) apply false
    alias(libs.plugins.androidKMPLibrary) apply false
    alias(libs.plugins.kotlinSerialization) apply false
}

val nanowasmMavenRepository = providers.gradleProperty("nanowasmMavenRepository")
    .orElse(providers.environmentVariable("NANOWASM_MAVEN_REPOSITORY"))
val nanowasmScmUrl = providers.gradleProperty("nanowasmScmUrl")
    .orElse("https://github.com/brahmkshatriya/nanowasm-kmp")

fun MavenPublication.configureNanoWasmPom(
    moduleName: String,
    scmUrlProvider: Provider<String>,
) {
    pom {
        name.set("NanoWasm KMP $moduleName")
        description.set("Ultra-lean Kotlin Multiplatform WasmGC + EH runtime and tooling for $moduleName.")
        url.set(scmUrlProvider)
        licenses {
            license {
                name.set("The Apache License, Version 2.0")
                url.set("https://www.apache.org/licenses/LICENSE-2.0.txt")
                distribution.set("repo")
            }
        }
        developers {
            developer {
                id.set("brahmkshatriya")
                name.set("Shivam Brahmkshatriya")
                url.set("https://github.com/brahmkshatriya")
            }
        }
        scm {
            val scmUrl = scmUrlProvider.get()
            val scmGitUrl = if (scmUrl.endsWith(".git")) scmUrl else "$scmUrl.git"
            url.set(scmGitUrl)
            connection.set("scm:git:$scmGitUrl")
            developerConnection.set("scm:git:$scmGitUrl")
        }
    }
}

subprojects {
    pluginManager.withPlugin("maven-publish") {
        val emptyJavadocJar = tasks.register<Jar>("emptyJavadocJar") {
            description = "Creates an empty Javadoc JAR for Maven publication metadata."
            archiveClassifier.set("javadoc")
        }
        val moduleName = project.name
        extensions.configure<PublishingExtension> {
            if (nanowasmMavenRepository.isPresent) {
                repositories.maven {
                    name = "NanoWasm"
                    url = file(nanowasmMavenRepository.get()).toURI()
                }
            }
            publications.withType<MavenPublication>().configureEach {
                artifact(emptyJavadocJar)
                configureNanoWasmPom(moduleName, nanowasmScmUrl)
            }
        }
    }
}

tasks.register("publishNanoWasmCommonToMavenRepository") {
    group = "publishing"
    description = "Publish architecture-neutral KMP/JVM/Web/WASI metadata and Gradle plugins."
    dependsOn(
        ":lib:publishKotlinMultiplatformPublicationToNanoWasmRepository",
        ":lib:publishJvmPublicationToNanoWasmRepository",
        ":lib:publishWasmJsPublicationToNanoWasmRepository",
        ":lib:worker:publishKotlinMultiplatformPublicationToNanoWasmRepository",
        ":lib:worker:publishJvmPublicationToNanoWasmRepository",
        ":lib:worker:publishWasmJsPublicationToNanoWasmRepository",
        ":lib:guest-runtime:publishKotlinMultiplatformPublicationToNanoWasmRepository",
        ":lib:guest-runtime:publishWasmWasiPublicationToNanoWasmRepository",
    )
    dependsOn(gradle.includedBuild("gradle-plugin").task(":publishAllPublicationsToNanoWasmRepository"))
}

tasks.register("publishNanoWasmAndroidToMavenRepository") {
    group = "publishing"
    description = "Publish the Android AARs with both supported Android ABIs."
    dependsOn(
        ":lib:publishAndroidPublicationToNanoWasmRepository",
        ":lib:worker:publishAndroidPublicationToNanoWasmRepository",
    )
}

tasks.register("publishNanoWasmLinuxX64ToMavenRepository") {
    group = "publishing"
    description = "Publish Linux x64 and its JVM Linux x64 runtime classifier."
    dependsOn(
        ":lib:publishLinuxX64PublicationToNanoWasmRepository",
        ":lib:worker:publishLinuxX64PublicationToNanoWasmRepository",
        ":lib:copyJvmLinuxX64ClassifierToNanoWasmRepository",
    )
}

tasks.register("publishNanoWasmLinuxArm64ToMavenRepository") {
    group = "publishing"
    description = "Publish Linux ARM64 and its JVM Linux ARM64 runtime classifier."
    dependsOn(
        ":lib:publishLinuxArm64PublicationToNanoWasmRepository",
        ":lib:worker:publishLinuxArm64PublicationToNanoWasmRepository",
        ":lib:copyJvmLinuxArm64ClassifierToNanoWasmRepository",
    )
}

tasks.register("publishNanoWasmWindowsX64ToMavenRepository") {
    group = "publishing"
    description = "Publish Windows x64 on a native Windows runner."
    dependsOn(
        ":lib:publishMingwX64PublicationToNanoWasmRepository",
        ":lib:worker:publishMingwX64PublicationToNanoWasmRepository",
    )
}

tasks.register("publishNanoWasmMacosArm64ToMavenRepository") {
    group = "publishing"
    description = "Publish macOS ARM64 on an Apple Silicon runner."
    dependsOn(
        ":lib:publishMacosArm64PublicationToNanoWasmRepository",
        ":lib:worker:publishMacosArm64PublicationToNanoWasmRepository",
    )
}

tasks.register("publishNanoWasmIosArm64ToMavenRepository") {
    group = "publishing"
    description = "Publish iOS ARM64 on an Apple Silicon macOS runner."
    dependsOn(
        ":lib:publishIosArm64PublicationToNanoWasmRepository",
        ":lib:worker:publishIosArm64PublicationToNanoWasmRepository",
    )
}

tasks.register("publishNanoWasmIosSimulatorArm64ToMavenRepository") {
    group = "publishing"
    description = "Publish iOS Simulator ARM64 on an Apple Silicon macOS runner."
    dependsOn(
        ":lib:publishIosSimulatorArm64PublicationToNanoWasmRepository",
        ":lib:worker:publishIosSimulatorArm64PublicationToNanoWasmRepository",
    )
}
