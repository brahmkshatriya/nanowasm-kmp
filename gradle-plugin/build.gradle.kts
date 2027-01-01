import org.gradle.api.publish.maven.MavenPublication
import org.gradle.language.jvm.tasks.ProcessResources
import java.io.File

plugins {
    `kotlin-dsl`
    `java-gradle-plugin`
    `maven-publish`
}

group = "dev.brahmkshatriya.nanowasm"
version = providers.gradleProperty("VERSION")
    .orElse(providers.environmentVariable("NANOWASM_KMP_VERSION"))
    .orElse("0.1.6")
    .get()

kotlin {
    jvmToolchain(21)
}

dependencies {
    implementation("org.jetbrains.kotlin:kotlin-gradle-plugin:2.5.0")
    compileOnly("org.jetbrains.kotlin:kotlin-compiler-embeddable:2.5.0")
    testImplementation(kotlin("test"))
}

java {
    withSourcesJar()
    withJavadocJar()
}

val osNameLower = System.getProperty("os.name").lowercase()
val osArchLower = System.getProperty("os.arch").lowercase()
val hostOsTag = when {
    "win" in osNameLower -> "windows"
    "mac" in osNameLower || "darwin" in osNameLower -> "macos"
    else -> "linux"
}
val hostArchTag = when (osArchLower) {
    "aarch64", "arm64" -> "aarch64"
    "x86_64", "amd64" -> "x86_64"
    else -> osArchLower
}
val prunerSuffix = if (hostOsTag == "windows") ".exe" else ""
val prebuiltPrunerFile = layout.projectDirectory.file(
    "src/main/resources/wasm-type-pruner/bin/$hostOsTag-$hostArchTag/wasm-type-pruner$prunerSuffix",
)

val buildBundledWasmTypePruner = tasks.register("buildBundledWasmTypePruner") {
    group = "build"
    description = "Builds and stages the host wasm-type-pruner executable into plugin resources."
    val cargoToml = layout.projectDirectory.file("src/main/resources/wasm-type-pruner/Cargo.toml")
    val cargoLock = layout.projectDirectory.file("src/main/resources/wasm-type-pruner/Cargo.lock")
    val mainRs = layout.projectDirectory.file("src/main/resources/wasm-type-pruner/main.rs")
    val prunerTempDir = layout.buildDirectory.dir("tmp/wasm-type-pruner-build")
    val repoRootDir = layout.projectDirectory.dir("..").asFile
    val osArch = "$hostOsTag-$hostArchTag"
    val outDirProvider = layout.buildDirectory.dir("generated/wasm-type-pruner-bin")

    onlyIf { !prebuiltPrunerFile.asFile.isFile }
    inputs.file(cargoToml)
    inputs.file(cargoLock)
    inputs.file(mainRs)
    outputs.dir(outDirProvider)

    doLast {
        val buildSrcDir = prunerTempDir.get().file("source").asFile.apply {
            deleteRecursively()
            mkdirs()
        }
        cargoToml.asFile.copyTo(File(buildSrcDir, "Cargo.toml"), overwrite = true)
        cargoLock.asFile.copyTo(File(buildSrcDir, "Cargo.lock"), overwrite = true)
        File(buildSrcDir, "src").mkdirs()
        mainRs.asFile.copyTo(File(buildSrcDir, "src/main.rs"), overwrite = true)

        val cargo = System.getenv("CARGO")?.takeIf(String::isNotBlank) ?: "cargo"
        val cargoTarget = prunerTempDir.get().file("target").asFile
        val pb = ProcessBuilder(
            cargo,
            "build",
            "--release",
            "--locked",
            "--manifest-path",
            File(buildSrcDir, "Cargo.toml").absolutePath,
        ).directory(repoRootDir).inheritIO()
        pb.environment()["CARGO_TARGET_DIR"] = cargoTarget.absolutePath
        val exitCode = pb.start().waitFor()
        if (exitCode != 0) {
            throw GradleException("Failed to build bundled wasm-type-pruner (exit $exitCode)")
        }
        val built = File(cargoTarget, "release/wasm-type-pruner$prunerSuffix")
        if (!built.isFile) {
            throw GradleException("Bundled wasm-type-pruner output not found: $built")
        }
        val dest = File(outDirProvider.get().asFile, "wasm-type-pruner/bin/$osArch/wasm-type-pruner$prunerSuffix")
        dest.parentFile.mkdirs()
        built.copyTo(dest, overwrite = true)
        dest.setExecutable(true)
    }
}

tasks.named<ProcessResources>("processResources") {
    if (!prebuiltPrunerFile.asFile.isFile) {
        from(buildBundledWasmTypePruner)
    }
}

gradlePlugin {
    plugins {
        create("nanowasmHost") {
            id = "dev.brahmkshatriya.nanowasm.host"
            implementationClass = "dev.brahmkshatriya.nanowasm.gradle.NanoWasmHostPlugin"
            displayName = "NanoWasm KMP Host Runtime"
            description = "Builds an open-world Kotlin/Wasm runtime bundle for NanoWasm extensions."
        }
        create("nanowasmExtension") {
            id = "dev.brahmkshatriya.nanowasm.extension"
            implementationClass = "dev.brahmkshatriya.nanowasm.gradle.NanoWasmExtensionPlugin"
            displayName = "NanoWasm KMP Extension"
            description = "Exports open-world Kotlin/Wasm extensions with custom KLIB bundling and GC type pruning."
        }
    }
}

val nanowasmMavenRepository = providers.gradleProperty("nanowasmMavenRepository")
    .orElse(providers.environmentVariable("NANOWASM_MAVEN_REPOSITORY"))
val nanowasmScmUrl = providers.gradleProperty("nanowasmScmUrl")
    .orElse("https://github.com/brahmkshatriya/nanowasm-kmp")

publishing {
    if (nanowasmMavenRepository.isPresent) {
        repositories.maven {
            name = "NanoWasm"
            url = uri(nanowasmMavenRepository.get())
        }
    }
    publications.withType<MavenPublication>().configureEach {
        pom {
            name.set("NanoWasm KMP Gradle Plugin")
            description.set("Gradle plugins for NanoWasm KMP host runtimes and Wasm/WASI extensions.")
            url.set(nanowasmScmUrl)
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
                val scmUrl = nanowasmScmUrl.get()
                val scmGitUrl = if (scmUrl.endsWith(".git")) scmUrl else "$scmUrl.git"
                url.set(scmGitUrl)
                connection.set("scm:git:$scmGitUrl")
                developerConnection.set("scm:git:$scmGitUrl")
            }
        }
    }
}

tasks.jar {
    manifest.attributes["Implementation-Version"] = project.version
}
