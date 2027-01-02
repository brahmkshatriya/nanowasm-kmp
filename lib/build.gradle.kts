import com.android.build.api.variant.KotlinMultiplatformAndroidComponentsExtension
import org.gradle.api.Task
import org.gradle.api.attributes.Attribute
import org.gradle.api.attributes.Category
import org.gradle.api.attributes.LibraryElements
import org.gradle.api.attributes.Usage
import org.gradle.api.tasks.TaskProvider
import org.gradle.jvm.tasks.Jar
import org.jetbrains.kotlin.gradle.plugin.mpp.KotlinNativeTarget

plugins {
    alias(libs.plugins.kotlinMultiplatform)
    alias(libs.plugins.androidKMPLibrary)
    `maven-publish`
}

group = property("GROUP").toString()
version = providers.gradleProperty("VERSION")
    .orElse(providers.environmentVariable("NANOWASM_KMP_VERSION"))
    .orElse("0.1.7")
    .get()

val nanowasmBash = providers.environmentVariable("NANOWASM_BASH").orElse("bash")
val usePrebuiltLinuxArm64 = providers.gradleProperty("nanowasmLinuxArm64Prebuilt")
    .map(String::toBoolean)
    .orElse(false)

val nativeCoreFiles = listOf(
    "src/native/nw_platform.h",
    "src/native/nw_platform.c",
    "src/native/nanowasm.h",
    "src/native/gc.c",
    "src/native/nw_helpers.c",
    "src/native/host_imports.c",
    "src/native/wasm_decode.c",
    "src/native/interp.c",
    "src/native/jit_x64_emit.h",
    "src/native/jit_x64.c",
    "src/native/jit_arm64_emit.h",
    "src/native/jit_arm64.c",
    "src/native/jit_arm32_emit.h",
    "src/native/jit_arm32.c",
    "src/native/jit_x86_emit.h",
    "src/native/jit_x86.c",
    "src/native/jit_rv64_emit.h",
    "src/native/jit_rv64.c",
    "src/native/nanowasm_kmp.h",
    "src/native/nanowasm_kmp_api.c",
).map(project::file)

val nativeJniFiles = nativeCoreFiles + listOf(
    "src/native/nanowasm_kmp_jni.map",
    "src/native/nanowasm_kmp_jni.c",
).map(project::file)

val generatedWasmJsDir = layout.buildDirectory.dir("generated/wasmJsSources/kotlin")
val generateWasmJsScripts = tasks.register("generateWasmJsScripts") {
    description = "Embed standalone wasmJs host runtime and extension worker JS files as Kotlin constants."
    val hostScript = project.file("src/wasmJsMain/js/nanowasm_host_runtime.js")
    val workerScript = project.file("src/wasmJsMain/js/nanowasm_extension_worker.js")
    val outDirProvider = generatedWasmJsDir
    inputs.files(hostScript, workerScript)
    outputs.dir(outDirProvider)
    doLast {
        fun kotlinStringLiteral(text: String): String = buildString(text.length + 32) {
            append('"')
            for (ch in text) {
                when (ch) {
                    '\\' -> append("\\\\")
                    '"' -> append("\\\"")
                    '$' -> append("\\$")
                    '\n' -> append("\\n")
                    '\r' -> append("\\r")
                    '\t' -> append("\\t")
                    else -> append(ch)
                }
            }
            append('"')
        }
        val outFile = outDirProvider.get().asFile
            .resolve("dev/brahmkshatriya/nanowasm/WasmJsScripts.kt")
        outFile.parentFile.mkdirs()
        outFile.writeText(
            buildString {
                appendLine("package dev.brahmkshatriya.nanowasm")
                appendLine()
                append("internal const val WASM_JS_HOST_SOURCE: String = ")
                appendLine(kotlinStringLiteral(hostScript.readText().trim()))
                appendLine()
                append("internal const val WASM_JS_EXTENSION_WORKER_SOURCE: String = ")
                appendLine(kotlinStringLiteral(workerScript.readText().trim()))
            },
        )
    }
}

fun registerStaticNativeBuild(
    taskName: String,
    command: String,
    targetDir: String,
    skipWhenPrebuiltArm64: Boolean = false,
) = tasks.register<Exec>(taskName) {
    description = "Build NanoWasm native static library for $command."
    val prebuiltArm64 = usePrebuiltLinuxArm64
    if (skipWhenPrebuiltArm64) {
        onlyIf("Linux ARM64 native archive was not supplied by CI") { !prebuiltArm64.get() }
    }
    workingDir(rootProject.projectDir)
    commandLine(nanowasmBash.get(), project.file("src/native/build.sh"), command)
    inputs.files(project.file("src/native/build.sh"), nativeCoreFiles)
    outputs.file(layout.buildDirectory.file("native/$targetDir/libnanowasm_kmp.a"))
}

val buildLinuxNativeBridge = registerStaticNativeBuild("buildLinuxNativeBridge", "linux-x64", "linuxX64")
val buildLinuxArm64NativeBridge = registerStaticNativeBuild(
    "buildLinuxArm64NativeBridge",
    "linux-arm64",
    "linuxArm64",
    skipWhenPrebuiltArm64 = true,
)
val buildWindowsNativeBridge = registerStaticNativeBuild("buildWindowsNativeBridge", "windows-x64", "mingwX64")
val buildMacosArm64NativeBridge = registerStaticNativeBuild("buildMacosArm64NativeBridge", "macos-arm64", "macosArm64")
val buildIosArm64NativeBridge = registerStaticNativeBuild("buildIosArm64NativeBridge", "ios-arm64", "iosArm64")
val buildIosSimulatorArm64NativeBridge = registerStaticNativeBuild(
    "buildIosSimulatorArm64NativeBridge",
    "ios-simulator-arm64",
    "iosSimulatorArm64",
)

fun registerAndroidNativeBuild(
    taskName: String,
    command: String,
    abi: String,
) = tasks.register<Exec>(taskName) {
    description = "Build the Android $abi JNI NanoWasm library."
    workingDir(rootProject.projectDir)
    commandLine(nanowasmBash.get(), project.file("src/native/build.sh"), command)
    inputs.files(project.file("src/native/build.sh"), nativeJniFiles)
    outputs.file(layout.buildDirectory.file("generated/jniLibs/$abi/libnanowasm_kmp.so"))
}

val androidAbis = listOf("arm64-v8a", "armeabi-v7a", "x86", "x86_64", "riscv64")
val buildAndroidArm64NativeBridge = registerAndroidNativeBuild("buildAndroidArm64NativeBridge", "android-arm64", "arm64-v8a")
val buildAndroidArmv7aNativeBridge = registerAndroidNativeBuild("buildAndroidArmv7aNativeBridge", "android-armv7a", "armeabi-v7a")
val buildAndroidX86NativeBridge = registerAndroidNativeBuild("buildAndroidX86NativeBridge", "android-x86", "x86")
val buildAndroidX64NativeBridge = registerAndroidNativeBuild("buildAndroidX64NativeBridge", "android-x86_64", "x86_64")
val buildAndroidRiscv64NativeBridge = registerAndroidNativeBuild("buildAndroidRiscv64NativeBridge", "android-riscv64", "riscv64")

val usePrebuiltAndroidNative = providers.gradleProperty("nanowasmAndroidPrebuilt")
    .map(String::toBoolean)
    .orElse(false)
val generatedAndroidJniDir = layout.buildDirectory.dir("generated/jniLibs")
val prebuiltAndroidJniDir = layout.projectDirectory.dir(".ci-prebuilt/android-jni")
val androidJniDir = if (usePrebuiltAndroidNative.get()) prebuiltAndroidJniDir.asFile else generatedAndroidJniDir.get().asFile

val buildAndroidNativeBridge = tasks.register("buildAndroidNativeBridge") {
    group = "build"
    description = "Prepare all Android JNI payloads, or validate prebuilt CI payloads."
    val jniDir = androidJniDir
    val requiredAbis = androidAbis
    if (usePrebuiltAndroidNative.get()) {
        inputs.dir(prebuiltAndroidJniDir)
    } else {
        dependsOn(
            buildAndroidArm64NativeBridge,
            buildAndroidArmv7aNativeBridge,
            buildAndroidX86NativeBridge,
            buildAndroidX64NativeBridge,
            buildAndroidRiscv64NativeBridge,
        )
        outputs.dir(generatedAndroidJniDir)
    }
    doLast {
        for (abi in requiredAbis) {
            val payload = jniDir.resolve("$abi/libnanowasm_kmp.so")
            check(payload.isFile && payload.length() > 0) { "Missing Android $abi JNI payload: $payload" }
        }
    }
}

extensions.configure<KotlinMultiplatformAndroidComponentsExtension> {
    onVariants { variant ->
        variant.sources.jniLibs?.addStaticSourceDirectory(androidJniDir.absolutePath)
    }
}

tasks.matching { it.name == "mergeAndroidMainJniLibFolders" }.configureEach {
    dependsOn("buildAndroidNativeBridge")
}

val detectedJavaHome = providers.environmentVariable("JAVA_HOME")
    .orElse(providers.systemProperty("java.home"))

val buildJvmLinuxX64NativeBridge = tasks.register<Exec>("buildJvmLinuxX64NativeBridge") {
    description = "Build the JVM Linux x64 JNI NanoWasm library."
    workingDir(rootProject.projectDir)
    environment("JAVA_HOME", detectedJavaHome.get())
    commandLine(nanowasmBash.get(), project.file("src/native/build.sh"), "jvm-linux-x64")
    inputs.files(project.file("src/native/build.sh"), nativeJniFiles)
    outputs.file(layout.buildDirectory.file("native/jvmLinuxX64/libnanowasm_kmp.so"))
}

val buildJvmLinuxArm64NativeBridge = tasks.register<Exec>("buildJvmLinuxArm64NativeBridge") {
    description = "Build the JVM Linux ARM64 JNI NanoWasm library."
    val prebuiltArm64 = usePrebuiltLinuxArm64
    onlyIf("JVM Linux ARM64 native payload was not supplied by CI") { !prebuiltArm64.get() }
    workingDir(rootProject.projectDir)
    environment("JAVA_HOME", detectedJavaHome.get())
    commandLine(nanowasmBash.get(), project.file("src/native/build.sh"), "jvm-linux-arm64")
    inputs.files(project.file("src/native/build.sh"), nativeJniFiles)
    outputs.file(layout.buildDirectory.file("native/jvmLinuxArm64/libnanowasm_kmp.so"))
}

tasks.register("buildJvmNativeBridge") {
    group = "build"
    description = "Build all JVM Linux native payloads."
    dependsOn(buildJvmLinuxX64NativeBridge, buildJvmLinuxArm64NativeBridge)
}

val jvmLinuxX64NativeJar = tasks.register<Jar>("jvmLinuxX64NativeJar") {
    group = "build"
    description = "Package the Linux x86_64 JNI library without JVM classes."
    dependsOn(buildJvmLinuxX64NativeBridge)
    archiveBaseName.set("${project.name}-jvm")
    archiveClassifier.set("linux-x64")
    from(layout.buildDirectory.file("native/jvmLinuxX64/libnanowasm_kmp.so")) {
        into("native/linux-x64")
    }
}

val jvmLinuxArm64NativeJar = tasks.register<Jar>("jvmLinuxArm64NativeJar") {
    group = "build"
    description = "Package the Linux ARM64 JNI library without JVM classes."
    dependsOn(buildJvmLinuxArm64NativeBridge)
    archiveBaseName.set("${project.name}-jvm")
    archiveClassifier.set("linux-arm64")
    from(layout.buildDirectory.file("native/jvmLinuxArm64/libnanowasm_kmp.so")) {
        into("native/linux-arm64")
    }
}

val nanowasmMavenRepository = providers.gradleProperty("nanowasmMavenRepository")
    .orElse(providers.environmentVariable("NANOWASM_MAVEN_REPOSITORY"))

fun registerJvmClassifierRepositoryCopy(
    taskName: String,
    jarTask: TaskProvider<Jar>,
) = tasks.register(taskName) {
    group = "publishing"
    description = "Copy ${jarTask.name} into the configured NanoWasm Maven repository."
    dependsOn(jarTask)
    doLast {
        val repository = file(nanowasmMavenRepository.get())
        val destination = repository
            .resolve(project.group.toString().replace('.', '/'))
            .resolve("${project.name}-jvm")
            .resolve(project.version.toString())
        destination.mkdirs()
        val source = jarTask.get().archiveFile.get().asFile
        source.copyTo(destination.resolve(source.name), overwrite = true)
    }
}

registerJvmClassifierRepositoryCopy(
    "copyJvmLinuxX64ClassifierToNanoWasmRepository",
    jvmLinuxX64NativeJar,
)
registerJvmClassifierRepositoryCopy(
    "copyJvmLinuxArm64ClassifierToNanoWasmRepository",
    jvmLinuxArm64NativeJar,
)

val jvmNativeArchAttribute = Attribute.of(
    "dev.brahmkshatriya.nanowasm.jvm.native.arch",
    String::class.java,
)

fun nativeJvmElements(name: String, arch: String, artifactTask: TaskProvider<Jar>) =
    configurations.create(name) {
        isCanBeConsumed = true
        isCanBeResolved = false
        attributes {
            attribute(Category.CATEGORY_ATTRIBUTE, objects.named("nanowasm-jni"))
            attribute(Usage.USAGE_ATTRIBUTE, objects.named(Usage.JAVA_RUNTIME))
            attribute(LibraryElements.LIBRARY_ELEMENTS_ATTRIBUTE, objects.named(LibraryElements.JAR))
            attribute(jvmNativeArchAttribute, arch)
        }
        outgoing.artifact(artifactTask)
    }

nativeJvmElements("jvmLinuxX64NativeElements", "linux-x64", jvmLinuxX64NativeJar)
nativeJvmElements("jvmLinuxArm64NativeElements", "linux-arm64", jvmLinuxArm64NativeJar)

kotlin {
    jvmToolchain(21)
    compilerOptions {
        freeCompilerArgs.add("-Xexpect-actual-classes")
    }
    android {
        namespace = "dev.brahmkshatriya.nanowasm"
        compileSdk {
            val parts = libs.versions.compileSdk.get().split('.').map(String::toInt)
            version = release(parts[0]) { minorApiLevel = parts[1] }
        }
        minSdk = 24
        withHostTest {}
    }
    jvm()
    wasmJs {
        browser()
        nodejs()
    }

    fun KotlinNativeTarget.configureNanoWasmCinterop(targetDir: String, defFileName: String) {
        compilations.getByName("main") {
            cinterops.create("nanowasmKmp") {
                header(project.file("src/native/nanowasm_kmp.h"))
                defFile(project.file("src/native/$defFileName"))
                packageName("dev.brahmkshatriya.nanowasm.cinterop")
                val nativeDir = layout.buildDirectory.dir("native/$targetDir").get().asFile
                extraOpts(
                    "-libraryPath", nativeDir.absolutePath,
                    "-staticLibrary", "libnanowasm_kmp.a",
                )
            }
        }
    }

    linuxX64 { configureNanoWasmCinterop("linuxX64", "nanowasmKmpLinux.def") }
    linuxArm64 { configureNanoWasmCinterop("linuxArm64", "nanowasmKmpLinux.def") }
    mingwX64 { configureNanoWasmCinterop("mingwX64", "nanowasmKmpWindows.def") }
    macosArm64 { configureNanoWasmCinterop("macosArm64", "nanowasmKmpApple.def") }
    iosArm64 { configureNanoWasmCinterop("iosArm64", "nanowasmKmpApple.def") }
    iosSimulatorArm64 { configureNanoWasmCinterop("iosSimulatorArm64", "nanowasmKmpApple.def") }

    sourceSets.commonMain.dependencies {
        implementation(libs.kotlin.coroutines.core)
    }

    sourceSets {
        val commonMain = getByName("commonMain")
        listOf(
            "linuxX64Main",
            "linuxArm64Main",
            "mingwX64Main",
            "macosArm64Main",
            "iosArm64Main",
            "iosSimulatorArm64Main",
        ).forEach { sourceSetName ->
            getByName(sourceSetName) {
                dependsOn(commonMain)
                kotlin.srcDir("src/nativeLeafMain/kotlin")
            }
        }
        val commonTest = getByName("commonTest")
        commonTest.dependencies {
            implementation(kotlin("test"))
        }
        val nativeHostTest = maybeCreate("nativeHostTest").apply {
            dependsOn(commonTest)
        }
        listOf(
            "linuxX64Test",
            "linuxArm64Test",
            "mingwX64Test",
            "macosArm64Test",
            "iosArm64Test",
            "iosSimulatorArm64Test",
        ).forEach { getByName(it).dependsOn(nativeHostTest) }
        nativeHostTest.dependencies {
            implementation(kotlin("test"))
        }
        val jniMain = create("jniMain") {
            dependsOn(commonMain)
        }
        getByName("androidMain") { dependsOn(jniMain) }
        getByName("jvmMain") { dependsOn(jniMain) }
        getByName("wasmJsMain") {
            kotlin.srcDir(generateWasmJsScripts)
        }
    }
}

tasks.matching { it.name == "jvmJar" }.configureEach {
    if (System.getProperty("os.name").lowercase().contains("linux") && this is Jar) {
        dependsOn(buildJvmLinuxX64NativeBridge)
        from(layout.buildDirectory.file("native/jvmLinuxX64/libnanowasm_kmp.so")) {
            into("native/linux-x64")
        }
        dependsOn(buildJvmLinuxArm64NativeBridge)
        from(layout.buildDirectory.file("native/jvmLinuxArm64/libnanowasm_kmp.so")) {
            into("native/linux-arm64")
        }
    }
}

tasks.matching { it.name == "jvmTest" }.configureEach {
    dependsOn(jvmLinuxX64NativeJar)
    if (this is Test) {
        classpath = classpath.plus(files(jvmLinuxX64NativeJar.flatMap { it.archiveFile }))
    }
}

fun Task.useEmbeddedNativeArchive(buildTask: Any, target: String) {
    dependsOn(buildTask)
    inputs.file(layout.buildDirectory.file("native/$target/libnanowasm_kmp.a"))
}

tasks.matching { it.name == "cinteropNanowasmKmpLinuxX64" }.configureEach {
    useEmbeddedNativeArchive(buildLinuxNativeBridge, "linuxX64")
}
tasks.matching { it.name == "cinteropNanowasmKmpLinuxArm64" }.configureEach {
    useEmbeddedNativeArchive(buildLinuxArm64NativeBridge, "linuxArm64")
}
tasks.matching { it.name == "cinteropNanowasmKmpMingwX64" }.configureEach {
    useEmbeddedNativeArchive(buildWindowsNativeBridge, "mingwX64")
}
if (System.getProperty("os.name").lowercase().contains("mac")) {
    tasks.matching { it.name == "cinteropNanowasmKmpMacosArm64" }.configureEach {
        useEmbeddedNativeArchive(buildMacosArm64NativeBridge, "macosArm64")
    }
    tasks.matching { it.name == "cinteropNanowasmKmpIosArm64" }.configureEach {
        useEmbeddedNativeArchive(buildIosArm64NativeBridge, "iosArm64")
    }
    tasks.matching { it.name == "cinteropNanowasmKmpIosSimulatorArm64" }.configureEach {
        useEmbeddedNativeArchive(buildIosSimulatorArm64NativeBridge, "iosSimulatorArm64")
    }
}
