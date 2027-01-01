import org.gradle.api.Task
import org.jetbrains.kotlin.gradle.plugin.mpp.KotlinNativeTarget

plugins {
    alias(libs.plugins.kotlinMultiplatform)
    alias(libs.plugins.androidKMPLibrary)
    `maven-publish`
}

group = property("GROUP").toString()
version = providers.gradleProperty("VERSION")
    .orElse(providers.environmentVariable("NANOWASM_KMP_VERSION"))
    .orElse("0.1.6")
    .get()

val nanowasmBash = providers.environmentVariable("NANOWASM_BASH").orElse("bash")
val usePrebuiltLinuxArm64 = providers.gradleProperty("nanowasmLinuxArm64Prebuilt")
    .map(String::toBoolean)
    .orElse(false)

val nativeSrcDir = rootProject.file("lib/src/native")
val workerNativeInputs = listOf(
    "build.sh",
    "nanowasm.h",
    "nanowasm_kmp.h",
    "nanowasm_kmp_worker.c",
    "nanowasm_kmp_worker_host.h",
    "nanowasm_kmp_worker_host.c",
).map(nativeSrcDir::resolve) + listOf(rootProject.file("scripts/pack-worker-payload.py"))

fun registerWorkerHostBuild(
    taskName: String,
    buildShCommand: String,
    konanTarget: String,
    libBridgeTask: String,
    skipWhenPrebuilt: Boolean = false,
) = tasks.register<Exec>(taskName) {
    description = "Build the embedded NanoWasm worker binary and host archive for $konanTarget."
    if (!skipWhenPrebuilt) {
        dependsOn(libBridgeTask)
    } else {
        onlyIf("Linux ARM64 worker host archive was not supplied by CI") {
            !usePrebuiltLinuxArm64.get()
        }
    }
    workingDir(rootProject.projectDir)
    commandLine(nanowasmBash.get(), nativeSrcDir.resolve("build.sh"), buildShCommand)
    inputs.files(workerNativeInputs)
    inputs.file(rootProject.file("lib/build/native/$konanTarget/libnanowasm_kmp.a"))
    outputs.file(layout.buildDirectory.file("native/$konanTarget/libnanowasm_kmp_worker_host.a"))
}

val buildLinuxWorkerHost = registerWorkerHostBuild(
    taskName = "buildLinuxWorkerHost",
    buildShCommand = "worker-linux-x64",
    konanTarget = "linuxX64",
    libBridgeTask = ":lib:buildLinuxNativeBridge",
)
val buildLinuxArm64WorkerHost = registerWorkerHostBuild(
    taskName = "buildLinuxArm64WorkerHost",
    buildShCommand = "worker-linux-arm64",
    konanTarget = "linuxArm64",
    libBridgeTask = ":lib:buildLinuxArm64NativeBridge",
    skipWhenPrebuilt = usePrebuiltLinuxArm64.get(),
)
val buildWindowsWorkerHost = registerWorkerHostBuild(
    taskName = "buildWindowsWorkerHost",
    buildShCommand = "worker-windows-x64",
    konanTarget = "mingwX64",
    libBridgeTask = ":lib:buildWindowsNativeBridge",
)
val buildMacosArm64WorkerHost = registerWorkerHostBuild(
    taskName = "buildMacosArm64WorkerHost",
    buildShCommand = "worker-macos-arm64",
    konanTarget = "macosArm64",
    libBridgeTask = ":lib:buildMacosArm64NativeBridge",
)

kotlin {
    jvmToolchain(21)
    compilerOptions {
        freeCompilerArgs.add("-Xexpect-actual-classes")
    }
    android {
        namespace = "dev.brahmkshatriya.nanowasm.worker"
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

    fun KotlinNativeTarget.configureWorkerHostCinterop(
        targetDir: String,
        defFileName: String,
    ) {
        compilations.getByName("main") {
            cinterops.create("nanowasmKmpWorkerHost") {
                header(nativeSrcDir.resolve("nanowasm_kmp_worker_host.h"))
                defFile(project.file("src/native/$defFileName"))
                packageName("dev.brahmkshatriya.nanowasm.worker.cinterop")
                val nativeOut = layout.buildDirectory.dir("native/$targetDir").get().asFile
                extraOpts(
                    "-libraryPath", nativeOut.absolutePath,
                    "-staticLibrary", "libnanowasm_kmp_worker_host.a",
                )
            }
        }
    }

    linuxX64 { configureWorkerHostCinterop("linuxX64", "nanowasmKmpWorkerHostLinux.def") }
    linuxArm64 { configureWorkerHostCinterop("linuxArm64", "nanowasmKmpWorkerHostLinux.def") }
    mingwX64 { configureWorkerHostCinterop("mingwX64", "nanowasmKmpWorkerHostWindows.def") }
    macosArm64 { configureWorkerHostCinterop("macosArm64", "nanowasmKmpWorkerHostApple.def") }
    iosArm64()
    iosSimulatorArm64()

    sourceSets {
        val commonMain = getByName("commonMain").apply {
            dependencies {
                api(projects.lib)
                implementation(libs.kotlin.coroutines.core)
            }
        }

        val fallbackMain = create("fallbackMain") {
            dependsOn(commonMain)
        }
        listOf(
            "androidMain",
            "jvmMain",
            "wasmJsMain",
            "iosArm64Main",
            "iosSimulatorArm64Main",
        ).forEach { sourceSetName ->
            getByName(sourceSetName).dependsOn(fallbackMain)
        }

        listOf(
            "linuxX64Main",
            "linuxArm64Main",
            "mingwX64Main",
            "macosArm64Main",
        ).forEach { sourceSetName ->
            getByName(sourceSetName) {
                dependsOn(commonMain)
                kotlin.srcDir("src/desktopLeafMain/kotlin")
            }
        }

        val commonTest = getByName("commonTest").apply {
            dependencies {
                implementation(kotlin("test"))
                implementation(libs.kotlin.coroutines.core)
            }
        }
        val desktopWorkerTest = create("desktopWorkerTest") {
            dependsOn(commonTest)
            dependencies {
                implementation(kotlin("test"))
            }
        }
        listOf(
            "linuxX64Test",
            "linuxArm64Test",
            "mingwX64Test",
            "macosArm64Test",
        ).forEach { getByName(it).dependsOn(desktopWorkerTest) }
    }
}

fun Task.useEmbeddedWorkerArchive(buildTask: Any, target: String) {
    dependsOn(buildTask)
    inputs.file(layout.buildDirectory.file("native/$target/libnanowasm_kmp_worker_host.a"))
}

tasks.matching { it.name == "cinteropNanowasmKmpWorkerHostLinuxX64" }.configureEach {
    useEmbeddedWorkerArchive(buildLinuxWorkerHost, "linuxX64")
}
tasks.matching { it.name == "cinteropNanowasmKmpWorkerHostLinuxArm64" }.configureEach {
    useEmbeddedWorkerArchive(buildLinuxArm64WorkerHost, "linuxArm64")
}
tasks.matching { it.name == "cinteropNanowasmKmpWorkerHostMingwX64" }.configureEach {
    useEmbeddedWorkerArchive(buildWindowsWorkerHost, "mingwX64")
}
if (System.getProperty("os.name").lowercase().contains("mac")) {
    tasks.matching { it.name == "cinteropNanowasmKmpWorkerHostMacosArm64" }.configureEach {
        useEmbeddedWorkerArchive(buildMacosArm64WorkerHost, "macosArm64")
    }
}
