package dev.brahmkshatriya.nanowasm.gradle

import java.io.ByteArrayOutputStream
import java.io.File
import java.util.Properties
import java.util.zip.ZipFile
import javax.inject.Inject
import org.gradle.api.DefaultTask
import org.gradle.api.GradleException
import org.gradle.api.file.ConfigurableFileCollection
import org.gradle.api.file.DirectoryProperty
import org.gradle.api.file.RegularFileProperty
import org.gradle.api.provider.ListProperty
import org.gradle.api.provider.Property
import org.gradle.api.tasks.Classpath
import org.gradle.api.tasks.Input
import org.gradle.api.tasks.InputDirectory
import org.gradle.api.tasks.InputFile
import org.gradle.api.tasks.InputFiles
import org.gradle.api.tasks.Internal
import org.gradle.api.tasks.Optional
import org.gradle.api.tasks.OutputDirectory
import org.gradle.api.tasks.OutputFile
import org.gradle.api.tasks.PathSensitive
import org.gradle.api.tasks.PathSensitivity
import org.gradle.api.tasks.TaskAction
import org.gradle.process.ExecOperations
import org.gradle.work.DisableCachingByDefault

private val WASM_HEADER = byteArrayOf(0, 97, 115, 109, 1, 0, 0, 0)
private val STRIPPED_CUSTOM_SECTIONS = setOf("name", "producers", "sourceMappingURL")

private class UlebValue(
    val value: Int,
    val nextOffset: Int,
)

private fun readUleb(bytes: ByteArray, start: Int): UlebValue {
    var cursor = start
    var value = 0
    var shift = 0
    while (true) {
        check(cursor < bytes.size) { "Truncated ULEB128" }
        val byte = bytes[cursor++].toInt() and 0xff
        value = value or ((byte and 0x7f) shl shift)
        if (byte and 0x80 == 0) return UlebValue(value, cursor)
        shift += 7
        check(shift < 32) { "Wasm section is too large" }
    }
}

internal fun stripWasmMetadata(source: File, target: File) {
    val bytes = source.readBytes()
    check(bytes.size >= 8 && bytes.copyOfRange(0, 8).contentEquals(WASM_HEADER)) {
        "Not a WebAssembly v1 binary: $source"
    }
    val output = ByteArrayOutputStream(bytes.size)
    output.write(bytes, 0, 8)
    var cursor = 8
    while (cursor < bytes.size) {
        val sectionStart = cursor
        val sectionId = bytes[cursor++].toInt() and 0xff
        val payload = readUleb(bytes, cursor)
        val payloadEnd = payload.nextOffset + payload.value
        check(payloadEnd <= bytes.size) { "Truncated Wasm section in $source" }
        val customName = if (sectionId == 0) {
            val nameHeader = readUleb(bytes, payload.nextOffset)
            val nameEnd = nameHeader.nextOffset + nameHeader.value
            if (nameEnd <= payloadEnd) bytes.copyOfRange(nameHeader.nextOffset, nameEnd).decodeToString() else null
        } else {
            null
        }
        if (customName !in STRIPPED_CUSTOM_SECTIONS) {
            output.write(bytes, sectionStart, payloadEnd - sectionStart)
        }
        cursor = payloadEnd
    }
    target.parentFile.mkdirs()
    target.writeBytes(output.toByteArray())
}

internal fun runTypePruner(
    pruner: File,
    source: File,
    target: File,
    extraArgs: List<String> = emptyList(),
) {
    target.parentFile.mkdirs()
    val process = ProcessBuilder(listOf(pruner.absolutePath, source.absolutePath, target.absolutePath) + extraArgs)
        .inheritIO()
        .start()
    if (process.waitFor() != 0) {
        throw GradleException("Wasm type pruner failed for $source")
    }
}

internal fun readImportModules(pruner: File, wasm: File): Set<String> {
    val process = ProcessBuilder(pruner.absolutePath, "imports", wasm.absolutePath)
        .redirectError(ProcessBuilder.Redirect.INHERIT)
        .start()
    val modules = process.inputStream.bufferedReader().use { reader ->
        reader.readLines().filter(String::isNotBlank).toSet()
    }
    if (process.waitFor() != 0) {
        throw GradleException("Failed to inspect Wasm imports for $wasm")
    }
    return modules
}

internal fun readKlibProperties(file: File): Properties = Properties().apply {
    if (file.isDirectory) {
        val manifest = File(file, "default/manifest")
        if (!manifest.isFile) throw GradleException("KLIB has no default/manifest: $file")
        manifest.inputStream().use(::load)
    } else {
        ZipFile(file).use { zip ->
            val entry = zip.getEntry("default/manifest")
                ?: throw GradleException("KLIB has no default/manifest: $file")
            zip.getInputStream(entry).use(::load)
        }
    }
}

internal fun readKlibUniqueName(file: File): String =
    readKlibProperties(file).getProperty("unique_name")
        ?: throw GradleException("KLIB has no unique_name: $file")

@DisableCachingByDefault(because = "Extracts or compiles a host-specific wasm-type-pruner executable")
abstract class BuildWasmTypePrunerTask : DefaultTask() {
    @get:Input
    @get:Optional
    abstract val prebuiltExecutable: Property<String>

    @get:Input
    abstract val prunerRevision: Property<String>

    @get:Internal
    abstract val rootProjectDirectory: DirectoryProperty

    @get:OutputFile
    abstract val outputExecutable: RegularFileProperty

    @TaskAction
    fun build() {
        val output = outputExecutable.get().asFile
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
        val suffix = if (hostOsTag == "windows") ".exe" else ""

        val prebuilt = prebuiltExecutable.orNull?.takeIf(String::isNotBlank)?.let(::File)
        if (prebuilt != null && prebuilt.isFile) {
            copyExecutable(prebuilt, output)
            return
        }

        val bundledResource = "/wasm-type-pruner/bin/$hostOsTag-$hostArchTag/wasm-type-pruner$suffix"
        val bundledStream = javaClass.getResourceAsStream(bundledResource)
        if (bundledStream != null) {
            output.parentFile.mkdirs()
            bundledStream.use { input -> output.outputStream().use(input::copyTo) }
            output.setExecutable(true)
            return
        }

        buildFromBundledRustSource(suffix, output)
    }

    private fun buildFromBundledRustSource(suffix: String, output: File) {
        val source = File(temporaryDir, "source").apply {
            deleteRecursively()
            mkdirs()
        }
        fun extract(resource: String, target: File) {
            target.parentFile.mkdirs()
            javaClass.getResourceAsStream(resource)?.use { input ->
                target.outputStream().use(input::copyTo)
            } ?: throw GradleException("Missing Gradle plugin resource: $resource")
        }
        extract("/wasm-type-pruner/Cargo.toml", File(source, "Cargo.toml"))
        extract("/wasm-type-pruner/Cargo.lock", File(source, "Cargo.lock"))
        extract("/wasm-type-pruner/main.rs", File(source, "src/main.rs"))

        val rootDir = rootProjectDirectory.get().asFile
        val cargo = System.getenv("CARGO")?.takeIf(String::isNotBlank) ?: "cargo"
        val cargoTarget = File(temporaryDir, "target")
        val builder = ProcessBuilder(
            cargo,
            "build",
            "--release",
            "--locked",
            "--manifest-path",
            File(source, "Cargo.toml").absolutePath,
        ).directory(rootDir).inheritIO()
        builder.environment()["CARGO_TARGET_DIR"] = cargoTarget.absolutePath
        if (builder.start().waitFor() != 0) throw GradleException("Failed to build wasm-type-pruner")

        val built = File(cargoTarget, "release/wasm-type-pruner$suffix")
        if (!built.isFile) throw GradleException("wasm-type-pruner output not found: $built")
        copyExecutable(built, output)
    }

    private fun copyExecutable(source: File, destination: File) {
        destination.parentFile.mkdirs()
        source.copyTo(destination, overwrite = true)
        destination.setExecutable(true)
    }
}

@DisableCachingByDefault(because = "Runs the external Kotlin/Wasm compiler and native wasm-type-pruner")
abstract class ExportNanoWasmExtensionTask @Inject constructor(
    private val execOperations: ExecOperations,
) : DefaultTask() {
    @get:InputDirectory
    @get:PathSensitive(PathSensitivity.RELATIVE)
    abstract val extensionKlib: DirectoryProperty

    @get:Classpath
    abstract val externalLibraries: ConfigurableFileCollection

    @get:Classpath
    abstract val hostRuntimeLibraries: ConfigurableFileCollection

    @get:Classpath
    abstract val compilerClasspath: ConfigurableFileCollection

    @get:InputFile
    @get:PathSensitive(PathSensitivity.NONE)
    abstract val typePruner: RegularFileProperty

    @get:Input
    @get:Optional
    abstract val optimizeWasm: Property<Boolean>

    @get:Input
    @get:Optional
    abstract val wasmOptExecutable: Property<String>

    @get:Internal
    abstract val gradleUserHomePath: Property<String>

    @get:Internal
    abstract val offlineMode: Property<Boolean>

    @get:Internal
    abstract val autoDownloadBinaryen: Property<Boolean>

    @get:OutputFile
    abstract val outputWasm: RegularFileProperty

    @get:Input
    abstract val extensionId: Property<String>

    @get:Input
    abstract val extensionName: Property<String>

    @get:Input
    abstract val extensionVersion: Property<String>

    @get:Input
    abstract val apiVersion: Property<Int>

    @get:Input
    abstract val contractInterface: Property<String>

    @get:Input
    abstract val capabilities: ListProperty<String>

    @get:OutputFile
    abstract val outputManifest: RegularFileProperty

    @TaskAction
    fun export() {
        val klib = extensionKlib.get().asFile
        val properties = readKlibProperties(klib)
        val uniqueName = properties.getProperty("unique_name")
            ?: throw GradleException("Extension KLIB has no unique_name: $klib")
        val outputName = properties.getProperty("jsOutputName")
            ?: uniqueName.replace(Regex("[^A-Za-z0-9._-]+"), "_")
        val linkedDir = File(temporaryDir, "linked").apply {
            deleteRecursively()
            mkdirs()
        }
        val externalFiles = externalLibraries.files.filter(File::exists)
        val libraries = externalFiles.joinToString(File.pathSeparator) { it.absolutePath }
        if (libraries.isBlank()) {
            throw GradleException("Extension compile classpath is empty; compileOnly runtime KLIBs are required")
        }

        val hostRuntimeUniqueNames = buildSet {
            add("kotlin")
            hostRuntimeLibraries.files.filter(File::exists).forEach { file ->
                add(readKlibUniqueName(file))
            }
        }
        val customBundledUniqueNames = linkedSetOf<String>()
        for (file in externalFiles) {
            val depUniqueName = readKlibUniqueName(file)
            if (depUniqueName != uniqueName && depUniqueName !in hostRuntimeUniqueNames) {
                customBundledUniqueNames += depUniqueName
            }
        }

        val commonCompilerArgs = listOf(
            "-Xinclude=${klib.absolutePath}",
            "-Xir-produce-js",
            "-main", "call",
            "-Xmulti-platform",
            "-ir-output-dir", linkedDir.absolutePath,
            "-Xwasm-debug-info=false",
            "-Xir-module-name=$uniqueName",
            "-Xwasm-target=wasm-wasi",
            "-Xir-dce",
            "-libraries", libraries,
            "-ir-output-name=$outputName",
        )
        if (customBundledUniqueNames.isEmpty()) {
            runStandardSingleModuleLink(commonCompilerArgs)
        } else {
            logger.lifecycle(
                "Bundling ${customBundledUniqueNames.size} custom extension KLIB(s) into $outputName.wasm: " +
                    customBundledUniqueNames.joinToString(", "),
            )
            runBundledExtensionLink(customBundledUniqueNames, commonCompilerArgs)
        }

        val linked = File(linkedDir, "$outputName.wasm")
        if (!linked.isFile) throw GradleException("Kotlin compiler did not emit $linked")
        val stripped = File(temporaryDir, "stripped.wasm")
        stripWasmMetadata(linked, stripped)
        val pruner = typePruner.get().asFile
        val finalWasm = outputWasm.get().asFile
        val prunedInitial = File(temporaryDir, "pruned-initial.wasm")
        runTypePruner(
            pruner,
            stripped,
            prunedInitial,
            listOf("--import-exception-tag", "--strip-leaf-exports"),
        )
        val shouldOptimize = optimizeWasm.getOrElse(true)
        if (shouldOptimize) {
            val compacted = File(temporaryDir, "string-compacted.wasm")
            compactKotlinWasmStringPool(prunedInitial, compacted, logger)
            val wasmOpt = findWasmOptExecutable(
                explicitPath = wasmOptExecutable.orNull,
                gradleUserHome = gradleUserHomePath.orNull?.let(::File),
                offlineMode = offlineMode.getOrElse(false),
                autoDownload = autoDownloadBinaryen.getOrElse(true),
                logger = logger,
            )
            if (wasmOpt != null) {
                val optimized = File(temporaryDir, "wasm-opt.wasm")
                runWasmOpt(wasmOpt, compacted, optimized, forRuntimeModule = false, logger = logger)
                // Re-run pruner to validate with wasmparser and prune any types freed by wasm-opt.
                runTypePruner(pruner, optimized, finalWasm)
            } else {
                logger.warn("Binaryen wasm-opt not found; skipping Wasm bytecode optimization for $outputName.wasm")
                runTypePruner(pruner, compacted, finalWasm)
            }
        } else {
            prunedInitial.copyTo(finalWasm, overwrite = true)
        }
        verifyExtensionImports(pruner, finalWasm, hostRuntimeUniqueNames)

        val manifest = outputManifest.get().asFile
        manifest.parentFile.mkdirs()
        manifest.writeText(
            buildString {
                appendLine("id=${extensionId.get()}")
                appendLine("name=${extensionName.get()}")
                appendLine("version=${extensionVersion.get()}")
                appendLine("apiVersion=${apiVersion.get()}")
                appendLine("contract=${contractInterface.get()}")
                appendLine("capabilities=${capabilities.get().distinct().sorted().joinToString(",")}")
            },
        )
    }

    private fun runStandardSingleModuleLink(commonCompilerArgs: List<String>) {
        execOperations.javaexec {
            classpath(compilerClasspath)
            mainClass.set("org.jetbrains.kotlin.cli.js.KotlinWasmCompiler")
            maxHeapSize = "3g"
            jvmArgs("--enable-native-access=ALL-UNNAMED")
            args(commonCompilerArgs + "-Xwasm-included-module-only")
        }.assertNormalExitValue()
    }

    private fun runBundledExtensionLink(
        bundledUniqueNames: Set<String>,
        commonCompilerArgs: List<String>,
    ) {
        val selfJar = File(
            NanoWasmBundledExtensionLinkerMain::class.java.protectionDomain.codeSource.location.toURI(),
        )
        val linkerArgs = buildList {
            for (name in bundledUniqueNames) {
                add("--bundle-module")
                add(name)
            }
            add("--")
            addAll(commonCompilerArgs)
            add("-Xwasm-generate-closed-world-multimodule")
        }
        execOperations.javaexec {
            classpath(compilerClasspath)
            classpath(selfJar)
            mainClass.set(NanoWasmBundledExtensionLinkerMain::class.java.name)
            maxHeapSize = "3g"
            jvmArgs("--enable-native-access=ALL-UNNAMED")
            args(linkerArgs)
        }.assertNormalExitValue()
    }

    private fun verifyExtensionImports(
        pruner: File,
        wasm: File,
        hostRuntimeUniqueNames: Set<String>,
    ) {
        val unexpectedKotlinModules = readImportModules(pruner, wasm)
            .mapNotNull { module ->
                if (module.startsWith("<") && module.endsWith(">") && module.length >= 2) {
                    module.substring(1, module.length - 1)
                } else {
                    null
                }
            }
            .filter { it !in hostRuntimeUniqueNames }
            .sorted()
        if (unexpectedKotlinModules.isNotEmpty()) {
            throw GradleException(
                "Extension Wasm $wasm imports non-host Kotlin module(s) that were not bundled: " +
                    unexpectedKotlinModules.joinToString(", "),
            )
        }
    }
}

@DisableCachingByDefault(because = "Assembles host runtime and extension resources")
abstract class AssembleNanoWasmHostResourcesTask : DefaultTask() {
    @get:InputDirectory
    @get:PathSensitive(PathSensitivity.RELATIVE)
    abstract val runtimeDirectory: DirectoryProperty

    @get:InputFiles
    @get:PathSensitive(PathSensitivity.RELATIVE)
    abstract val extensionBundles: ConfigurableFileCollection

    @get:OutputDirectory
    abstract val outputDirectory: DirectoryProperty

    @TaskAction
    fun assemble() {
        val output = outputDirectory.get().asFile.apply {
            deleteRecursively()
            mkdirs()
        }
        val filesRoot = File(output, "files/nanowasm").apply { mkdirs() }
        val runtimeOutput = File(filesRoot, "runtime")
        check(runtimeDirectory.get().asFile.copyRecursively(runtimeOutput, overwrite = true)) {
            "Failed to copy generated NanoWasm runtime resources"
        }

        val extensionsRoot = File(filesRoot, "extensions").apply { mkdirs() }
        val seenIds = linkedSetOf<String>()
        val index = mutableListOf<String>()
        extensionBundles.files.sortedBy(File::getAbsolutePath).forEach { bundle ->
            val manifest = File(bundle, "extension.properties")
            val wasm = File(bundle, "extension.wasm")
            if (!manifest.isFile || !wasm.isFile) {
                throw GradleException(
                    "Invalid NanoWasm extension artifact $bundle; expected extension.properties and extension.wasm",
                )
            }
            val properties = Properties().apply { manifest.inputStream().use(::load) }
            val id = properties.getProperty("id")?.trim().orEmpty()
            if (!id.matches(Regex("[A-Za-z0-9._-]+"))) {
                throw GradleException("Invalid NanoWasm extension id '$id' in $manifest")
            }
            if (!seenIds.add(id)) throw GradleException("Duplicate NanoWasm extension id '$id'")

            val target = File(extensionsRoot, id).apply { mkdirs() }
            wasm.copyTo(File(target, "extension.wasm"), overwrite = true)
            manifest.copyTo(File(target, "extension.properties"), overwrite = true)
            index += listOf(
                id,
                "files/nanowasm/extensions/$id/extension.wasm",
                "files/nanowasm/extensions/$id/extension.properties",
            ).joinToString("\t")
        }
        File(filesRoot, "extensions.tsv").writeText(
            index.joinToString("\n", postfix = if (index.isEmpty()) "" else "\n"),
        )
    }
}

@DisableCachingByDefault(because = "Generates Kotlin source descriptors from extension manifests")
abstract class GenerateNanoWasmArtifactsSourceTask : DefaultTask() {
    @get:InputFiles
    @get:PathSensitive(PathSensitivity.RELATIVE)
    abstract val extensionBundles: ConfigurableFileCollection

    @get:OutputDirectory
    abstract val outputDirectory: DirectoryProperty

    @TaskAction
    fun generate() {
        val descriptors = extensionBundles.files.sortedBy(File::getAbsolutePath).map { bundle ->
            val manifest = File(bundle, "extension.properties")
            if (!manifest.isFile) throw GradleException("Invalid NanoWasm extension artifact $bundle")
            val properties = Properties().apply { manifest.inputStream().use(::load) }
            arrayOf(
                properties.getProperty("id")?.trim().orEmpty(),
                properties.getProperty("name")?.trim().orEmpty(),
                properties.getProperty("version")?.trim().orEmpty(),
                properties.getProperty("contract")?.trim().orEmpty(),
                properties.getProperty("apiVersion")?.trim().orEmpty(),
            )
        }
        val duplicateIds = descriptors.groupBy { it[0] }.filterValues { it.size > 1 }
        if (duplicateIds.isNotEmpty()) throw GradleException("Duplicate NanoWasm extension ids: ${duplicateIds.keys}")

        val entries = descriptors.joinToString(",\n") { fields ->
            val apiVersion = fields[4].toIntOrNull()
                ?: throw GradleException("Invalid apiVersion for extension '${fields[0]}'")
            val id = fields[0]
            """        NanoWasmBundledExtension(
            id = ${quoteKotlin(id)},
            name = ${quoteKotlin(fields[1])},
            version = ${quoteKotlin(fields[2])},
            apiVersion = $apiVersion,
            contract = ${quoteKotlin(fields[3])},
            wasmResourcePath = ${quoteKotlin("files/nanowasm/extensions/$id/extension.wasm")},
            manifestResourcePath = ${quoteKotlin("files/nanowasm/extensions/$id/extension.properties")},
        )"""
        }
        val named = descriptors.joinToString("\n") { fields ->
            "    public val ${toKotlinIdentifier(fields[0])}: NanoWasmBundledExtension get() = get(${quoteKotlin(fields[0])})"
        }

        val output = outputDirectory.file(
            "dev/brahmkshatriya/nanowasm/generated/NanoWasmBundledExtensions.kt",
        ).get().asFile
        output.parentFile.mkdirs()
        output.writeText(
            """
            package dev.brahmkshatriya.nanowasm.generated

            import dev.brahmkshatriya.nanowasm.NanoWasmBundledExtension

            public object NanoWasmBundledExtensions {
                public const val runtimeManifestResourcePath: String = "files/nanowasm/runtime/runtime.tsv"
                public const val extensionIndexResourcePath: String = "files/nanowasm/extensions.tsv"

                public val all: List<NanoWasmBundledExtension> = listOf(
            $entries
                )

                public fun get(id: String): NanoWasmBundledExtension =
                    all.firstOrNull { it.id == id } ?: error("Unknown bundled NanoWasm extension: ${'$'}id")

            $named
            }
            """.trimIndent() + "\n",
        )
    }

    private fun quoteKotlin(value: String): String = buildString {
        append('"')
        value.forEach { char ->
            when (char) {
                '\\' -> append("\\\\")
                '"' -> append("\\\"")
                '\n' -> append("\\n")
                '\r' -> append("\\r")
                '\t' -> append("\\t")
                else -> append(char)
            }
        }
        append('"')
    }

    private fun toKotlinIdentifier(id: String): String {
        val pieces = id.split(Regex("[^A-Za-z0-9]+")).filter(String::isNotBlank)
        val raw = pieces.mapIndexed { index, piece ->
            if (index == 0) piece.replaceFirstChar(Char::lowercaseChar)
            else piece.replaceFirstChar(Char::uppercaseChar)
        }.joinToString("").ifBlank { "extension" }
        return if (raw.firstOrNull()?.isDigit() == true) "extension$raw" else raw
    }
}

private data class RuntimeKlib(
    val file: File,
    val uniqueName: String,
    val outputName: String,
)

@DisableCachingByDefault(because = "Runs the external Kotlin/Wasm compiler and native wasm-type-pruner")
abstract class BuildNanoWasmRuntimeTask @Inject constructor(
    private val execOperations: ExecOperations,
) : DefaultTask() {
    @get:Classpath
    abstract val runtimeKlibs: ConfigurableFileCollection

    @get:Classpath
    abstract val compilerClasspath: ConfigurableFileCollection

    @get:InputFile
    @get:PathSensitive(PathSensitivity.NONE)
    abstract val typePruner: RegularFileProperty

    @get:Input
    @get:Optional
    abstract val optimizeWasm: Property<Boolean>

    @get:Input
    @get:Optional
    abstract val wasmOptExecutable: Property<String>

    @get:Internal
    abstract val gradleUserHomePath: Property<String>

    @get:Internal
    abstract val offlineMode: Property<Boolean>

    @get:Internal
    abstract val autoDownloadBinaryen: Property<Boolean>

    @get:OutputDirectory
    abstract val outputDirectory: DirectoryProperty

    @TaskAction
    fun buildRuntime() {
        val output = outputDirectory.get().asFile.apply {
            deleteRecursively()
            mkdirs()
        }
        val scratch = File(temporaryDir, "compiled").apply {
            deleteRecursively()
            mkdirs()
        }
        val klibs = readRuntimeKlibs()
        val byName = klibs.associateBy(RuntimeKlib::uniqueName)
        val compileOrder = klibs.sortedWith(compareBy({ it.uniqueName != "kotlin" }, { it.uniqueName }))
        val compiled = compileAllModules(compileOrder, klibs, scratch)

        val pruner = typePruner.get().asFile
        val shouldOptimize = optimizeWasm.getOrElse(true)
        val wasmOpt = if (shouldOptimize) {
            findWasmOptExecutable(
                explicitPath = wasmOptExecutable.orNull,
                gradleUserHome = gradleUserHomePath.orNull?.let(::File),
                offlineMode = offlineMode.getOrElse(false),
                autoDownload = autoDownloadBinaryen.getOrElse(true),
                logger = logger,
            )
        } else {
            null
        }
        val processed = linkedMapOf<String, File>()
        val actualDependencies = linkedMapOf<String, Set<String>>()
        for (entry in compileOrder) {
            val safe = entry.uniqueName.replace(Regex("[^A-Za-z0-9._-]+"), "_")
            val stripped = File(temporaryDir, "stripped-$safe.wasm")
            val pruned = File(temporaryDir, "pruned-$safe.wasm")
            stripWasmMetadata(checkNotNull(compiled[entry.uniqueName]), stripped)
            val tagArg = if (entry.uniqueName == "kotlin") "--export-exception-tag" else "--import-exception-tag"
            runTypePruner(pruner, stripped, pruned, listOf(tagArg))
            val finalModule = if (wasmOpt != null) {
                val optimized = File(temporaryDir, "wasm-opt-$safe.wasm")
                val validated = File(temporaryDir, "validated-$safe.wasm")
                runWasmOpt(wasmOpt, pruned, optimized, forRuntimeModule = true, logger = logger)
                runTypePruner(pruner, optimized, validated)
                validated
            } else {
                pruned
            }
            processed[entry.uniqueName] = finalModule
            actualDependencies[entry.uniqueName] = readImportModules(pruner, finalModule)
                .mapNotNull { module ->
                    if (module.startsWith("<") && module.endsWith(">")) {
                        module.substring(1, module.length - 1).takeIf(byName::containsKey)
                    } else {
                        null
                    }
                }
                .filterNot { it == entry.uniqueName }
                .toSet()
        }
        val ordered = topologicalOrder(klibs, actualDependencies)

        val manifest = mutableListOf<String>()
        ordered.forEachIndexed { index, entry ->
            val fileName = "${index.toString().padStart(2, '0')}.wasm"
            checkNotNull(processed[entry.uniqueName]).copyTo(File(output, fileName), overwrite = true)
            manifest += "<${entry.uniqueName}>\t$fileName"
        }
        File(output, "runtime.tsv").writeText(manifest.joinToString("\n", postfix = "\n"))
    }

    private fun readRuntimeKlibs(): List<RuntimeKlib> {
        val klibs = runtimeKlibs.files.filter(File::exists).map { file ->
            val properties = readKlibProperties(file)
            val uniqueName = properties.getProperty("unique_name")
                ?: throw GradleException("KLIB has no unique_name: $file")
            RuntimeKlib(
                file = file,
                uniqueName = uniqueName,
                outputName = properties.getProperty("jsOutputName")
                    ?: uniqueName.replace(Regex("[^A-Za-z0-9._-]+"), "_"),
            )
        }
        val duplicates = klibs.groupBy(RuntimeKlib::uniqueName).filterValues { it.size > 1 }
        if (duplicates.isNotEmpty()) {
            throw GradleException("Duplicate Wasm runtime KLIB unique names: ${duplicates.keys}")
        }
        return klibs
    }

    private fun compileAllModules(
        compileOrder: List<RuntimeKlib>,
        klibs: List<RuntimeKlib>,
        scratch: File,
    ): Map<String, File> {
        val allLibraries = klibs.joinToString(File.pathSeparator) { it.file.absolutePath }
        val compiled = linkedMapOf<String, File>()
        compileOrder.forEach { entry ->
            val moduleDir = File(scratch, entry.outputName).apply { mkdirs() }
            val libraries = klibs
                .asSequence()
                .filterNot { it.file == entry.file }
                .joinToString(File.pathSeparator) { it.file.absolutePath }
            execOperations.javaexec {
                classpath(compilerClasspath)
                mainClass.set("org.jetbrains.kotlin.cli.js.KotlinWasmCompiler")
                maxHeapSize = "3g"
                jvmArgs("--enable-native-access=ALL-UNNAMED")
                args(
                    "-Xinclude=${entry.file.absolutePath}",
                    "-Xir-produce-js",
                    "-main", "call",
                    "-Xmulti-platform",
                    "-ir-output-dir", moduleDir.absolutePath,
                    "-Xwasm-debug-info=false",
                    "-Xir-module-name=${entry.uniqueName}",
                    "-Xwasm-target=wasm-wasi",
                    "-Xir-dce",
                    "-Xwasm-included-module-only",
                    "-libraries", libraries.ifBlank { allLibraries },
                    "-ir-output-name=${entry.outputName}",
                )
            }.assertNormalExitValue()
            val wasm = File(moduleDir, "${entry.outputName}.wasm")
            if (!wasm.isFile) throw GradleException("Kotlin compiler did not emit $wasm")
            compiled[entry.uniqueName] = wasm
        }
        return compiled
    }

    private fun topologicalOrder(
        entries: List<RuntimeKlib>,
        dependencies: Map<String, Set<String>>,
    ): List<RuntimeKlib> {
        val remaining = entries.associateBy(RuntimeKlib::uniqueName).toMutableMap()
        val emitted = linkedSetOf<String>()
        val result = mutableListOf<RuntimeKlib>()
        while (remaining.isNotEmpty()) {
            val ready = remaining.values
                .filter { entry -> dependencies[entry.uniqueName].orEmpty().all(emitted::contains) }
                .sortedWith(compareBy({ it.uniqueName != "kotlin" }, { it.uniqueName }))
            if (ready.isEmpty()) {
                val unresolved = remaining.keys.associateWith { name ->
                    dependencies[name].orEmpty().filter { it in remaining.keys }
                }
                throw GradleException("Cyclic/unresolved Wasm runtime imports: $unresolved")
            }
            for (entry in ready) {
                remaining.remove(entry.uniqueName)
                emitted += entry.uniqueName
                result += entry
            }
        }
        return result
    }
}
