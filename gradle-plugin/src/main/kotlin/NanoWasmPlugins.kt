package dev.brahmkshatriya.nanowasm.gradle

import org.gradle.api.Action
import org.gradle.api.Named
import org.gradle.api.NamedDomainObjectContainer
import org.gradle.api.Plugin
import org.gradle.api.Project
import org.gradle.api.Task
import org.gradle.api.artifacts.Configuration
import org.gradle.api.attributes.Attribute
import org.gradle.api.attributes.Bundling
import org.gradle.api.attributes.Category
import org.gradle.api.attributes.LibraryElements
import org.gradle.api.attributes.Usage
import org.gradle.api.attributes.java.TargetJvmEnvironment
import org.gradle.api.file.ConfigurableFileCollection
import org.gradle.api.file.RegularFile
import org.gradle.api.model.ObjectFactory
import org.gradle.api.plugins.ExtensionAware
import org.gradle.api.provider.ListProperty
import org.gradle.api.provider.Property
import org.gradle.api.provider.Provider
import org.gradle.api.tasks.Sync
import org.gradle.api.tasks.TaskProvider
import org.gradle.kotlin.dsl.dependencies
import org.gradle.kotlin.dsl.getByType
import org.gradle.kotlin.dsl.named
import org.gradle.kotlin.dsl.register
import org.gradle.language.jvm.tasks.ProcessResources
import org.jetbrains.kotlin.gradle.ExperimentalWasmDsl
import org.jetbrains.kotlin.gradle.dsl.KotlinMultiplatformExtension
import org.jetbrains.kotlin.gradle.plugin.KotlinPlatformType
import java.security.MessageDigest
import javax.inject.Inject

private val SDK_VERSION: String =
    NanoWasmExtensionPlugin::class.java.`package`.implementationVersion ?: "0.1.5"
private val GUEST_RUNTIME_COORDINATE: String
    get() = "dev.brahmkshatriya.nanowasm:guest-runtime:$SDK_VERSION"
private const val SERIALIZATION_CBOR_COORDINATE: String =
    "org.jetbrains.kotlinx:kotlinx-serialization-cbor:1.13.0"
private val NANOWASM_ARTIFACT_ATTRIBUTE: Attribute<String> =
    Attribute.of("dev.brahmkshatriya.nanowasm.artifact", String::class.java)
private const val NANOWASM_RUNTIME_CATEGORY: String = "nanowasm-runtime-bundle"

public open class NanoWasmDependencySet internal constructor(
    private val setName: String,
) : Named {
    private val values = mutableListOf<Any>()
    private val subscribers = mutableListOf<(Any) -> Unit>()

    override fun getName(): String = setName

    public fun add(dependency: Any) {
        values += dependency
        subscribers.forEach { it(dependency) }
    }

    internal fun subscribe(consumer: (Any) -> Unit) {
        values.forEach(consumer)
        subscribers += consumer
    }
}

public open class NanoWasmSettings @Inject constructor(
    @Suppress("unused")
    private val project: Project,
    objects: ObjectFactory,
) {
    public val extensionApis: NamedDomainObjectContainer<NanoWasmDependencySet> =
        objects.domainObjectContainer(NanoWasmDependencySet::class.java) { name ->
            NanoWasmDependencySet(name)
        }

    public fun extensionApi(name: String, configure: Action<in NanoWasmDependencySet>) {
        configure.execute(extensionApis.maybeCreate(name))
    }
}

public class NanoWasmDependencyCollector internal constructor(
    private val project: Project,
    private val configuration: Configuration,
    private val settings: NanoWasmSettings,
) {
    public fun add(dependency: Any) {
        project.dependencies.add(configuration.name, dependency)
    }

    public fun from(set: NanoWasmDependencySet) {
        set.subscribe(::add)
    }

    public fun useExtensionApi(name: String) {
        from(settings.extensionApis.maybeCreate(name))
    }
}

public open class NanoWasmExtensionSettings internal constructor(
    project: Project,
    objects: ObjectFactory,
    compileOnlyConfiguration: Configuration,
    settings: NanoWasmSettings,
) {
    public val extensionId: Property<String> = objects.property(String::class.java)
    public val displayName: Property<String> = objects.property(String::class.java)
    public val extensionVersion: Property<String> = objects.property(String::class.java)
    public val apiVersion: Property<Int> = objects.property(Int::class.java)
    public val capabilities: ListProperty<String> = objects.listProperty(String::class.java)
    public val implementationClass: Property<String> = objects.property(String::class.java)
    public val contractInterface: Property<String> = objects.property(String::class.java)
    public val generatedSourceDirectories: ConfigurableFileCollection = objects.fileCollection()
    private val compileOnly = NanoWasmDependencyCollector(project, compileOnlyConfiguration, settings)

    public fun compileOnlyDependencies(configure: Action<in NanoWasmDependencyCollector>) {
        configure.execute(compileOnly)
    }

    public fun capabilities(vararg values: String) {
        capabilities.addAll(values.toList())
    }

    @Suppress("unused")
    public fun generatedSource(directory: Any, builtBy: Any) {
        generatedSourceDirectories.from(directory)
        generatedSourceDirectories.builtBy(builtBy)
    }
}

public open class NanoWasmHostSettings internal constructor(
    project: Project,
    runtimeConfiguration: Configuration,
    extensionConfiguration: Configuration,
    settings: NanoWasmSettings,
    objects: ObjectFactory,
) {
    public val contractInterface: Property<String> = objects.property(String::class.java)
    private val runtime = NanoWasmDependencyCollector(project, runtimeConfiguration, settings)
    private val extensions = NanoWasmDependencyCollector(project, extensionConfiguration, settings)
    private var bundlingEnabled: Boolean = false
    private var bundlingCallback: (() -> Unit)? = null
    private val composeRuntimeTargets = mutableListOf<Pair<Any?, String>>()
    private var composeRuntimeCallback: ((Any?, String) -> Unit)? = null
    private val jvmRuntimeTargets = mutableListOf<Pair<Any?, String>>()
    private var jvmRuntimeCallback: ((Any?, String) -> Unit)? = null

    public fun runtimeDependencies(configure: Action<in NanoWasmDependencyCollector>) {
        configure.execute(runtime)
    }

    @Suppress("unused")
    public fun bundleComposeRuntime(resourcePath: String = "files/nanowasm/runtime") {
        addComposeRuntime(null, resourcePath)
    }

    @Suppress("unused")
    public fun bundleComposeRuntime(hostProject: Any, resourcePath: String = "files/nanowasm/runtime") {
        addComposeRuntime(hostProject, resourcePath)
    }

    @Suppress("unused")
    public fun bundleJvmRuntime(resourcePath: String = "nanowasm/runtime") {
        addJvmRuntime(null, resourcePath)
    }

    @Suppress("unused")
    public fun bundleJvmRuntime(hostProject: Any, resourcePath: String = "nanowasm/runtime") {
        addJvmRuntime(hostProject, resourcePath)
    }

    public fun bundleExtension(dependency: Any) {
        if (!bundlingEnabled) {
            bundlingEnabled = true
            bundlingCallback?.invoke()
        }
        extensions.add(dependency)
    }

    private fun addComposeRuntime(hostProject: Any?, resourcePath: String) {
        composeRuntimeTargets += hostProject to resourcePath
        composeRuntimeCallback?.invoke(hostProject, resourcePath)
    }

    private fun addJvmRuntime(hostProject: Any?, resourcePath: String) {
        jvmRuntimeTargets += hostProject to resourcePath
        jvmRuntimeCallback?.invoke(hostProject, resourcePath)
    }

    internal fun onBundlingEnabled(callback: () -> Unit) {
        bundlingCallback = callback
        if (bundlingEnabled) callback()
    }

    internal fun onComposeRuntimeBundled(callback: (Any?, String) -> Unit) {
        composeRuntimeCallback = callback
        composeRuntimeTargets.forEach { callback(it.first, it.second) }
    }

    internal fun onJvmRuntimeBundled(callback: (Any?, String) -> Unit) {
        jvmRuntimeCallback = callback
        jvmRuntimeTargets.forEach { callback(it.first, it.second) }
    }
}

private fun Project.isIdeGradleSync(): Boolean {
    if (providers.systemProperty("idea.sync.active").map(String::toBoolean).orElse(false).get()) {
        return true
    }
    val requested = gradle.startParameter.taskNames
    return requested.isNotEmpty() && requested.all { taskName ->
        val simpleName = taskName.substringAfterLast(':')
        simpleName == "prepareKotlinIdeaImport" || simpleName == "prepareKotlinBuildScriptModel"
    }
}

private fun Project.nanowasmSettings(): NanoWasmSettings =
    extensions.findByType(NanoWasmSettings::class.java)
        ?: extensions.create("nanowasm", NanoWasmSettings::class.java, this, objects)

private fun Project.guestRuntimeDependency(): Any =
    rootProject.findProject(":lib:guest-runtime")
        ?: GUEST_RUNTIME_COORDINATE

private fun Project.configureWasmWasiKlibAttributes(configuration: Configuration) {
    configuration.attributes {
        attribute(Category.CATEGORY_ATTRIBUTE, objects.named(Category.LIBRARY))
        attribute(Usage.USAGE_ATTRIBUTE, objects.named("kotlin-api"))
        attribute(Bundling.BUNDLING_ATTRIBUTE, objects.named(Bundling.EXTERNAL))
        attribute(LibraryElements.LIBRARY_ELEMENTS_ATTRIBUTE, objects.named("klib"))
        attribute(
            TargetJvmEnvironment.TARGET_JVM_ENVIRONMENT_ATTRIBUTE,
            objects.named(TargetJvmEnvironment::class.java, "non-jvm"),
        )
        attribute(KotlinPlatformType.attribute, KotlinPlatformType.wasm)

        @Suppress("UNCHECKED_CAST")
        val wasmTargetClass = Class.forName(
            "org.jetbrains.kotlin.gradle.targets.js.KotlinWasmTargetAttribute",
        ) as Class<Any>
        val wasmTargetAttribute = Attribute.of("org.jetbrains.kotlin.wasm.target", wasmTargetClass)
        val wasi = wasmTargetClass.enumConstants.first { (it as Named).name == "wasi" }
        attribute(wasmTargetAttribute, wasi)
    }
}

private fun Project.contractToolClasspath(): Configuration {
    configurations.findByName("nanowasmContractTool")?.let { return it }
    return configurations.create("nanowasmContractTool") {
        isCanBeConsumed = false
        isCanBeResolved = true
        description = "Isolated Kotlin KLIB ABI reader used by generated NanoWasm contracts."
    }.also { configuration ->
        dependencies.add(configuration.name, "org.jetbrains.kotlin:kotlin-compiler-embeddable:2.5.0")
    }
}

private data class TypePrunerRegistration(
    val task: TaskProvider<out Task>,
    val output: Provider<RegularFile>,
)

private fun computeBundledPrunerRevision(): String {
    val digest = MessageDigest.getInstance("SHA-256")
    for (resource in listOf("/wasm-type-pruner/main.rs", "/wasm-type-pruner/Cargo.lock")) {
        NanoWasmExtensionPlugin::class.java.getResourceAsStream(resource)?.use { input ->
            digest.update(input.readBytes())
        }
    }
    return digest.digest().joinToString("") { "%02x".format(it) }
}

private fun Project.registerTypePruner(): TypePrunerRegistration {
    val root = rootProject
    val taskName = "buildNanowasmTypePruner"
    val suffix = if (System.getProperty("os.name").startsWith("Windows", ignoreCase = true)) ".exe" else ""
    val output = root.layout.buildDirectory.file("nanowasm/tools/wasm-type-pruner$suffix")
    val existing = root.tasks.findByName(taskName)
    val task = if (existing != null) {
        root.tasks.named(taskName)
    } else {
        val revision = computeBundledPrunerRevision()
        root.tasks.register<BuildWasmTypePrunerTask>(taskName) {
            group = "nanowasm"
            description = "Builds or extracts the shared GC type-pruning helper for NanoWasm Wasm artifacts."
            prebuiltExecutable.convention(
                root.providers.gradleProperty("nanowasmTypePruner")
                    .orElse(root.providers.environmentVariable("NANOWASM_TYPE_PRUNER")),
            )
            prunerRevision.convention(revision)
            rootProjectDirectory.convention(root.layout.projectDirectory)
            outputExecutable.convention(output)
        }
    }
    return TypePrunerRegistration(task, output)
}

/** Gradle plugin `dev.brahmkshatriya.nanowasm.extension`. */
class NanoWasmExtensionPlugin : Plugin<Project> {
    override fun apply(project: Project) = with(project) {
        val projectName = name
        pluginManager.apply("org.jetbrains.kotlin.multiplatform")
        val sharedSettings = nanowasmSettings()
        val contractTool = contractToolClasspath()

        extensions.getByType<KotlinMultiplatformExtension>().apply {
            if (targets.findByName("wasmWasi") == null) {
                @OptIn(ExperimentalWasmDsl::class)
                wasmWasi { wasmtime() }
            }
        }

        val compileOnly = configurations.named("wasmWasiMainCompileOnly").get()
        val settings = extensions.create(
            "nanowasmExtension",
            NanoWasmExtensionSettings::class.java,
            this,
            objects,
            compileOnly,
            sharedSettings,
        )
        settings.extensionId.convention(projectName)
        settings.displayName.convention(projectName)
        settings.extensionVersion.convention(providers.provider { project.version.toString() })
        settings.apiVersion.convention(2)
        settings.capabilities.convention(emptyList())
        dependencies.add(compileOnly.name, guestRuntimeDependency())
        dependencies.add(compileOnly.name, SERIALIZATION_CBOR_COORDINATE)

        val generatedAdapter = tasks.register<GenerateNanoWasmExtensionAdapterTask>(
            "generateNanowasmExtensionAdapter",
        ) {
            apiKlibs.from(configurations.named("wasmWasiCompileClasspath"))
            toolClasspath.from(contractTool)
            implementationClass.set(settings.implementationClass)
            contractInterface.set(settings.contractInterface)
            outputDirectory.convention(layout.buildDirectory.dir("generated/nanowasmExtension/kotlin"))
        }

        extensions.getByType<KotlinMultiplatformExtension>()
            .sourceSets.named("wasmWasiMain") {
                kotlin.srcDir(settings.generatedSourceDirectories)
                kotlin.srcDir(generatedAdapter.flatMap { it.outputDirectory })
            }
        tasks.matching { it.name == "compileKotlinWasmWasi" }.configureEach {
            dependsOn(settings.generatedSourceDirectories, generatedAdapter)
        }

        val providedRuntimeClasspath = configurations.create("nanowasmProvidedRuntimeClasspath") {
            isCanBeConsumed = false
            isCanBeResolved = true
            extendsFrom(compileOnly)
            description = "Resolved host-provided Wasm/WASI runtime KLIBs kept as external Wasm imports."
            configureWasmWasiKlibAttributes(this)
        }

        val compiler = configurations.create("nanowasmExtensionCompiler") {
            isCanBeConsumed = false
            isCanBeResolved = true
            description = "Kotlin/Wasm compiler used for the extension's open-world export link."
        }
        dependencies {
            add(compiler.name, "org.jetbrains.kotlin:kotlin-compiler-embeddable:2.5.0")
        }

        val pruner = registerTypePruner()
        val export = tasks.register<ExportNanoWasmExtensionTask>("exportNanowasmExtension") {
            group = "nanowasm"
            description = "Exports the production Wasm extension with custom dependencies bundled and dead GC types pruned."
            dependsOn("compileKotlinWasmWasi", pruner.task)
            extensionKlib.convention(layout.buildDirectory.dir("classes/kotlin/wasmWasi/main"))
            externalLibraries.from(configurations.named("wasmWasiCompileClasspath"))
            hostRuntimeLibraries.from(providedRuntimeClasspath)
            compilerClasspath.from(compiler)
            typePruner.convention(pruner.output)
            optimizeWasm.convention(
                providers.gradleProperty("nanowasmOptimize").map(String::toBoolean).orElse(true),
            )
            wasmOptExecutable.convention(
                providers.gradleProperty("nanowasmWasmOpt")
                    .orElse(providers.environmentVariable("NANOWASM_WASM_OPT")),
            )
            gradleUserHomePath.convention(gradle.gradleUserHomeDir.absolutePath)
            offlineMode.convention(gradle.startParameter.isOffline)
            autoDownloadBinaryen.convention(
                providers.gradleProperty("nanowasmDownloadBinaryen")
                    .orElse(providers.environmentVariable("NANOWASM_DOWNLOAD_BINARYEN"))
                    .map(String::toBoolean)
                    .orElse(true),
            )
            extensionId.set(settings.extensionId)
            extensionName.set(settings.displayName)
            extensionVersion.set(settings.extensionVersion)
            apiVersion.set(settings.apiVersion)
            contractInterface.set(settings.contractInterface)
            capabilities.set(settings.capabilities)
            outputWasm.convention(layout.buildDirectory.file("nanowasm/extension/extension.wasm"))
            outputManifest.convention(layout.buildDirectory.file("nanowasm/extension/extension.properties"))
        }

        val extensionElements = configurations.create("nanowasmExtensionElements") {
            isCanBeConsumed = true
            isCanBeResolved = false
            description = "Packaged NanoWasm extension artifact consumed by host projects."
            attributes {
                attribute(Category.CATEGORY_ATTRIBUTE, objects.named(Category.LIBRARY))
                attribute(NANOWASM_ARTIFACT_ATTRIBUTE, "extension-bundle")
            }
        }
        artifacts.add(extensionElements.name, layout.buildDirectory.dir("nanowasm/extension")) {
            builtBy(export)
            type = "directory"
        }
        Unit
    }
}

/** Gradle plugin `dev.brahmkshatriya.nanowasm.host`. */
class NanoWasmHostPlugin : Plugin<Project> {
    override fun apply(project: Project) = with(project) {
        val sharedSettings = nanowasmSettings()
        val contractTool = contractToolClasspath()
        val extensionArtifacts = configurations.create("nanowasmExtensions") {
            isCanBeConsumed = false
            isCanBeResolved = true
            description = "Resolved packaged NanoWasm extension artifacts."
            attributes {
                attribute(Category.CATEGORY_ATTRIBUTE, objects.named(Category.LIBRARY))
                attribute(NANOWASM_ARTIFACT_ATTRIBUTE, "extension-bundle")
            }
        }
        val runtime = configurations.create("nanowasmRuntime") {
            isCanBeConsumed = false
            isCanBeResolved = false
            description = "Libraries and modules provided by the host to NanoWasm extensions."
        }
        val runtimeClasspath = configurations.create("nanowasmRuntimeClasspath") {
            isCanBeConsumed = false
            isCanBeResolved = true
            extendsFrom(runtime)
            description = "Resolved Wasm/WASI KLIB graph used to build the host runtime bundle."
            configureWasmWasiKlibAttributes(this)
        }
        val hostSettings = extensions.create(
            "nanowasmHost",
            NanoWasmHostSettings::class.java,
            this,
            runtime,
            extensionArtifacts,
            sharedSettings,
            objects,
        )
        dependencies.add(runtime.name, guestRuntimeDependency())

        afterEvaluate {
            configureHostProxyGeneration(this, hostSettings, runtimeClasspath, contractTool)
        }

        val compiler = configurations.create("nanowasmRuntimeCompiler") {
            isCanBeConsumed = false
            isCanBeResolved = true
            description = "Kotlin/Wasm compiler used to split the host runtime into open-world modules."
        }
        dependencies {
            add(compiler.name, "org.jetbrains.kotlin:kotlin-compiler-embeddable:2.5.0")
        }

        val pruner = registerTypePruner()
        val runtimeBundle = tasks.register<BuildNanoWasmRuntimeTask>("buildNanowasmRuntime") {
            group = "nanowasm"
            description = "Builds, strips, prunes, and manifests the host NanoWasm runtime modules."
            dependsOn(pruner.task)
            runtimeKlibs.from(runtimeClasspath)
            compilerClasspath.from(compiler)
            typePruner.convention(pruner.output)
            optimizeWasm.convention(
                providers.gradleProperty("nanowasmOptimize").map(String::toBoolean).orElse(true),
            )
            wasmOptExecutable.convention(
                providers.gradleProperty("nanowasmWasmOpt")
                    .orElse(providers.environmentVariable("NANOWASM_WASM_OPT")),
            )
            gradleUserHomePath.convention(gradle.gradleUserHomeDir.absolutePath)
            offlineMode.convention(gradle.startParameter.isOffline)
            autoDownloadBinaryen.convention(
                providers.gradleProperty("nanowasmDownloadBinaryen")
                    .orElse(providers.environmentVariable("NANOWASM_DOWNLOAD_BINARYEN"))
                    .map(String::toBoolean)
                    .orElse(true),
            )
            outputDirectory.convention(layout.buildDirectory.dir("nanowasm/runtime"))
        }

        val runtimeElements = configurations.create("nanowasmRuntimeElements") {
            isCanBeConsumed = true
            isCanBeResolved = false
            description = "Built NanoWasm host runtime bundle consumed by packaging/UI projects."
            attributes {
                attribute(Category.CATEGORY_ATTRIBUTE, objects.named(NANOWASM_RUNTIME_CATEGORY))
                attribute(NANOWASM_ARTIFACT_ATTRIBUTE, "runtime-bundle")
            }
        }
        artifacts.add(runtimeElements.name, layout.buildDirectory.dir("nanowasm/runtime")) {
            builtBy(runtimeBundle)
            type = "directory"
        }

        configureRuntimeBundling(this, hostSettings, runtimeBundle, extensionArtifacts)
    }

    private fun configureRuntimeBundling(
        project: Project,
        hostSettings: NanoWasmHostSettings,
        runtimeBundle: TaskProvider<BuildNanoWasmRuntimeTask>,
        extensionArtifacts: Configuration,
    ) = with(project) {
        var externalRuntimeCount = 0
        fun resolveExternalRuntime(hostProject: Any): Configuration {
            val configName = if (externalRuntimeCount == 0) {
                "nanowasmExternalRuntime"
            } else {
                "nanowasmExternalRuntime$externalRuntimeCount"
            }
            externalRuntimeCount++
            return configurations.create(configName) {
                isCanBeConsumed = false
                isCanBeResolved = true
                description = "Resolved NanoWasm host runtime bundle from another project."
                attributes {
                    attribute(Category.CATEGORY_ATTRIBUTE, objects.named(NANOWASM_RUNTIME_CATEGORY))
                    attribute(NANOWASM_ARTIFACT_ATTRIBUTE, "runtime-bundle")
                }
            }.also { config -> dependencies.add(config.name, hostProject) }
        }

        var composeMergeTask: TaskProvider<Sync>? = null
        fun ensureComposeMergeTask(): TaskProvider<Sync> {
            composeMergeTask?.let { return it }
            val mergeTask = tasks.register<Sync>("mergeNanowasmComposeResources") {
                group = "nanowasm"
                description = "Merges commonMain Compose resources with NanoWasm runtime and extension bundles."
                from(layout.projectDirectory.dir("src/commonMain/composeResources"))
                into(layout.buildDirectory.dir("generated/nanowasmComposeResources"))
            }
            composeMergeTask = mergeTask
            if (!isIdeGradleSync()) {
                pluginManager.withPlugin("org.jetbrains.compose") {
                    wireComposeCustomDirectory(project, mergeTask)
                }
            }
            return mergeTask
        }

        hostSettings.onComposeRuntimeBundled { hostProject, resourcePath ->
            val normalizedPath = resourcePath.trim('/')
            val source: Any = if (hostProject == null) runtimeBundle else resolveExternalRuntime(hostProject)
            ensureComposeMergeTask().configure {
                from(source) {
                    if (normalizedPath.isNotEmpty()) into(normalizedPath)
                }
            }
        }

        hostSettings.onJvmRuntimeBundled { hostProject, resourcePath ->
            val normalizedPath = resourcePath.trim('/')
            val source: Any = if (hostProject == null) runtimeBundle else resolveExternalRuntime(hostProject)
            tasks.matching {
                it.name == "jvmProcessResources" ||
                    (it.name == "processResources" && !pluginManager.hasPlugin("org.jetbrains.kotlin.multiplatform"))
            }.configureEach {
                (this as? ProcessResources)?.from(source) {
                    if (normalizedPath.isNotEmpty()) into(normalizedPath)
                }
            }
        }

        hostSettings.onBundlingEnabled {
            val generatedResources = tasks.register<AssembleNanoWasmHostResourcesTask>(
                "assembleNanowasmHostResources",
            ) {
                dependsOn(runtimeBundle)
                runtimeDirectory.set(runtimeBundle.flatMap { it.outputDirectory })
                extensionBundles.from(extensionArtifacts)
                outputDirectory.convention(layout.buildDirectory.dir("generated/nanowasmHost/resources"))
            }
            val generatedArtifacts = tasks.register<GenerateNanoWasmArtifactsSourceTask>(
                "generateNanowasmArtifactsSource",
            ) {
                extensionBundles.from(extensionArtifacts)
                outputDirectory.convention(layout.buildDirectory.dir("generated/nanowasmHost/artifacts"))
            }
            pluginManager.withPlugin("org.jetbrains.kotlin.multiplatform") {
                extensions.getByType<KotlinMultiplatformExtension>()
                    .sourceSets.named("commonMain") {
                        kotlin.srcDir(generatedArtifacts.flatMap { it.outputDirectory })
                        resources.srcDir(generatedResources.flatMap { it.outputDirectory })
                    }
                tasks.matching { it.name.startsWith("compileKotlin") }.configureEach {
                    dependsOn(generatedArtifacts)
                }
            }
            ensureComposeMergeTask().configure {
                from(generatedResources.flatMap { it.outputDirectory })
            }
        }
    }

    private fun wireComposeCustomDirectory(project: Project, mergeTask: TaskProvider<Sync>) {
        val compose = project.extensions.findByName("compose") as? ExtensionAware ?: return
        val resources = compose.extensions.findByName("resources") ?: return
        val method = resources.javaClass.methods.firstOrNull { candidate ->
            candidate.name == "customDirectory" && candidate.parameterTypes.size == 2
        } ?: return
        method.invoke(resources, "commonMain", project.layout.dir(mergeTask.map { it.destinationDir }))
    }

    private fun configureHostProxyGeneration(
        project: Project,
        hostSettings: NanoWasmHostSettings,
        runtimeClasspath: Configuration,
        contractTool: Configuration,
    ) = with(project) {
        if (!hostSettings.contractInterface.isPresent) return
        val generatedProxy = tasks.register<GenerateNanoWasmHostProxyTask>(
            "generateNanowasmHostProxy",
        ) {
            apiKlibs.from(runtimeClasspath)
            toolClasspath.from(contractTool)
            contractInterface.set(hostSettings.contractInterface)
            outputDirectory.convention(layout.buildDirectory.dir("generated/nanowasmHost/kotlin"))
        }
        pluginManager.withPlugin("org.jetbrains.kotlin.multiplatform") {
            dependencies.add("commonMainImplementation", SERIALIZATION_CBOR_COORDINATE)
            extensions.getByType<KotlinMultiplatformExtension>()
                .sourceSets.named("commonMain") {
                    kotlin.srcDir(generatedProxy.flatMap { it.outputDirectory })
                }
            tasks.matching { it.name.startsWith("compileKotlin") }.configureEach {
                dependsOn(generatedProxy)
            }
        }
    }
}
