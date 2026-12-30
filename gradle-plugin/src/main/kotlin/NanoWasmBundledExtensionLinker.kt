package dev.brahmkshatriya.nanowasm.gradle

import org.jetbrains.kotlin.backend.common.phaser.then
import org.jetbrains.kotlin.backend.common.serialization.kotlinLibrary
import org.jetbrains.kotlin.backend.wasm.LoweredIrWithExtraArtifacts
import org.jetbrains.kotlin.backend.wasm.MultimoduleCompileOptions
import org.jetbrains.kotlin.backend.wasm.WasmBackendContext
import org.jetbrains.kotlin.backend.wasm.WasmIrModuleConfiguration
import org.jetbrains.kotlin.backend.wasm.WasmModuleDependencyImport
import org.jetbrains.kotlin.backend.wasm.ic.IrFactoryImplForWasmIC
import org.jetbrains.kotlin.backend.wasm.ir2wasm.ModuleReferencedDeclarations
import org.jetbrains.kotlin.backend.wasm.ir2wasm.WasmCompiledDependencyFileFragment
import org.jetbrains.kotlin.backend.wasm.ir2wasm.WasmCompiledFileFragment
import org.jetbrains.kotlin.backend.wasm.ir2wasm.WasmModuleFragmentGenerator
import org.jetbrains.kotlin.backend.wasm.ir2wasm.WasmModuleMetadataCache
import org.jetbrains.kotlin.backend.wasm.ir2wasm.hasDeclarations
import org.jetbrains.kotlin.backend.wasm.ir2wasm.makeProjection
import org.jetbrains.kotlin.cli.common.CLICompiler
import org.jetbrains.kotlin.cli.common.ExitCode
import org.jetbrains.kotlin.cli.common.arguments.KotlinWasmCompilerArguments
import org.jetbrains.kotlin.cli.common.messages.MessageCollector
import org.jetbrains.kotlin.cli.js.KotlinWebCompilerBase
import org.jetbrains.kotlin.cli.pipeline.ArgumentsPipelineArtifact
import org.jetbrains.kotlin.cli.pipeline.PipelineContext
import org.jetbrains.kotlin.cli.pipeline.web.WasmConfigurationPhase
import org.jetbrains.kotlin.cli.pipeline.web.WasmIntermediatePipelineArtifact
import org.jetbrains.kotlin.cli.pipeline.web.WasmLoweredIrPipelineArtifact
import org.jetbrains.kotlin.cli.pipeline.web.WebBackendPipelineArtifact
import org.jetbrains.kotlin.cli.pipeline.web.WebCliPipeline
import org.jetbrains.kotlin.cli.pipeline.web.wasm.WasmBackendIrGenerationPipelinePhase
import org.jetbrains.kotlin.cli.pipeline.web.wasm.WasmIrLinkingPipelinePhase
import org.jetbrains.kotlin.cli.pipeline.web.wasm.WasmIrLoadingPipelinePhase
import org.jetbrains.kotlin.cli.pipeline.web.wasm.WasmIrLoweringPipelinePhase
import org.jetbrains.kotlin.cli.pipeline.web.wasm.WasmOutputGenerationPipelinePhase
import org.jetbrains.kotlin.cli.pipeline.web.wasm.WasmWriteOutputsPipelinePhase
import org.jetbrains.kotlin.cli.pipeline.web.wasm.encodeModuleName
import org.jetbrains.kotlin.config.CompilerConfiguration
import org.jetbrains.kotlin.config.Services
import org.jetbrains.kotlin.config.phaser.CompilerPhase
import org.jetbrains.kotlin.ir.declarations.IdSignatureRetriever
import org.jetbrains.kotlin.ir.declarations.IrModuleFragment
import org.jetbrains.kotlin.ir.symbols.IrFunctionSymbol
import org.jetbrains.kotlin.ir.symbols.UnsafeDuringIrConstructionAPI
import org.jetbrains.kotlin.js.config.dce
import org.jetbrains.kotlin.js.config.outputName
import org.jetbrains.kotlin.js.config.sourceMap
import org.jetbrains.kotlin.js.config.useDebuggerCustomFormatters
import org.jetbrains.kotlin.library.jsOutputName
import org.jetbrains.kotlin.library.uniqueName
import org.jetbrains.kotlin.platform.TargetPlatform
import org.jetbrains.kotlin.platform.wasm.WasmPlatforms
import org.jetbrains.kotlin.util.PerformanceManager
import org.jetbrains.kotlin.wasm.config.WasmConfigurationKeys
import org.jetbrains.kotlin.wasm.config.wasmGenerateDwarf
import org.jetbrains.kotlin.wasm.config.wasmGenerateWat

/**
 * Isolated Kotlin/Wasm compiler entry point invoked by [ExportNanoWasmExtensionTask] when an extension
 * depends on custom KLIBs that are not part of the shared host runtime.
 *
 * Links the extension module together with every `--bundle-module <uniqueName>` KLIB into one output
 * `.wasm` module while keeping all host-provided runtime KLIBs as external Wasm imports.
 */
public object NanoWasmBundledExtensionLinkerMain {
    @JvmStatic
    public fun main(args: Array<String>) {
        val bundledModules = linkedSetOf<String>()
        var cursor = 0
        while (cursor < args.size) {
            val arg = args[cursor]
            if (arg == "--") {
                cursor++
                break
            }
            if (arg == "--bundle-module") {
                require(cursor + 1 < args.size) { "Missing value after --bundle-module" }
                bundledModules += args[cursor + 1]
                cursor += 2
                continue
            }
            break
        }
        val compilerArgs = args.copyOfRange(cursor, args.size)
        CLICompiler.doMain(WasmBundledExtensionCompiler(bundledModules), compilerArgs)
    }
}

private class WasmBundledExtensionCompiler(
    private val bundledUniqueNames: Set<String>,
) : KotlinWebCompilerBase<KotlinWasmCompilerArguments>() {
    override val platform: TargetPlatform = WasmPlatforms.unspecifiedWasmPlatform
    override fun executableScriptFileName(): String = "kotlinc-wasm"
    override fun createArguments(): KotlinWasmCompilerArguments = KotlinWasmCompilerArguments()

    override fun doExecutePhased(
        arguments: KotlinWasmCompilerArguments,
        services: Services,
        basicMessageCollector: MessageCollector,
    ): ExitCode = WasmBundledExtensionPipeline(
        defaultPerformanceManager = defaultPerformanceManager,
        bundledUniqueNames = bundledUniqueNames,
    ).execute(arguments, services, basicMessageCollector)
}

private class WasmBundledExtensionPipeline(
    defaultPerformanceManager: PerformanceManager,
    private val bundledUniqueNames: Set<String>,
) : WebCliPipeline<KotlinWasmCompilerArguments>(defaultPerformanceManager) {
    override val webConfigurationPhase: WasmConfigurationPhase = WasmConfigurationPhase

    override fun createCodeGenerationPhase(
        arguments: KotlinWasmCompilerArguments,
    ): CompilerPhase<PipelineContext, ArgumentsPipelineArtifact<KotlinWasmCompilerArguments>, out WebBackendPipelineArtifact> =
        WasmConfigurationPhase
            .then(WasmIrLoadingPipelinePhase)
            .then(WasmIrLinkingPipelinePhase)
            .then(WasmIrLoweringPipelinePhase)
            .then(WasmBundledIrGenerationPhase(bundledUniqueNames))
            .then(WasmOutputGenerationPipelinePhase)
            .then(WasmWriteOutputsPipelinePhase)
}

private class WasmBundledIrGenerationPhase(
    private val bundledUniqueNames: Set<String>,
) : WasmBackendIrGenerationPipelinePhase("WasmBundledIrGenerationPhase") {
    override fun executePhase(input: WasmLoweredIrPipelineArtifact): WasmIntermediatePipelineArtifact {
        val moduleConfig = compileBundledExtensionToWasmIr(
            configuration = input.configuration,
            loweredIr = input.loweredIr,
            isWasmStdlib = input.isWasmStdlib,
            bundledUniqueNames = bundledUniqueNames,
        )
        return WasmIntermediatePipelineArtifact(
            backendIr = listOf(moduleConfig),
            cacheGuard = null,
            configuration = input.configuration,
        )
    }
}

private fun compileBundledExtensionToWasmIr(
    configuration: CompilerConfiguration,
    loweredIr: LoweredIrWithExtraArtifacts,
    isWasmStdlib: Boolean,
    bundledUniqueNames: Set<String>,
): WasmIrModuleConfiguration {
    val backendContext = loweredIr.backendContext
    val signatureRetriever = backendContext.irFactory as IrFactoryImplForWasmIC
    val mainModule = backendContext.irModuleFragment
    val metadataCache = WasmModuleMetadataCache(backendContext)
    val fragmentGenerator = WasmModuleFragmentGenerator(
        backendContext = backendContext,
        wasmModuleMetadataCache = metadataCache,
        idSignatureRetriever = signatureRetriever,
        allowIncompleteImplementations = configuration.dce,
        skipCommentInstructions = !configuration.wasmGenerateWat,
        skipLocations = !configuration.wasmGenerateDwarf && !configuration.sourceMap,
    )

    val bundledModules = loweredIr.loweredIr.filter { module ->
        module === mainModule || module.klibUniqueName() in bundledUniqueNames
    }
    val bundledSet = bundledModules.toSet()

    val referencedDeclarations = ModuleReferencedDeclarations()
    val fragments = mutableListOf<WasmCompiledFileFragment>()
    for (module in bundledModules) {
        fragments += fragmentGenerator.generateAsSingleFileFragment(
            irModuleFragment = module,
            trackedTypes = null,
            trackedReferences = referencedDeclarations,
            enableMultimoduleExports = false,
        )
    }

    if (!isWasmStdlib) {
        referenceStdlibServiceFunctions(backendContext, signatureRetriever, referencedDeclarations)
    }

    val dependencyResolutionMap = readDependencyResolutionMap(configuration)
    val dependencyImports = linkedSetOf<WasmModuleDependencyImport>()
    val externalModules = loweredIr.loweredIr.filterNot { it in bundledSet }
    for (externalModule in externalModules) {
        val depFragment = fragmentGenerator.generateDependencyAsSingleFileFragment(externalModule)
        val projectedDeclarations = depFragment.definedDeclarations.makeProjection(referencedDeclarations)
        if (projectedDeclarations.hasDeclarations) {
            val depName = externalModule.name.asString()
            val depFileName = dependencyResolutionMap[depName] ?: externalModule.outputFileName()
            dependencyImports += WasmModuleDependencyImport(depName, depFileName)
        }
        fragments += WasmCompiledDependencyFileFragment(
            definedTypes = depFragment.definedTypes,
            definedDeclarations = projectedDeclarations,
        )
    }

    val stdlibModule = loweredIr.loweredIr.firstOrNull { it.klibUniqueName() == "kotlin" }
        ?: loweredIr.loweredIr.first()
    val stdlibModuleNameForImport = stdlibModule.name.asString().takeIf { !isWasmStdlib }
    configuration.useDebuggerCustomFormatters =
        configuration.useDebuggerCustomFormatters && stdlibModuleNameForImport == null

    val baseFileName = configuration.outputName ?: mainModule.outputFileName()
    return WasmIrModuleConfiguration(
        wasmCompiledFileFragments = fragments,
        configuration = configuration,
        moduleName = mainModule.name.asString(),
        baseFileName = baseFileName,
        typeScriptFragment = loweredIr.typeScriptFragment,
        multimoduleOptions = MultimoduleCompileOptions(
            stdlibModuleNameForImport = stdlibModuleNameForImport,
            dependencyModules = dependencyImports,
        ),
    )
}

@OptIn(UnsafeDuringIrConstructionAPI::class)
private fun referenceStdlibServiceFunctions(
    backendContext: WasmBackendContext,
    signatureRetriever: IdSignatureRetriever,
    referencedDeclarations: ModuleReferencedDeclarations,
) {
    val symbols = backendContext.wasmSymbols
    referenceFunction(signatureRetriever, referencedDeclarations, symbols.registerModuleDescriptor)
    referenceFunction(signatureRetriever, referencedDeclarations, symbols.createString)
    referenceFunction(signatureRetriever, referencedDeclarations, symbols.tryGetAssociatedObject)
    symbols.runRootSuites?.owner?.symbol?.let { runRootSuites ->
        referenceFunction(signatureRetriever, referencedDeclarations, runRootSuites)
    }
    if (backendContext.isWasmJsTarget) {
        referenceFunction(
            signatureRetriever,
            referencedDeclarations,
            symbols.jsRelatedSymbols.jsInteropAdapters.jsToKotlinStringAdapter,
        )
    }
}

@OptIn(UnsafeDuringIrConstructionAPI::class)
private fun referenceFunction(
    signatureRetriever: IdSignatureRetriever,
    referencedDeclarations: ModuleReferencedDeclarations,
    symbol: IrFunctionSymbol,
) {
    val signature = requireNotNull(signatureRetriever.declarationSignature(symbol.owner)) {
        "Missing IdSignature for stdlib service function ${symbol.owner.name}"
    }
    referencedDeclarations.functions += signature
}

private fun IrModuleFragment.klibUniqueName(): String {
    kotlinLibrary?.uniqueName?.let { return it }
    val raw = name.asString()
    return if (raw.startsWith("<") && raw.endsWith(">") && raw.length >= 2) {
        raw.substring(1, raw.length - 1)
    } else {
        raw
    }
}

private fun IrModuleFragment.outputFileName(): String =
    kotlinLibrary?.jsOutputName ?: encodeModuleName(name.asString())

private fun readDependencyResolutionMap(configuration: CompilerConfiguration): Map<String, String> {
    val raw = configuration.get(WasmConfigurationKeys.WASM_DEPENDENCY_RESOLUTION_MAP) ?: return emptyMap()
    return raw.split(',')
        .mapNotNull { entry ->
            val parts = entry.split(':')
            if (parts.size >= 2) parts[0] to parts[1] else null
        }
        .toMap()
}
