package dev.brahmkshatriya.nanowasm.worker

import dev.brahmkshatriya.nanowasm.NANOWASM_EXTENSION_API_VERSION
import dev.brahmkshatriya.nanowasm.NanoWasmExtensionCapability
import dev.brahmkshatriya.nanowasm.NanoWasmExtensionLogger
import dev.brahmkshatriya.nanowasm.NanoWasmExtensionManifest
import dev.brahmkshatriya.nanowasm.NanoWasmExtensionTransport
import dev.brahmkshatriya.nanowasm.NanoWasmHostServices
import dev.brahmkshatriya.nanowasm.NanoWasmLimits
import dev.brahmkshatriya.nanowasm.NanoWasmLoadedExtension
import dev.brahmkshatriya.nanowasm.NanoWasmRuntime
import dev.brahmkshatriya.nanowasm.loadNanoWasmExtension
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock

data class NanoWasmWorkerConfig(
    val processNamePrefix: String = "nanowasm-",
    val zygoteProcessName: String = "${processNamePrefix}zygote",
    val useZygote: Boolean = true,
    val runtimeDirectory: String? = null,
    val cacheDirectory: String? = null,
    val workerExecutablePath: String? = null,
    val siblingWorkerName: String? = null,
    val fallbackInProcess: Boolean = true,
    val logger: NanoWasmExtensionLogger? = null,
)

class NanoWasmProcessWorkerPool(
    val config: NanoWasmWorkerConfig = NanoWasmWorkerConfig(),
) : AutoCloseable {
    private val backend: PlatformNanoWasmWorkerPool = createPlatformNanoWasmWorkerPool(config)
    private val fallbackRuntimeMutex = Mutex()
    private var cachedFallbackRuntime: NanoWasmRuntime? = null

    val isProcessIsolationSupported: Boolean
        get() = backend.isSupported

    suspend fun <T> loadExtension(
        wasm: ByteArray,
        extensionId: String = "",
        extensionName: String = extensionId,
        runtime: NanoWasmRuntime? = null,
        runtimeLoader: (suspend () -> NanoWasmRuntime?)? = null,
        manifest: NanoWasmExtensionManifest? = null,
        services: NanoWasmHostServices = NanoWasmHostServices(),
        limits: NanoWasmLimits = NanoWasmLimits(),
        maxArgumentBytes: Int = limits.maxHostCallBytes,
        maxResultBytes: Int = 16 * 1024 * 1024,
        proxyFactory: (NanoWasmExtensionTransport) -> T,
    ): NanoWasmLoadedExtension<T> {
        validateWorkerExtensionRequest(wasm, manifest, services, limits)
        val effectiveId = extensionId.ifBlank { manifest?.id.orEmpty() }
        val effectiveName = extensionName.ifBlank { manifest?.name ?: effectiveId }

        if (backend.isSupported) {
            val runtimeForWorker = if (config.runtimeDirectory.isNullOrBlank()) {
                runtime ?: resolveFallbackRuntime(runtimeLoader)
            } else {
                runtime
            }
            val loaded = backend.tryLoadExtension(
                wasm = wasm,
                extensionId = effectiveId,
                extensionName = effectiveName,
                runtime = runtimeForWorker,
                manifest = manifest,
                services = services,
                limits = limits,
                maxArgumentBytes = maxArgumentBytes,
                maxResultBytes = maxResultBytes,
                proxyFactory = proxyFactory,
            )
            if (loaded != null) return loaded
            check(config.fallbackInProcess) {
                "Failed to start isolated NanoWasm worker process for '$effectiveName' ($effectiveId)"
            }
        } else {
            check(config.fallbackInProcess) {
                "Isolated NanoWasm worker processes are not supported on this platform"
            }
        }

        val fallbackRuntime = runtime ?: resolveFallbackRuntime(runtimeLoader)
        return loadNanoWasmExtension(
            wasm = wasm,
            runtime = fallbackRuntime,
            manifest = manifest,
            services = services,
            limits = limits,
            maxArgumentBytes = maxArgumentBytes,
            maxResultBytes = maxResultBytes,
            proxyFactory = proxyFactory,
        )
    }

    override fun close() {
        backend.close()
    }

    private suspend fun resolveFallbackRuntime(
        runtimeLoader: (suspend () -> NanoWasmRuntime?)?,
    ): NanoWasmRuntime? {
        if (runtimeLoader == null) return null
        return fallbackRuntimeMutex.withLock {
            cachedFallbackRuntime ?: runtimeLoader()?.also { cachedFallbackRuntime = it }
        }
    }
}

internal interface PlatformNanoWasmWorkerPool {
    val isSupported: Boolean

    suspend fun <T> tryLoadExtension(
        wasm: ByteArray,
        extensionId: String,
        extensionName: String,
        runtime: NanoWasmRuntime?,
        manifest: NanoWasmExtensionManifest?,
        services: NanoWasmHostServices,
        limits: NanoWasmLimits,
        maxArgumentBytes: Int,
        maxResultBytes: Int,
        proxyFactory: (NanoWasmExtensionTransport) -> T,
    ): NanoWasmLoadedExtension<T>?

    fun close()
}

internal expect fun createPlatformNanoWasmWorkerPool(
    config: NanoWasmWorkerConfig,
): PlatformNanoWasmWorkerPool

private fun validateWorkerExtensionRequest(
    wasm: ByteArray,
    manifest: NanoWasmExtensionManifest?,
    services: NanoWasmHostServices,
    limits: NanoWasmLimits,
) {
    require(wasm.isNotEmpty()) { "wasm must not be empty" }
    require(limits.maxModuleBytes == 0 || wasm.size <= limits.maxModuleBytes) {
        "wasm module is too large: ${wasm.size} > ${limits.maxModuleBytes} bytes"
    }
    if (manifest == null) return
    require(manifest.apiVersion == NANOWASM_EXTENSION_API_VERSION) {
        "unsupported NanoWasm extension API version ${manifest.apiVersion}; host supports $NANOWASM_EXTENSION_API_VERSION"
    }
    val missing = manifest.capabilities.filterNot { capability -> hasCapability(capability, services) }
    require(missing.isEmpty()) {
        "extension ${manifest.id} requires host capabilities that were not granted: ${missing.joinToString()}"
    }
}

private fun hasCapability(
    capability: NanoWasmExtensionCapability,
    services: NanoWasmHostServices,
): Boolean = when (capability) {
    NanoWasmExtensionCapability.Http -> services.http != null
    NanoWasmExtensionCapability.WebSockets -> services.webSocket != null
    NanoWasmExtensionCapability.Tcp,
    NanoWasmExtensionCapability.Udp -> services.sockets != null
    NanoWasmExtensionCapability.PersistentStorage,
    NanoWasmExtensionCapability.CacheStorage,
    NanoWasmExtensionCapability.TemporaryStorage -> services.storage != null
    NanoWasmExtensionCapability.Credentials ->
        (services.http != null || services.webSocket != null) && services.credentials != null
    NanoWasmExtensionCapability.Logging -> services.logger != null
    NanoWasmExtensionCapability.Streaming -> services.resources != null
    NanoWasmExtensionCapability.HostResources -> services.remoteResources != null
}
