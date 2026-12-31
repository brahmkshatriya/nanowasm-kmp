package dev.brahmkshatriya.nanowasm.worker

import dev.brahmkshatriya.nanowasm.NanoWasmExtensionManifest
import dev.brahmkshatriya.nanowasm.NanoWasmExtensionTransport
import dev.brahmkshatriya.nanowasm.NanoWasmHostServices
import dev.brahmkshatriya.nanowasm.NanoWasmLimits
import dev.brahmkshatriya.nanowasm.NanoWasmLoadedExtension
import dev.brahmkshatriya.nanowasm.NanoWasmRuntime

internal actual fun createPlatformNanoWasmWorkerPool(
    config: NanoWasmWorkerConfig,
): PlatformNanoWasmWorkerPool = FallbackNanoWasmWorkerPool

private object FallbackNanoWasmWorkerPool : PlatformNanoWasmWorkerPool {
    override val isSupported: Boolean = false

    override suspend fun <T> tryLoadExtension(
        wasm: ByteArray,
        extensionId: String,
        extensionName: String,
        runtime: NanoWasmRuntime?,
        runtimeLoader: (suspend () -> NanoWasmRuntime?)?,
        manifest: NanoWasmExtensionManifest?,
        services: NanoWasmHostServices,
        limits: NanoWasmLimits,
        maxArgumentBytes: Int,
        maxResultBytes: Int,
        proxyFactory: (NanoWasmExtensionTransport) -> T,
    ): NanoWasmLoadedExtension<T>? = null

    override fun close() {}
}
