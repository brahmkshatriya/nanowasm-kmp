package dev.brahmkshatriya.nanowasm

internal actual fun createPlatformNanoWasmExtensionTransport(
    wasm: ByteArray,
    limits: NanoWasmLimits,
    httpHandler: NanoWasmHttpHandler?,
    storage: NanoWasmStorage?,
    runtime: NanoWasmRuntime?,
    maxArgumentBytes: Int,
    maxResultBytes: Int,
): NanoWasmExtensionTransport? = null
