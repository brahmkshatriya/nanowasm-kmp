package dev.brahmkshatriya.nanowasm

import kotlin.concurrent.atomics.AtomicInt
import kotlin.concurrent.atomics.ExperimentalAtomicApi

/**
 * Resource limits applied to an untrusted Wasm instance.
 *
 * A value of `0` disables the corresponding limit where noted.
 */
data class NanoWasmLimits(
    val maxModuleBytes: Int = 16 * 1024 * 1024,
    val maxMemoryBytes: Long = 64L * 1024L * 1024L,
    val fuel: Long = 0L,
    val maxExecutionMillis: Long = 30_000L,
    val maxTableElements: Long = 1_000_000L,
    val maxHostCallBytes: Int = 1 * 1024 * 1024,
    val maxOutputBytes: Long = 1L * 1024L * 1024L,
    val maxHttpResponseBytes: Int = 16 * 1024 * 1024,
    val maxWasiPollMillis: Long = 1_000L,
) {
    init {
        require(maxModuleBytes >= 0) { "maxModuleBytes must be >= 0" }
        require(maxMemoryBytes >= 0) { "maxMemoryBytes must be >= 0" }
        require(fuel >= 0) { "fuel must be >= 0" }
        require(maxExecutionMillis >= 0) { "maxExecutionMillis must be >= 0" }
        require(maxTableElements >= 0) { "maxTableElements must be >= 0" }
        require(maxHostCallBytes >= 0) { "maxHostCallBytes must be >= 0" }
        require(maxOutputBytes >= 0) { "maxOutputBytes must be >= 0" }
        require(maxHttpResponseBytes >= 0) { "maxHttpResponseBytes must be >= 0" }
        require(maxWasiPollMillis >= 0) { "maxWasiPollMillis must be >= 0" }
    }
}

data class NanoWasmHttpHeader(
    val name: String,
    val value: String,
)

data class NanoWasmHttpRequest(
    val method: String,
    val url: String,
    val headers: List<NanoWasmHttpHeader> = emptyList(),
    val body: ByteArray = ByteArray(0),
) {
    override fun equals(other: Any?): Boolean =
        this === other || (
            other is NanoWasmHttpRequest &&
                method == other.method &&
                url == other.url &&
                headers == other.headers &&
                body.contentEquals(other.body)
            )

    override fun hashCode(): Int {
        var result = method.hashCode()
        result = 31 * result + url.hashCode()
        result = 31 * result + headers.hashCode()
        result = 31 * result + body.contentHashCode()
        return result
    }
}

data class NanoWasmHttpResponse(
    val statusCode: Int,
    val headers: List<NanoWasmHttpHeader> = emptyList(),
    val body: ByteArray = ByteArray(0),
) {
    init {
        require(statusCode in 100..599) { "statusCode must be between 100 and 599" }
    }

    override fun equals(other: Any?): Boolean =
        this === other || (
            other is NanoWasmHttpResponse &&
                statusCode == other.statusCode &&
                headers == other.headers &&
                body.contentEquals(other.body)
            )

    override fun hashCode(): Int {
        var result = statusCode
        result = 31 * result + headers.hashCode()
        result = 31 * result + body.contentHashCode()
        return result
    }
}

data class NanoWasmStorage(
    val backingPath: String,
    val guestPath: String = "/data",
    val readOnly: Boolean = false,
    val maxBytes: Long = 64L * 1024L * 1024L,
    val maxEntries: Int = 4_096,
    val maxFileBytes: Long = 16L * 1024L * 1024L,
) {
    init {
        require(backingPath.isNotBlank()) { "backingPath must not be blank" }
        require('\u0000' !in backingPath) { "backingPath must not contain NUL" }
        require(guestPath.startsWith('/')) { "guestPath must be absolute" }
        require(guestPath != "/") { "guestPath must not expose the guest filesystem root" }
        require('\u0000' !in guestPath) { "guestPath must not contain NUL" }
        require(maxBytes >= 0) { "maxBytes must be >= 0" }
        require(maxEntries >= 0) { "maxEntries must be >= 0" }
        require(maxFileBytes >= 0) { "maxFileBytes must be >= 0" }
    }
}

data class NanoWasmRuntimeModule(
    val name: String,
    val wasm: ByteArray,
) {
    init {
        require(name.isNotBlank()) { "runtime module name must not be blank" }
        require('\u0000' !in name) { "runtime module name must not contain NUL" }
        require(wasm.isNotEmpty()) { "runtime module wasm must not be empty" }
    }

    override fun equals(other: Any?): Boolean =
        this === other || (other is NanoWasmRuntimeModule && name == other.name && wasm.contentEquals(other.wasm))

    override fun hashCode(): Int = 31 * name.hashCode() + wasm.contentHashCode()
}

data class NanoWasmRuntime(
    val modules: List<NanoWasmRuntimeModule>,
) {
    init {
        require(modules.isNotEmpty()) { "runtime must contain at least one module" }
        require(modules.map { it.name }.distinct().size == modules.size) {
            "runtime module names must be unique"
        }
    }
}

data class NanoWasmRuntimeManifestEntry(
    val moduleName: String,
    val fileName: String,
)

fun parseNanoWasmRuntimeManifest(manifest: String): List<NanoWasmRuntimeManifestEntry> =
    manifest.lineSequence()
        .filter(String::isNotBlank)
        .map { line ->
            val separator = line.indexOf('\t')
            require(separator > 0 && separator < line.lastIndex) {
                "invalid NanoWasm runtime manifest entry: $line"
            }
            NanoWasmRuntimeManifestEntry(
                moduleName = line.substring(0, separator),
                fileName = line.substring(separator + 1),
            )
        }
        .toList()

suspend fun loadNanoWasmRuntime(
    manifest: String,
    loadModule: suspend (fileName: String) -> ByteArray,
): NanoWasmRuntime = NanoWasmRuntime(
    parseNanoWasmRuntimeManifest(manifest).map { entry ->
        NanoWasmRuntimeModule(entry.moduleName, loadModule(entry.fileName))
    },
)

fun interface NanoWasmHttpHandler {
    suspend fun execute(request: NanoWasmHttpRequest): NanoWasmHttpResponse
}

internal fun validateRuntimeModuleSizes(
    limits: NanoWasmLimits,
    runtime: NanoWasmRuntime?,
) {
    if (limits.maxModuleBytes == 0 || runtime == null) return
    runtime.modules.forEach { module ->
        require(module.wasm.size <= limits.maxModuleBytes) {
            "runtime module ${module.name} is too large: ${module.wasm.size} > ${limits.maxModuleBytes} bytes"
        }
    }
}

/** Entry point for compiling and instantiating WebAssembly modules with NanoWasm. */
object NanoWasm {
    fun compile(
        wasm: ByteArray,
        maxModuleBytes: Int = NanoWasmLimits().maxModuleBytes,
    ): NanoWasmModule {
        require(wasm.isNotEmpty()) { "wasm must not be empty" }
        require(maxModuleBytes >= 0) { "maxModuleBytes must be >= 0" }
        require(maxModuleBytes == 0 || wasm.size <= maxModuleBytes) {
            "wasm module is too large: ${wasm.size} > $maxModuleBytes bytes"
        }
        return NanoWasmModule(createPlatformNanoWasmModule(wasm))
    }

    fun load(
        wasm: ByteArray,
        limits: NanoWasmLimits = NanoWasmLimits(),
        httpHandler: NanoWasmHttpHandler? = null,
        storage: NanoWasmStorage? = null,
        runtime: NanoWasmRuntime? = null,
        imports: NanoWasmImports = NanoWasmImports.Empty,
    ): NanoWasmInstance {
        require(wasm.isNotEmpty()) { "wasm must not be empty" }
        require(limits.maxModuleBytes == 0 || wasm.size <= limits.maxModuleBytes) {
            "wasm module is too large: ${wasm.size} > ${limits.maxModuleBytes} bytes"
        }
        validateRuntimeModuleSizes(limits, runtime)
        return NanoWasmInstance(
            createPlatformNanoWasmInstance(wasm, limits, httpHandler, storage, runtime, imports),
        )
    }
}

@OptIn(ExperimentalAtomicApi::class)
class NanoWasmModule internal constructor(
    private val platform: PlatformNanoWasmModule,
) {
    private val activeUses = AtomicInt(0)
    private val closing = AtomicInt(0)
    private val platformClosed = AtomicInt(0)

    fun instantiate(
        limits: NanoWasmLimits = NanoWasmLimits(),
        httpHandler: NanoWasmHttpHandler? = null,
        storage: NanoWasmStorage? = null,
        runtime: NanoWasmRuntime? = null,
        imports: NanoWasmImports = NanoWasmImports.Empty,
    ): NanoWasmInstance {
        validateRuntimeModuleSizes(limits, runtime)
        beginUse()
        try {
            return NanoWasmInstance(platform.instantiate(limits, httpHandler, storage, runtime, imports))
        } finally {
            endUse()
        }
    }

    fun close() {
        if (!closing.compareAndSet(0, 1)) return
        if (activeUses.load() == 0) closePlatformOnce()
    }

    private fun beginUse() {
        check(closing.load() == 0) { "NanoWasm module is closed" }
        check(activeUses.addAndFetch(1) > 0) { "NanoWasm module lifecycle overflow" }
        if (closing.load() != 0) {
            finishUse()
            error("NanoWasm module is closed")
        }
    }

    private fun endUse() {
        finishUse()
    }

    private fun finishUse() {
        val remaining = activeUses.addAndFetch(-1)
        check(remaining >= 0) { "NanoWasm module lifecycle underflow" }
        if (remaining == 0 && closing.load() != 0) closePlatformOnce()
    }

    private fun closePlatformOnce() {
        if (platformClosed.compareAndSet(0, 1)) platform.close()
    }
}

@OptIn(ExperimentalAtomicApi::class)
class NanoWasmInstance internal constructor(
    private val platform: PlatformNanoWasmInstance,
) {
    private val lifecycleLock = AtomicInt(0)
    private val activeUses = AtomicInt(0)
    private val closing = AtomicInt(0)
    private val platformClosed = AtomicInt(0)
    private val extensionStarted = AtomicInt(0)
    private val i32Functions = mutableMapOf<String, NanoWasmI32Function>()
    private val functions = mutableMapOf<Pair<String, NanoWasmFunctionType>, NanoWasmFunction>()
    private val memories = mutableMapOf<String, NanoWasmMemory>()

    internal fun ensureExtensionStarted() {
        while (true) {
            when (extensionStarted.load()) {
                2 -> return
                1 -> continue
                0 -> if (extensionStarted.compareAndSet(0, 1)) {
                    runExtensionStartOnce()
                    return
                }
            }
        }
    }

    private fun runExtensionStartOnce() {
        try {
            resolveStartOrNull()?.call()
            extensionStarted.store(2)
        } catch (failure: Throwable) {
            extensionStarted.store(0)
            throw failure
        }
    }

    private fun resolveStartOrNull(): NanoWasmFunction? = try {
        function("_start", NanoWasmFunctionType())
    } catch (error: IllegalStateException) {
        val message = error.message
        if (message?.startsWith("export not found") == true ||
            (message?.startsWith("export '") == true && message.endsWith("' not found"))
        ) {
            null
        } else {
            throw error
        }
    }

    fun functionI32(exportName: String): NanoWasmI32Function {
        beginUse()
        try {
            return withLifecycleLock {
                check(closing.load() == 0) { "NanoWasm instance is closed" }
                i32Functions.getOrPut(exportName) {
                    NanoWasmI32Function(
                        platform = platform.resolveI32(exportName),
                        ownerBeginUse = ::beginUse,
                        ownerEndUse = ::endUse,
                    )
                }
            }
        } finally {
            endUse()
        }
    }

    fun callI32(exportName: String, first: Int, second: Int): Int =
        functionI32(exportName)(first, second)

    suspend fun callI32Async(exportName: String, first: Int, second: Int): Int =
        functionI32(exportName).invokeAsync(first, second)

    fun function(exportName: String, type: NanoWasmFunctionType): NanoWasmFunction {
        beginUse()
        try {
            return withLifecycleLock {
                check(closing.load() == 0) { "NanoWasm instance is closed" }
                functions.getOrPut(exportName to type) {
                    NanoWasmFunction(
                        type = type,
                        platform = platform.resolveFunction(exportName, type),
                        ownerBeginUse = ::beginUse,
                        ownerEndUse = ::endUse,
                    )
                }
            }
        } finally {
            endUse()
        }
    }

    fun call(
        exportName: String,
        type: NanoWasmFunctionType,
        arguments: List<WasmValue> = emptyList(),
    ): List<WasmValue> = function(exportName, type).call(arguments)

    fun memory(exportName: String = "memory"): NanoWasmMemory {
        beginUse()
        try {
            return withLifecycleLock {
                check(closing.load() == 0) { "NanoWasm instance is closed" }
                memories.getOrPut(exportName) {
                    NanoWasmMemory(
                        platform = platform.resolveMemory(exportName),
                        ownerBeginUse = ::beginUse,
                        ownerEndUse = ::endUse,
                    )
                }
            }
        } finally {
            endUse()
        }
    }

    internal fun setExecutionDeadlinePaused(paused: Boolean) {
        if (!tryBeginUse()) return
        try {
            platform.setExecutionDeadlinePaused(paused)
        } finally {
            endUse()
        }
    }

    internal fun wakePendingHttp() {
        if (!tryBeginUse()) return
        try {
            platform.wakePendingHttp()
        } finally {
            endUse()
        }
    }

    internal suspend fun awaitPendingHttp(timeoutMillis: Long): Boolean {
        if (!tryBeginUse()) return false
        return try {
            platform.awaitPendingHttp(timeoutMillis)
        } finally {
            endUse()
        }
    }

    fun close() {
        withLifecycleLock {
            if (!closing.compareAndSet(0, 1)) return@withLifecycleLock
            i32Functions.values.forEach { it.closeInternal() }
            i32Functions.clear()
            functions.values.forEach { it.closeInternal() }
            functions.clear()
            memories.clear()
        }
        if (activeUses.load() == 0) closePlatformOnce()
    }

    private fun tryBeginUse(): Boolean {
        if (closing.load() != 0) return false
        check(activeUses.addAndFetch(1) > 0) { "NanoWasm instance lifecycle overflow" }
        if (closing.load() != 0) {
            finishUse()
            return false
        }
        return true
    }

    private fun beginUse() {
        check(closing.load() == 0) { "NanoWasm instance is closed" }
        check(activeUses.addAndFetch(1) > 0) { "NanoWasm instance lifecycle overflow" }
        if (closing.load() != 0) {
            finishUse()
            error("NanoWasm instance is closed")
        }
    }

    private fun endUse() {
        finishUse()
    }

    private fun finishUse() {
        val remaining = activeUses.addAndFetch(-1)
        check(remaining >= 0) { "NanoWasm instance lifecycle underflow" }
        if (remaining == 0 && closing.load() != 0) closePlatformOnce()
    }

    private fun closePlatformOnce() {
        if (platformClosed.compareAndSet(0, 1)) platform.close()
    }

    private fun <T> withLifecycleLock(block: () -> T): T {
        while (!lifecycleLock.compareAndSet(0, 1)) {
            // Resolution/close sections are tiny; calls themselves never hold this lock.
        }
        try {
            return block()
        } finally {
            lifecycleLock.store(0)
        }
    }
}

@OptIn(ExperimentalAtomicApi::class)
class NanoWasmI32Function internal constructor(
    private val platform: PlatformNanoWasmI32Function,
    private val ownerBeginUse: () -> Unit,
    private val ownerEndUse: () -> Unit,
) {
    private val activeUses = AtomicInt(0)
    private val closing = AtomicInt(0)
    private val platformClosed = AtomicInt(0)

    operator fun invoke(first: Int, second: Int): Int {
        beginUse()
        try {
            return platform.call(first, second)
        } finally {
            endUse()
        }
    }

    suspend fun invokeAsync(first: Int, second: Int): Int {
        beginUse()
        try {
            return platform.callAsync(first, second)
        } finally {
            endUse()
        }
    }

    internal fun closeInternal() {
        if (!closing.compareAndSet(0, 1)) return
        if (activeUses.load() == 0) closePlatformOnce()
    }

    private fun beginUse() {
        check(closing.load() == 0) { "NanoWasm function is closed" }
        check(activeUses.addAndFetch(1) > 0) { "NanoWasm function lifecycle overflow" }
        if (closing.load() != 0) {
            finishFunctionUse()
            error("NanoWasm function is closed")
        }
        try {
            ownerBeginUse()
        } catch (throwable: Throwable) {
            finishFunctionUse()
            throw throwable
        }
    }

    private fun endUse() {
        finishFunctionUse()
        ownerEndUse()
    }

    private fun finishFunctionUse() {
        val remaining = activeUses.addAndFetch(-1)
        check(remaining >= 0) { "NanoWasm function lifecycle underflow" }
        if (remaining == 0 && closing.load() != 0) closePlatformOnce()
    }

    private fun closePlatformOnce() {
        if (platformClosed.compareAndSet(0, 1)) platform.close()
    }
}

internal interface PlatformNanoWasmInstance {
    fun resolveI32(exportName: String): PlatformNanoWasmI32Function
    fun resolveFunction(exportName: String, type: NanoWasmFunctionType): PlatformNanoWasmFunction
    fun resolveMemory(exportName: String): PlatformNanoWasmMemory
    fun setExecutionDeadlinePaused(paused: Boolean) {}
    fun wakePendingHttp() {}
    suspend fun awaitPendingHttp(timeoutMillis: Long): Boolean = false
    fun close()
}

internal interface PlatformNanoWasmI32Function {
    fun call(first: Int, second: Int): Int
    suspend fun callAsync(first: Int, second: Int): Int
    fun close()
}

internal interface PlatformNanoWasmModule {
    fun instantiate(
        limits: NanoWasmLimits,
        httpHandler: NanoWasmHttpHandler?,
        storage: NanoWasmStorage?,
        runtime: NanoWasmRuntime?,
        imports: NanoWasmImports,
    ): PlatformNanoWasmInstance
    fun close()
}

internal expect fun createPlatformNanoWasmModule(
    wasm: ByteArray,
): PlatformNanoWasmModule

internal expect fun createPlatformNanoWasmInstance(
    wasm: ByteArray,
    limits: NanoWasmLimits,
    httpHandler: NanoWasmHttpHandler?,
    storage: NanoWasmStorage?,
    runtime: NanoWasmRuntime?,
    imports: NanoWasmImports,
): PlatformNanoWasmInstance
