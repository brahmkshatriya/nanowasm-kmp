package dev.brahmkshatriya.nanowasm

import dev.brahmkshatriya.nanowasm.internal.JniHostImportsBridge
import dev.brahmkshatriya.nanowasm.internal.JniHttpHandlerBridge
import dev.brahmkshatriya.nanowasm.internal.NativeNanoWasm
import dev.brahmkshatriya.nanowasm.internal.toBits
import dev.brahmkshatriya.nanowasm.internal.toWasmValue
import kotlin.time.TimeSource
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.withContext

internal actual fun createPlatformNanoWasmModule(
    wasm: ByteArray,
): PlatformNanoWasmModule = JniNanoWasmModule(NativeNanoWasm.nativeCompile(wasm))

internal actual fun createPlatformNanoWasmInstance(
    wasm: ByteArray,
    limits: NanoWasmLimits,
    httpHandler: NanoWasmHttpHandler?,
    storage: NanoWasmStorage?,
    runtime: NanoWasmRuntime?,
    imports: NanoWasmImports,
): PlatformNanoWasmInstance {
    val httpBridge = httpHandler?.let { JniHttpHandlerBridge(it, limits.maxHttpResponseBytes) }
    val runtimeModules = runtime?.modules.orEmpty()
    val functions = imports.functions
    val handle = NativeNanoWasm.nativeLoadWithRuntimeAndImports(
        wasm,
        runtimeModules.map { it.name }.toTypedArray(),
        runtimeModules.map { it.wasm }.toTypedArray(),
        functions.map { it.module }.toTypedArray(),
        functions.map { it.name }.toTypedArray(),
        functions.map { it.type.parameters.toKindArray() }.toTypedArray(),
        functions.map { it.type.results.toKindArray() }.toTypedArray(),
        imports.takeIf { functions.isNotEmpty() }?.let(::JniHostImportsBridge),
        limits.maxMemoryBytes,
        limits.fuel,
        limits.maxExecutionMillis,
        limits.maxTableElements,
        limits.maxHostCallBytes,
        limits.maxOutputBytes,
        limits.maxHttpResponseBytes,
        limits.maxWasiPollMillis,
        httpBridge,
        storage?.backingPath,
        storage?.guestPath,
        storage?.readOnly ?: false,
        storage?.maxBytes ?: 0L,
        storage?.maxEntries ?: 0,
        storage?.maxFileBytes ?: 0L,
    )
    return JniNanoWasmInstance(handle, httpBridge)
}

internal fun List<WasmValueType>.toKindArray(): IntArray =
    IntArray(size) { index -> this[index].ordinal }

private class JniHandle(initial: Long) {
    private var value: Long = initial

    fun <T> withOpen(block: (Long) -> T): T = synchronized(this) {
        check(value != 0L) { "native handle is closed" }
        block(value)
    }

    fun withOpenIfAlive(block: (Long) -> Unit): Unit = synchronized(this) {
        if (value == 0L) return@synchronized
        block(value)
    }

    fun close(block: (Long) -> Unit): Unit = synchronized(this) {
        if (value == 0L) return@synchronized
        val current = value
        value = 0L
        block(current)
    }
}

private class JniNanoWasmModule(
    handle: Long,
) : PlatformNanoWasmModule {
    private val handle = JniHandle(handle)

    override fun instantiate(
        limits: NanoWasmLimits,
        httpHandler: NanoWasmHttpHandler?,
        storage: NanoWasmStorage?,
        runtime: NanoWasmRuntime?,
        imports: NanoWasmImports,
    ): PlatformNanoWasmInstance = handle.withOpen { current ->
        val httpBridge = httpHandler?.let { JniHttpHandlerBridge(it, limits.maxHttpResponseBytes) }
        val runtimeModules = runtime?.modules.orEmpty()
        val functions = imports.functions
        val instance = NativeNanoWasm.nativeInstantiateWithRuntimeAndImports(
            current,
            runtimeModules.map { it.name }.toTypedArray(),
            runtimeModules.map { it.wasm }.toTypedArray(),
            functions.map { it.module }.toTypedArray(),
            functions.map { it.name }.toTypedArray(),
            functions.map { it.type.parameters.toKindArray() }.toTypedArray(),
            functions.map { it.type.results.toKindArray() }.toTypedArray(),
            imports.takeIf { functions.isNotEmpty() }?.let(::JniHostImportsBridge),
            limits.maxMemoryBytes,
            limits.fuel,
            limits.maxExecutionMillis,
            limits.maxTableElements,
            limits.maxHostCallBytes,
            limits.maxOutputBytes,
            limits.maxHttpResponseBytes,
            limits.maxWasiPollMillis,
            httpBridge,
            storage?.backingPath,
            storage?.guestPath,
            storage?.readOnly ?: false,
            storage?.maxBytes ?: 0L,
            storage?.maxEntries ?: 0,
            storage?.maxFileBytes ?: 0L,
        )
        JniNanoWasmInstance(instance, httpBridge)
    }

    override fun close() = handle.close(NativeNanoWasm::nativeModuleClose)
}

private class JniNanoWasmInstance(
    handle: Long,
    private val httpBridge: JniHttpHandlerBridge?,
) : PlatformNanoWasmInstance {
    private val handle = JniHandle(handle)

    override fun resolveI32(exportName: String): PlatformNanoWasmI32Function =
        handle.withOpen { current ->
            JniNanoWasmI32Function(
                NativeNanoWasm.nativeResolveI32(current, exportName),
                httpBridge,
            )
        }

    override fun resolveFunction(
        exportName: String,
        type: NanoWasmFunctionType,
    ): PlatformNanoWasmFunction = handle.withOpen { current ->
        JniNanoWasmFunction(
            handle = NativeNanoWasm.nativeResolveFunction(
                current,
                exportName,
                type.parameters.toKindArray(),
                type.results.toKindArray(),
            ),
            type = type,
        )
    }

    override fun resolveMemory(exportName: String): PlatformNanoWasmMemory =
        JniNanoWasmMemory(handle, exportName).also { it.size() }

    override fun setExecutionDeadlinePaused(paused: Boolean) {
        handle.withOpenIfAlive { current ->
            NativeNanoWasm.nativeSetDeadlinePaused(current, paused)
        }
    }

    override fun wakePendingHttp() {
        httpBridge?.wakePendingHttp()
    }

    override suspend fun awaitPendingHttp(timeoutMillis: Long): Boolean =
        httpBridge?.awaitPendingHttp(timeoutMillis) ?: false

    override fun close() = handle.close(NativeNanoWasm::nativeClose)
}

private class JniNanoWasmFunction(
    handle: Long,
    private val type: NanoWasmFunctionType,
) : PlatformNanoWasmFunction {
    private val handle = JniHandle(handle)

    override fun call(arguments: List<WasmValue>): List<WasmValue> =
        handle.withOpen { current ->
            val resultBits = NativeNanoWasm.nativeCallResolvedFunction(
                current,
                arguments.map(WasmValue::toBits).toLongArray(),
            )
            require(resultBits.size == type.results.size) { "Wasm result count mismatch" }
            type.results.mapIndexed { index, resultType ->
                resultBits[index].toWasmValue(resultType)
            }
        }

    override fun close() = handle.close(NativeNanoWasm::nativeGenericFunctionClose)
}

private class JniNanoWasmMemory(
    private val instance: JniHandle,
    private val exportName: String,
) : PlatformNanoWasmMemory {
    override fun size(): Int = instance.withOpen { current ->
        NativeNanoWasm.nativeMemorySize(current, exportName)
    }

    override fun read(offset: Int, length: Int): ByteArray = instance.withOpen { current ->
        NativeNanoWasm.nativeMemoryRead(current, exportName, offset, length)
    }

    override fun readInto(offset: Int, destination: ByteArray, destinationOffset: Int, length: Int) {
        instance.withOpen { current ->
            NativeNanoWasm.nativeMemoryReadInto(current, exportName, offset, destination, destinationOffset, length)
        }
    }

    override fun write(offset: Int, bytes: ByteArray) {
        instance.withOpen { current ->
            NativeNanoWasm.nativeMemoryWrite(current, exportName, offset, bytes)
        }
    }

    override fun writeFrom(offset: Int, source: ByteArray, sourceOffset: Int, length: Int) {
        instance.withOpen { current ->
            NativeNanoWasm.nativeMemoryWriteFrom(current, exportName, offset, source, sourceOffset, length)
        }
    }
}

private class JniNanoWasmI32Function(
    handle: Long,
    private val httpBridge: JniHttpHandlerBridge?,
) : PlatformNanoWasmI32Function {
    private val handle = JniHandle(handle)

    override fun call(first: Int, second: Int): Int = handle.withOpen { current ->
        NativeNanoWasm.nativeCallResolvedI32(current, first, second)
    }

    override suspend fun callAsync(first: Int, second: Int): Int {
        val future = handle.withOpen { current ->
            NativeNanoWasm.nativeCallResolvedI32AsyncStart(current, first, second)
        }
        check(future != 0L) { "failed to create NanoWasm async call" }
        return try {
            val immediate = NativeNanoWasm.nativeCallResolvedI32AsyncPoll(future)
            if (immediate != NativeNanoWasm.ASYNC_PENDING) immediate.toInt() else awaitFutureResult(future)
        } catch (preempted: NanoWasmCooperativeCancelException) {
            if (!drainFutureCooperatively(future)) httpBridge?.cancelAll()
            throw preempted
        } catch (failure: Throwable) {
            httpBridge?.cancelAll()
            throw failure
        } finally {
            NativeNanoWasm.nativeCallResolvedI32AsyncClose(future)
        }
    }

    private suspend fun awaitFutureResult(future: Long): Int = withContext(Dispatchers.IO) {
        while (true) {
            currentCoroutineContext().ensureActive()
            val value = NativeNanoWasm.nativeCallResolvedI32AsyncWait(future, ASYNC_WAIT_SLICE_MS)
            if (value != NativeNanoWasm.ASYNC_PENDING) return@withContext value.toInt()
        }
        @Suppress("UNREACHABLE_CODE")
        0
    }

    private suspend fun drainFutureCooperatively(future: Long): Boolean = withContext(NonCancellable + Dispatchers.IO) {
        val started = TimeSource.Monotonic.markNow()
        while (true) {
            val remaining = COOPERATIVE_DRAIN_CAP_MS - started.elapsedNow().inWholeMilliseconds
            if (remaining <= 0L) return@withContext false
            val sliceMs = remaining.coerceAtMost(ASYNC_WAIT_SLICE_MS.toLong()).toInt().coerceAtLeast(1)
            val finished = try {
                NativeNanoWasm.nativeCallResolvedI32AsyncWait(future, sliceMs) != NativeNanoWasm.ASYNC_PENDING
            } catch (_: IllegalStateException) {
                true
            }
            if (finished) return@withContext true
        }
        @Suppress("UNREACHABLE_CODE")
        false
    }

    override fun close() = handle.close(NativeNanoWasm::nativeFunctionClose)

    private companion object {
        const val ASYNC_WAIT_SLICE_MS = 5
        const val COOPERATIVE_DRAIN_CAP_MS = 150L
    }
}
