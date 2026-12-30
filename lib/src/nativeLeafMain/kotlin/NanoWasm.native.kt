@file:OptIn(ExperimentalForeignApi::class)

package dev.brahmkshatriya.nanowasm

import dev.brahmkshatriya.nanowasm.cinterop.*
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.IO
import kotlinx.coroutines.Job
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeoutOrNull
import kotlin.time.Duration.Companion.milliseconds
import kotlin.time.TimeSource
import kotlinx.cinterop.ByteVar
import kotlinx.cinterop.COpaquePointer
import kotlinx.cinterop.CPointer
import kotlinx.cinterop.CPointerVar
import kotlinx.cinterop.ExperimentalForeignApi
import kotlinx.cinterop.IntVar
import kotlinx.cinterop.MemScope
import kotlinx.cinterop.StableRef
import kotlinx.cinterop.UByteVar
import kotlinx.cinterop.addressOf
import kotlinx.cinterop.alloc
import kotlinx.cinterop.allocArray
import kotlinx.cinterop.asStableRef
import kotlinx.cinterop.convert
import kotlinx.cinterop.cstr
import kotlinx.cinterop.get
import kotlinx.cinterop.memScoped
import kotlinx.cinterop.pin
import kotlinx.cinterop.pointed
import kotlinx.cinterop.ptr
import kotlinx.cinterop.reinterpret
import kotlinx.cinterop.set
import kotlinx.cinterop.staticCFunction
import kotlinx.cinterop.toKString
import kotlinx.cinterop.usePinned
import kotlinx.cinterop.value
import kotlin.concurrent.atomics.AtomicInt
import kotlin.concurrent.atomics.AtomicReference
import kotlin.concurrent.atomics.ExperimentalAtomicApi
import platform.posix.free
import platform.posix.malloc
import platform.posix.memcpy
import platform.posix.size_tVar

internal actual fun createPlatformNanoWasmModule(
    wasm: ByteArray,
): PlatformNanoWasmModule {
    val handle = wasm.usePinned { pinned ->
        memScoped {
            val error = alloc<CPointerVar<ByteVar>>()
            error.value = null
            val compiled = nanowasm_kmp_compile(
                pinned.addressOf(0).reinterpret(),
                wasm.size.convert(),
                error.ptr,
            )
            if (compiled == null) throwNanoWasmError(error.value)
            compiled
        }
    }
    return NativeNanoWasmModule(handle)
}

private class NativeInstanceConfig(
    val limits: CPointer<nanowasm_kmp_limits_t>,
    val httpHandler: CPointer<nanowasm_kmp_http_handler_t>?,
    val storage: CPointer<nanowasm_kmp_storage_t>?,
    val runtime: CPointer<nanowasm_kmp_linked_module_t>?,
    val runtimeCount: ULong,
    val functions: CPointer<nanowasm_kmp_host_function_t>?,
    val functionCount: ULong,
    val imports: CPointer<nanowasm_kmp_host_imports_t>?,
)

private inline fun <T> MemScope.withNativeInstanceConfig(
    limits: NanoWasmLimits,
    httpBridge: NativeHttpBridge?,
    storage: NanoWasmStorage?,
    runtime: NanoWasmRuntime?,
    imports: NanoWasmImports,
    block: (NativeInstanceConfig) -> T,
): T {
    val nativeLimits = alloc<nanowasm_kmp_limits_t>()
    nativeLimits.max_memory_bytes = limits.maxMemoryBytes
    nativeLimits.fuel = limits.fuel.toULong()
    nativeLimits.max_execution_millis = limits.maxExecutionMillis
    nativeLimits.max_table_elements = limits.maxTableElements
    nativeLimits.max_host_call_bytes = limits.maxHostCallBytes.toLong()
    nativeLimits.max_output_bytes = limits.maxOutputBytes
    nativeLimits.max_http_response_bytes = limits.maxHttpResponseBytes.toLong()
    nativeLimits.max_wasi_poll_millis = limits.maxWasiPollMillis
    return withNativeHttpHandler(httpBridge) { nativeHttpHandler ->
        withNativeStorage(storage) { nativeStorage ->
            withNativeRuntime(runtime) { nativeRuntime, nativeRuntimeCount ->
                withNativeImports(imports) { nativeFunctions, nativeFunctionCount, nativeImports ->
                    block(
                        NativeInstanceConfig(
                            limits = nativeLimits.ptr,
                            httpHandler = nativeHttpHandler,
                            storage = nativeStorage,
                            runtime = nativeRuntime,
                            runtimeCount = nativeRuntimeCount,
                            functions = nativeFunctions,
                            functionCount = nativeFunctionCount,
                            imports = nativeImports,
                        ),
                    )
                }
            }
        }
    }
}

internal actual fun createPlatformNanoWasmInstance(
    wasm: ByteArray,
    limits: NanoWasmLimits,
    httpHandler: NanoWasmHttpHandler?,
    storage: NanoWasmStorage?,
    runtime: NanoWasmRuntime?,
    imports: NanoWasmImports,
): PlatformNanoWasmInstance {
    val httpBridge = httpHandler?.let { NativeHttpBridge(it, limits.maxHttpResponseBytes) }
    val handle = wasm.usePinned { pinned ->
        memScoped {
            val error = alloc<CPointerVar<ByteVar>>()
            error.value = null
            withNativeInstanceConfig(limits, httpBridge, storage, runtime, imports) { config ->
                val loaded = nanowasm_kmp_load_with_runtime_and_imports(
                    pinned.addressOf(0).reinterpret(),
                    wasm.size.convert(),
                    config.runtime,
                    config.runtimeCount,
                    config.functions,
                    config.functionCount,
                    config.imports,
                    config.limits,
                    config.httpHandler,
                    config.storage,
                    error.ptr,
                )
                if (loaded == null) throwNanoWasmError(error.value)
                loaded
            }
        }
    }
    return NativeNanoWasmInstance(handle, httpBridge)
}

@OptIn(ExperimentalAtomicApi::class)
private class NativeHandle<T : Any>(
    private val raw: T,
    private val onClose: (T) -> Unit,
) {
    private val activeUses = AtomicInt(0)
    private val closing = AtomicInt(0)
    private val closed = AtomicInt(0)

    fun <R> withOpen(block: (T) -> R): R {
        check(tryAcquire()) { "native handle is closed" }
        try {
            return block(raw)
        } finally {
            release()
        }
    }

    fun withOpenIfAlive(block: (T) -> Unit) {
        if (!tryAcquire()) return
        try {
            block(raw)
        } finally {
            release()
        }
    }

    fun close() {
        if (!closing.compareAndSet(0, 1)) return
        if (activeUses.load() == 0) closeOnce()
    }

    private fun tryAcquire(): Boolean {
        if (closing.load() != 0) return false
        val next = activeUses.addAndFetch(1)
        check(next > 0) { "native handle refcount overflow" }
        if (closing.load() != 0) {
            release()
            return false
        }
        return true
    }

    private fun release() {
        val remaining = activeUses.addAndFetch(-1)
        check(remaining >= 0) { "native handle refcount underflow" }
        if (remaining == 0 && closing.load() != 0) closeOnce()
    }

    private fun closeOnce() {
        if (closed.compareAndSet(0, 1)) onClose(raw)
    }
}

private const val ASYNC_WAIT_SLICE_MS = 5
private const val COOPERATIVE_DRAIN_CAP_MS = 150L

private class NativeNanoWasmModule(
    handle: CPointer<nanowasm_kmp_module_t>,
) : PlatformNanoWasmModule {
    private val handle = NativeHandle(handle, ::nanowasm_kmp_module_close)

    override fun instantiate(
        limits: NanoWasmLimits,
        httpHandler: NanoWasmHttpHandler?,
        storage: NanoWasmStorage?,
        runtime: NanoWasmRuntime?,
        imports: NanoWasmImports,
    ): PlatformNanoWasmInstance = handle.withOpen { current ->
        val httpBridge = httpHandler?.let { NativeHttpBridge(it, limits.maxHttpResponseBytes) }
        val instance = memScoped {
            val error = alloc<CPointerVar<ByteVar>>()
            error.value = null
            withNativeInstanceConfig(limits, httpBridge, storage, runtime, imports) { config ->
                val instantiated = nanowasm_kmp_instantiate_with_runtime_and_imports(
                    current,
                    config.runtime,
                    config.runtimeCount,
                    config.functions,
                    config.functionCount,
                    config.imports,
                    config.limits,
                    config.httpHandler,
                    config.storage,
                    error.ptr,
                )
                if (instantiated == null) throwNanoWasmError(error.value)
                instantiated
            }
        }
        NativeNanoWasmInstance(instance, httpBridge)
    }

    override fun close() = handle.close()
}

private class NativeNanoWasmInstance(
    handle: CPointer<nanowasm_kmp_instance_t>,
    private val httpBridge: NativeHttpBridge?,
) : PlatformNanoWasmInstance {
    private val handle = NativeHandle(handle, ::nanowasm_kmp_close)

    override fun resolveI32(exportName: String): PlatformNanoWasmI32Function =
        handle.withOpen { current ->
            val function = memScoped {
                val error = alloc<CPointerVar<ByteVar>>()
                error.value = null
                val resolved = nanowasm_kmp_resolve_i32_2(
                    current,
                    exportName.cstr.getPointer(this),
                    error.ptr,
                )
                if (resolved == null) throwNanoWasmError(error.value)
                resolved
            }
            NativeNanoWasmI32Function(function, httpBridge)
        }

    override fun resolveFunction(
        exportName: String,
        type: NanoWasmFunctionType,
    ): PlatformNanoWasmFunction = handle.withOpen { current ->
        memScoped {
            val parameterKinds = nativeKinds(type.parameters)
            val resultKinds = nativeKinds(type.results)
            val error = alloc<CPointerVar<ByteVar>>()
            error.value = null
            val resolved = nanowasm_kmp_resolve_func(
                current,
                exportName.cstr.getPointer(this),
                parameterKinds,
                type.parameters.size.convert(),
                resultKinds,
                type.results.size.convert(),
                error.ptr,
            )
            if (resolved == null) throwNanoWasmError(error.value)
            NativeNanoWasmFunction(resolved, type)
        }
    }

    override fun resolveMemory(exportName: String): PlatformNanoWasmMemory {
        val memory = NativeNanoWasmMemory(handle, exportName)
        memory.size()
        return memory
    }

    override fun setExecutionDeadlinePaused(paused: Boolean) {
        handle.withOpenIfAlive { current ->
            nanowasm_kmp_instance_set_deadline_paused(current, if (paused) 1 else 0)
        }
    }

    override fun wakePendingHttp() {
        httpBridge?.wakePendingHttp()
    }

    override suspend fun awaitPendingHttp(timeoutMillis: Long): Boolean =
        httpBridge?.awaitPendingHttp(timeoutMillis) ?: false

    override fun close() = handle.close()
}

private class NativeNanoWasmFunction(
    handle: CPointer<nanowasm_kmp_func_t>,
    private val type: NanoWasmFunctionType,
) : PlatformNanoWasmFunction {
    private val handle = NativeHandle(handle, ::nanowasm_kmp_func_close)

    override fun call(arguments: List<WasmValue>): List<WasmValue> =
        handle.withOpen { current ->
            memScoped {
                val nativeArguments = allocateNativeArguments(arguments)
                val nativeResults = if (type.results.isEmpty()) {
                    null
                } else {
                    allocArray<nanowasm_kmp_value_t>(type.results.size)
                }
                val error = alloc<CPointerVar<ByteVar>>()
                error.value = null
                val ok = nanowasm_kmp_func_call(
                    current,
                    nativeArguments,
                    arguments.size.convert(),
                    nativeResults,
                    type.results.size.convert(),
                    error.ptr,
                )
                if (ok == 0) throwNanoWasmError(error.value)
                type.results.mapIndexed { index, resultType ->
                    checkNotNull(nativeResults)[index].toWasmValue(resultType)
                }
            }
        }

    private fun MemScope.allocateNativeArguments(
        arguments: List<WasmValue>,
    ): CPointer<nanowasm_kmp_value_t>? {
        if (arguments.isEmpty()) return null
        val native = allocArray<nanowasm_kmp_value_t>(arguments.size)
        arguments.forEachIndexed { index, value -> native[index].setWasmValue(value) }
        return native
    }

    override fun close() = handle.close()
}

private class NativeNanoWasmMemory(
    private val instance: NativeHandle<CPointer<nanowasm_kmp_instance_t>>,
    private val exportName: String,
) : PlatformNanoWasmMemory {
    override fun size(): Int = instance.withOpen { current ->
        memScoped {
            val size = alloc<size_tVar>()
            val error = alloc<CPointerVar<ByteVar>>()
            error.value = null
            val ok = nanowasm_kmp_memory_size(
                current,
                exportName.cstr.getPointer(this),
                size.ptr,
                error.ptr,
            )
            if (ok == 0) throwNanoWasmError(error.value)
            require(size.value <= Int.MAX_VALUE.toULong()) { "Wasm memory is too large" }
            size.value.toInt()
        }
    }

    override fun read(offset: Int, length: Int): ByteArray {
        if (length == 0) return ByteArray(0)
        val bytes = ByteArray(length)
        readInto(offset, bytes, 0, length)
        return bytes
    }

    override fun readInto(offset: Int, destination: ByteArray, destinationOffset: Int, length: Int) {
        if (length == 0) return
        instance.withOpen { current ->
            destination.usePinned { pinned ->
                memScoped {
                    val error = alloc<CPointerVar<ByteVar>>()
                    error.value = null
                    val ok = nanowasm_kmp_memory_read(
                        current,
                        exportName.cstr.getPointer(this),
                        offset.convert(),
                        pinned.addressOf(destinationOffset).reinterpret(),
                        length.convert(),
                        error.ptr,
                    )
                    if (ok == 0) throwNanoWasmError(error.value)
                }
            }
        }
    }

    override fun write(offset: Int, bytes: ByteArray) {
        writeFrom(offset, bytes, 0, bytes.size)
    }

    override fun writeFrom(offset: Int, source: ByteArray, sourceOffset: Int, length: Int) {
        if (length == 0) return
        instance.withOpen { current ->
            source.usePinned { pinned ->
                memScoped {
                    val error = alloc<CPointerVar<ByteVar>>()
                    error.value = null
                    val ok = nanowasm_kmp_memory_write(
                        current,
                        exportName.cstr.getPointer(this),
                        offset.convert(),
                        pinned.addressOf(sourceOffset).reinterpret(),
                        length.convert(),
                        error.ptr,
                    )
                    if (ok == 0) throwNanoWasmError(error.value)
                }
            }
        }
    }
}

private fun MemScope.nativeKinds(types: List<WasmValueType>): CPointer<IntVar>? {
    if (types.isEmpty()) return null
    return allocArray<IntVar>(types.size).also { native ->
        types.forEachIndexed { index, type -> native[index] = type.ordinal }
    }
}

private class NativeNanoWasmI32Function(
    handle: CPointer<nanowasm_kmp_func_i32_2_t>,
    private val httpBridge: NativeHttpBridge?,
) : PlatformNanoWasmI32Function {
    private val handle = NativeHandle(handle, ::nanowasm_kmp_func_i32_2_close)

    override fun call(first: Int, second: Int): Int = handle.withOpen { current ->
        memScoped {
            val result = alloc<IntVar>()
            val error = alloc<CPointerVar<ByteVar>>()
            error.value = null
            val ok = nanowasm_kmp_func_i32_2_call_managed(
                current,
                first,
                second,
                result.ptr,
                error.ptr,
            )
            if (ok == 0) throwNanoWasmError(error.value)
            result.value
        }
    }

    override suspend fun callAsync(first: Int, second: Int): Int {
        val future = handle.withOpen { current ->
            memScoped {
                val error = alloc<CPointerVar<ByteVar>>()
                error.value = null
                val started = nanowasm_kmp_func_i32_2_call_async_start(current, first, second, error.ptr)
                if (started == null) throwNanoWasmError(error.value)
                started
            }
        }
        return try {
            pollFutureOnce(future)?.getOrThrow() ?: awaitFutureResult(future)
        } catch (preempted: NanoWasmCooperativeCancelException) {
            if (!drainFutureCooperatively(future)) httpBridge?.cancelAll()
            throw preempted
        } catch (failure: Throwable) {
            httpBridge?.cancelAll()
            throw failure
        } finally {
            nanowasm_kmp_func_i32_2_call_async_close(future)
        }
    }

    private suspend fun awaitFutureResult(future: CPointer<nanowasm_kmp_func_i32_2_future_t>): Int =
        withContext(Dispatchers.IO) {
            while (true) {
                currentCoroutineContext().ensureActive()
                val waited = waitFutureOnce(future, ASYNC_WAIT_SLICE_MS)
                if (waited != null) return@withContext waited.getOrThrow()
            }
            @Suppress("UNREACHABLE_CODE")
            0
        }

    private suspend fun drainFutureCooperatively(
        future: CPointer<nanowasm_kmp_func_i32_2_future_t>,
    ): Boolean = withContext(NonCancellable + Dispatchers.IO) {
        val started = TimeSource.Monotonic.markNow()
        while (true) {
            val remaining = COOPERATIVE_DRAIN_CAP_MS - started.elapsedNow().inWholeMilliseconds
            if (remaining <= 0L) return@withContext false
            val sliceMs = remaining.coerceAtMost(ASYNC_WAIT_SLICE_MS.toLong()).toInt().coerceAtLeast(1)
            if (waitFutureOnce(future, sliceMs) != null) return@withContext true
        }
        @Suppress("UNREACHABLE_CODE")
        false
    }

    private fun pollFutureOnce(future: CPointer<nanowasm_kmp_func_i32_2_future_t>): Result<Int>? = memScoped {
        val result = alloc<IntVar>()
        val error = alloc<CPointerVar<ByteVar>>()
        error.value = null
        when (nanowasm_kmp_func_i32_2_call_async_poll(future, result.ptr, error.ptr)) {
            1 -> Result.success(result.value)
            0 -> null
            else -> Result.failure(consumeNanoWasmError(error.value))
        }
    }

    private fun waitFutureOnce(
        future: CPointer<nanowasm_kmp_func_i32_2_future_t>,
        timeoutMs: Int,
    ): Result<Int>? = memScoped {
        val result = alloc<IntVar>()
        val error = alloc<CPointerVar<ByteVar>>()
        error.value = null
        when (nanowasm_kmp_func_i32_2_call_async_wait(future, timeoutMs, result.ptr, error.ptr)) {
            1 -> Result.success(result.value)
            0 -> null
            else -> Result.failure(consumeNanoWasmError(error.value))
        }
    }

    override fun close() = handle.close()
}

private fun consumeNanoWasmError(error: CPointer<ByteVar>?): IllegalStateException {
    val message = error?.toKString() ?: "Unknown NanoWasm error"
    if (error != null) nanowasm_kmp_string_free(error)
    return IllegalStateException(message)
}

private fun throwNanoWasmError(error: CPointer<ByteVar>?): Nothing =
    throw consumeNanoWasmError(error)

private inline fun <T> MemScope.withNativeRuntime(
    runtime: NanoWasmRuntime?,
    block: (CPointer<nanowasm_kmp_linked_module_t>?, ULong) -> T,
): T {
    val modules = runtime?.modules.orEmpty()
    if (modules.isEmpty()) return block(null, 0UL)

    val pinned = modules.map { module -> module.wasm.pin() }
    try {
        val native = allocArray<nanowasm_kmp_linked_module_t>(modules.size)
        modules.forEachIndexed { index, module ->
            native[index].name = module.name.cstr.getPointer(this)
            native[index].wasm = pinned[index].addressOf(0).reinterpret()
            native[index].wasm_len = module.wasm.size.convert()
        }
        return block(native, modules.size.convert())
    } finally {
        pinned.forEach { it.unpin() }
    }
}

private inline fun <T> MemScope.withNativeImports(
    imports: NanoWasmImports,
    block: (
        CPointer<nanowasm_kmp_host_function_t>?,
        ULong,
        CPointer<nanowasm_kmp_host_imports_t>?,
    ) -> T,
): T {
    val functions = imports.functions
    if (functions.isEmpty()) return block(null, 0UL, null)

    val nativeFunctions = allocArray<nanowasm_kmp_host_function_t>(functions.size)
    functions.forEachIndexed { index, function ->
        populateNativeHostFunction(nativeFunctions[index], function, index)
    }

    val stable = StableRef.create(NativeImportsBridge(imports))
    val nativeImports = alloc<nanowasm_kmp_host_imports_t>()
    nativeImports.user_data = stable.asCPointer()
    nativeImports.invoke = staticCFunction(::nativeHostImportInvoke)
    nativeImports.dispose = staticCFunction(::nativeHostImportsDispose)
    return block(nativeFunctions, functions.size.convert(), nativeImports.ptr)
}

private fun MemScope.populateNativeHostFunction(
    slot: nanowasm_kmp_host_function_t,
    function: NanoWasmHostFunction,
    index: Int,
) {
    slot.module = function.module.cstr.getPointer(this)
    slot.name = function.name.cstr.getPointer(this)
    slot.function_index = index.convert()
    val parameters = function.type.parameters
    slot.parameter_count = parameters.size.convert()
    slot.parameter_kinds = nativeKinds(parameters)
    val results = function.type.results
    slot.result_count = results.size.convert()
    slot.result_kinds = nativeKinds(results)
}

private class NativeImportsBridge(
    val imports: NanoWasmImports,
)

private fun nativeHostImportInvoke(
    userData: COpaquePointer?,
    functionIndex: ULong,
    caller: CPointer<nanowasm_kmp_caller_t>?,
    arguments: CPointer<nanowasm_kmp_value_t>?,
    argumentCount: ULong,
    results: CPointer<nanowasm_kmp_value_t>?,
    resultCount: ULong,
    errorOut: CPointer<CPointerVar<ByteVar>>?,
): Int = try {
    val bridge = checkNotNull(userData).asStableRef<NativeImportsBridge>().get()
    require(functionIndex <= Int.MAX_VALUE.toULong())
    val function = bridge.imports.functions[functionIndex.toInt()]
    require(argumentCount == function.type.parameters.size.toULong())
    require(resultCount == function.type.results.size.toULong())

    val values = function.type.parameters.mapIndexed { index, type ->
        checkNotNull(arguments)[index].toWasmValue(type)
    }
    val callerPointer = checkNotNull(caller)
    val memory = NanoWasmCallerMemory(
        readBlock = { exportName, offset, length -> nativeCallerMemoryRead(callerPointer, exportName, offset, length) },
        writeBlock = { exportName, offset, bytes -> nativeCallerMemoryWrite(callerPointer, exportName, offset, bytes) },
        sizeBlock = { exportName -> nativeCallerMemorySize(callerPointer, exportName) },
    )
    val returned = function.callback.invoke(NanoWasmHostCall(values, memory))
    validateWasmValues(returned, function.type.results, "host import result")
    returned.forEachIndexed { index, value -> checkNotNull(results)[index].setWasmValue(value) }
    1
} catch (throwable: Throwable) {
    writeNativeError(errorOut, throwable.message ?: throwable.toString())
    0
}

private fun nativeHostImportsDispose(userData: COpaquePointer?) {
    userData?.asStableRef<NativeImportsBridge>()?.dispose()
}

private fun writeNativeError(
    errorOut: CPointer<CPointerVar<ByteVar>>?,
    message: String,
) {
    if (errorOut == null) return
    val bytes = message.encodeToByteArray()
    val pointer = malloc((bytes.size + 1).convert())?.reinterpret<ByteVar>() ?: return
    bytes.forEachIndexed { index, byte -> pointer[index] = byte }
    pointer[bytes.size] = 0
    errorOut.pointed.value = pointer
}

private fun nanowasm_kmp_value_t.setWasmValue(value: WasmValue) {
    kind = value.type.ordinal
    bits = when (value) {
        is WasmValue.I32 -> value.value.toUInt().toULong()
        is WasmValue.I64 -> value.value.toULong()
        is WasmValue.F32 -> value.value.toBits().toUInt().toULong()
        is WasmValue.F64 -> value.value.toBits().toULong()
    }
}

private fun nanowasm_kmp_value_t.toWasmValue(type: WasmValueType): WasmValue =
    when (type) {
        WasmValueType.I32 -> WasmValue.I32(bits.toInt())
        WasmValueType.I64 -> WasmValue.I64(bits.toLong())
        WasmValueType.F32 -> WasmValue.F32(Float.fromBits(bits.toInt()))
        WasmValueType.F64 -> WasmValue.F64(Double.fromBits(bits.toLong()))
    }

private fun nativeCallerMemorySize(
    caller: CPointer<nanowasm_kmp_caller_t>,
    exportName: String,
): Int = memScoped {
    val size = alloc<size_tVar>()
    val error = alloc<CPointerVar<ByteVar>>()
    error.value = null
    val ok = nanowasm_kmp_caller_memory_size(caller, exportName.cstr.getPointer(this), size.ptr, error.ptr)
    if (ok == 0) throwNanoWasmError(error.value)
    require(size.value <= Int.MAX_VALUE.toULong()) { "Wasm memory is too large" }
    size.value.toInt()
}

private fun nativeCallerMemoryRead(
    caller: CPointer<nanowasm_kmp_caller_t>,
    exportName: String,
    offset: Int,
    length: Int,
): ByteArray {
    if (length == 0) return ByteArray(0)
    val bytes = ByteArray(length)
    bytes.usePinned { pinned ->
        memScoped {
            val error = alloc<CPointerVar<ByteVar>>()
            error.value = null
            val ok = nanowasm_kmp_caller_memory_read(
                caller,
                exportName.cstr.getPointer(this),
                offset.convert(),
                pinned.addressOf(0).reinterpret(),
                length.convert(),
                error.ptr,
            )
            if (ok == 0) throwNanoWasmError(error.value)
        }
    }
    return bytes
}

private fun nativeCallerMemoryWrite(
    caller: CPointer<nanowasm_kmp_caller_t>,
    exportName: String,
    offset: Int,
    bytes: ByteArray,
) {
    if (bytes.isEmpty()) return
    bytes.usePinned { pinned ->
        memScoped {
            val error = alloc<CPointerVar<ByteVar>>()
            error.value = null
            val ok = nanowasm_kmp_caller_memory_write(
                caller,
                exportName.cstr.getPointer(this),
                offset.convert(),
                pinned.addressOf(0).reinterpret(),
                bytes.size.convert(),
                error.ptr,
            )
            if (ok == 0) throwNanoWasmError(error.value)
        }
    }
}

private inline fun <T> withNativeStorage(
    storage: NanoWasmStorage?,
    block: (CPointer<nanowasm_kmp_storage_t>?) -> T,
): T {
    if (storage == null) return block(null)
    return memScoped {
        val native = alloc<nanowasm_kmp_storage_t>()
        native.backing_path = storage.backingPath.cstr.getPointer(this)
        native.guest_path = storage.guestPath.cstr.getPointer(this)
        native.read_only = storage.readOnly
        native.max_bytes = storage.maxBytes
        native.max_entries = storage.maxEntries.toLong()
        native.max_file_bytes = storage.maxFileBytes
        block(native.ptr)
    }
}

private inline fun <T> withNativeHttpHandler(
    bridge: NativeHttpBridge?,
    block: (CPointer<nanowasm_kmp_http_handler_t>?) -> T,
): T {
    if (bridge == null) return block(null)
    val stable = StableRef.create(bridge)
    return memScoped {
        val native = alloc<nanowasm_kmp_http_handler_t>()
        native.user_data = stable.asCPointer()
        native.execute_start = staticCFunction(::nativeHttpExecuteStart)
        native.execute_poll = staticCFunction(::nativeHttpExecutePoll)
        native.execute_dispose = staticCFunction(::nativeHttpExecuteDispose)
        native.free_buffer = staticCFunction(::nativeHttpFreeBuffer)
        native.dispose = staticCFunction(::nativeHttpDispose)
        block(native.ptr)
    }
}

@OptIn(ExperimentalAtomicApi::class)
private class NativeHttpBridge(
    private val handler: NanoWasmHttpHandler,
    private val maxHttpResponseBytes: Int,
) {
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
    private val opsLock = AtomicInt(0)
    private val unconsumedOps = mutableListOf<NativeHttpOperation>()
    private val httpCompletionChannel = Channel<Unit>(Channel.CONFLATED)

    fun start(request: NanoWasmHttpRequest): NativeHttpOperation {
        val operation = NativeHttpOperation(scope, handler, request, maxHttpResponseBytes) {
            httpCompletionChannel.trySend(Unit)
        }
        withOpsLock {
            unconsumedOps.add(operation)
        }
        if (operation.currentState() != 0) {
            httpCompletionChannel.trySend(Unit)
        }
        return operation
    }

    fun wakePendingHttp() {
        httpCompletionChannel.trySend(Unit)
    }

    suspend fun awaitPendingHttp(timeoutMillis: Long): Boolean {
        val hasCompleted = withOpsLock { unconsumedOps.any { it.currentState() != 0 } }
        if (hasCompleted) {
            httpCompletionChannel.tryReceive()
            return true
        }
        if (httpCompletionChannel.tryReceive().isSuccess) return true
        val hasAny = withOpsLock { unconsumedOps.isNotEmpty() }
        if (!hasAny) return false
        if (timeoutMillis <= 0L) {
            httpCompletionChannel.receive()
            return true
        }
        withTimeoutOrNull(timeoutMillis.milliseconds) {
            httpCompletionChannel.receive()
        }
        return true
    }

    fun cancelAll() {
        val snapshot = withOpsLock { unconsumedOps.toList().also { unconsumedOps.clear() } }
        snapshot.forEach { it.job.cancel() }
    }

    fun release(operation: NativeHttpOperation) {
        withOpsLock { unconsumedOps.remove(operation) }
    }

    fun close() {
        cancelAll()
        httpCompletionChannel.close()
        scope.cancel()
    }

    private inline fun <T> withOpsLock(block: () -> T): T {
        while (!opsLock.compareAndSet(0, 1)) {
            // Tiny in-memory list mutation only.
        }
        try {
            return block()
        } finally {
            opsLock.store(0)
        }
    }
}

@OptIn(ExperimentalAtomicApi::class)
private class NativeHttpOperation(
    scope: CoroutineScope,
    handler: NanoWasmHttpHandler,
    request: NanoWasmHttpRequest,
    maxHttpResponseBytes: Int,
    onCompleted: () -> Unit,
) {
    val state = AtomicInt(0)
    val response = AtomicReference<EncodedHttpResponse?>(null)
    val job: Job = scope.launch {
        try {
            response.store(encodeBoundedHttpResponse(handler.execute(request), maxHttpResponseBytes))
            state.store(1)
        } catch (_: CancellationException) {
            state.compareAndSet(0, -1).let {}
        } catch (_: Throwable) {
            state.compareAndSet(0, -1).let {}
        }
    }.apply {
        invokeOnCompletion {
            state.compareAndSet(0, -1).let {}
            onCompleted()
        }
    }

    fun currentState(): Int = state.load()
    fun currentResponse(): EncodedHttpResponse? = response.load()
}

private fun nativeHttpExecuteStart(
    userData: COpaquePointer?,
    requestMetadata: CPointer<UByteVar>?,
    requestMetadataLen: ULong,
    requestBody: CPointer<UByteVar>?,
    requestBodyLen: ULong,
): COpaquePointer? = try {
    val bridge = checkNotNull(userData).asStableRef<NativeHttpBridge>().get()
    val request = decodeHttpRequestMetadata(
        requestMetadata.toByteArray(requestMetadataLen),
        requestBody.toByteArray(requestBodyLen),
    )
    StableRef.create(bridge.start(request)).asCPointer()
} catch (_: Throwable) {
    null
}

private fun nativeHttpExecutePoll(
    userData: COpaquePointer?,
    operationPointer: COpaquePointer?,
    responseMetadataOut: CPointer<CPointerVar<UByteVar>>?,
    responseMetadataLenOut: CPointer<size_tVar>?,
    responseBodyOut: CPointer<CPointerVar<UByteVar>>?,
    responseBodyLenOut: CPointer<size_tVar>?,
): Int = try {
    @Suppress("UNUSED_VARIABLE") val ignored = userData
    val operation = checkNotNull(operationPointer).asStableRef<NativeHttpOperation>().get()
    when (operation.currentState()) {
        0 -> 0
        1 -> writeNativeHttpResponse(
            operation.currentResponse() ?: return -1,
            responseMetadataOut,
            responseMetadataLenOut,
            responseBodyOut,
            responseBodyLenOut,
        )
        else -> -1
    }
} catch (_: Throwable) {
    -1
}

private fun writeNativeHttpResponse(
    response: EncodedHttpResponse,
    responseMetadataOut: CPointer<CPointerVar<UByteVar>>?,
    responseMetadataLenOut: CPointer<size_tVar>?,
    responseBodyOut: CPointer<CPointerVar<UByteVar>>?,
    responseBodyLenOut: CPointer<size_tVar>?,
): Int {
    val nativeMetadata = response.metadata.copyToNativeBuffer() ?: return -1
    val nativeBody = response.body.copyToNativeBuffer()
    if (response.body.isNotEmpty() && nativeBody == null) {
        free(nativeMetadata)
        return -1
    }
    checkNotNull(responseMetadataOut).pointed.value = nativeMetadata
    checkNotNull(responseMetadataLenOut).pointed.value = response.metadata.size.convert()
    checkNotNull(responseBodyOut).pointed.value = nativeBody
    checkNotNull(responseBodyLenOut).pointed.value = response.body.size.convert()
    return 1
}

private fun nativeHttpExecuteDispose(
    userData: COpaquePointer?,
    operationPointer: COpaquePointer?,
) {
    if (operationPointer == null) return
    val stable = operationPointer.asStableRef<NativeHttpOperation>()
    val operation = stable.get()
    operation.job.cancel()
    userData?.asStableRef<NativeHttpBridge>()?.get()?.release(operation)
    stable.dispose()
}

private fun nativeHttpFreeBuffer(
    userData: COpaquePointer?,
    buffer: CPointer<UByteVar>?,
    bufferLen: ULong,
) {
    @Suppress("UNUSED_VARIABLE") val ignoredData = userData
    @Suppress("UNUSED_VARIABLE") val ignoredLength = bufferLen
    free(buffer)
}

private fun CPointer<UByteVar>?.toByteArray(size: ULong): ByteArray {
    if (size == 0UL) return ByteArray(0)
    val pointer = checkNotNull(this)
    require(size <= Int.MAX_VALUE.toULong())
    return ByteArray(size.toInt()) { index -> pointer[index].toByte() }
}

private fun ByteArray.copyToNativeBuffer(): CPointer<UByteVar>? {
    if (isEmpty()) return null
    val pointer = malloc(size.convert())?.reinterpret<UByteVar>() ?: return null
    usePinned { pinned -> memcpy(pointer, pinned.addressOf(0), size.convert()) }
    return pointer
}

private fun nativeHttpDispose(userData: COpaquePointer?) {
    if (userData != null) {
        val stable = userData.asStableRef<NativeHttpBridge>()
        stable.get().close()
        stable.dispose()
    }
}
