@file:OptIn(ExperimentalWasmJsInterop::class)

package dev.brahmkshatriya.nanowasm

import kotlin.js.ExperimentalWasmJsInterop
import kotlin.js.JsAny
import kotlin.js.Promise
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.withTimeoutOrNull
import kotlin.time.Duration.Companion.milliseconds

internal class WasmJsNanoWasmModule(
    private var module: JsAny?,
) : PlatformNanoWasmModule {
    override fun instantiate(
        limits: NanoWasmLimits,
        httpHandler: NanoWasmHttpHandler?,
        storage: NanoWasmStorage?,
        runtime: NanoWasmRuntime?,
        imports: NanoWasmImports,
    ): PlatformNanoWasmInstance {
        val current = checkNotNull(module) { "NanoWasm module is closed" }
        return WasmJsNanoWasmInstance(current, limits, httpHandler, storage, runtime, imports)
    }

    override fun close() {
        module = null
    }
}

internal class WasmJsNanoWasmInstance(
    module: JsAny,
    private val limits: NanoWasmLimits,
    private val httpHandler: NanoWasmHttpHandler?,
    storage: NanoWasmStorage?,
    linkedRuntime: NanoWasmRuntime?,
    private val imports: NanoWasmImports,
) : PlatformNanoWasmInstance {
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
    private val customImports: JsAny = imports.toJsHostImports()
    private val activeHttpJobs = mutableSetOf<Job>()
    private val httpWakeups = Channel<Unit>(Channel.CONFLATED)
    private var runtime: JsAny? = null

    init {
        try {
            runtime = jsInstantiateModule(
                module = module,
                runtimeModules = linkedRuntime.toJsRuntimeModules(),
                customImports = customImports,
                storagePath = storage?.backingPath ?: "",
                guestPath = storage?.guestPath ?: "/data",
                storageReadOnly = storage?.readOnly ?: true,
                maxHostCallBytes = limits.maxHostCallBytes,
                maxOutputBytes = limits.maxOutputBytes.toDouble(),
                maxWasiPollMillis = limits.maxWasiPollMillis.toDouble(),
                storageMaxBytes = storage?.maxBytes?.toDouble() ?: 0.0,
                storageMaxEntries = storage?.maxEntries ?: 0,
                storageMaxFileBytes = storage?.maxFileBytes?.toDouble() ?: 0.0,
                invokeHost = { index, encodedArguments -> invokeHostImport(index, encodedArguments) },
                executeHttp = { metadata, body -> executeHttp(metadata, body) },
            )
            checkMemoryLimit()
        } catch (failure: Throwable) {
            scope.cancel()
            runtime = null
            throw failure
        }
    }

    override fun resolveI32(exportName: String): PlatformNanoWasmI32Function {
        val current = checkNotNull(runtime) { "NanoWasm instance is closed" }
        val function = jsGetExportedFunction(current, exportName) ?: error("export not found: $exportName")
        return WasmJsNanoWasmI32Function(this, function)
    }

    override fun resolveFunction(
        exportName: String,
        type: NanoWasmFunctionType,
    ): PlatformNanoWasmFunction {
        val current = checkNotNull(runtime) { "NanoWasm instance is closed" }
        val function = jsGetExportedFunction(current, exportName) ?: error("export not found: $exportName")
        return WasmJsNanoWasmFunction(this, function, type)
    }

    override fun resolveMemory(exportName: String): PlatformNanoWasmMemory {
        val current = checkNotNull(runtime) { "NanoWasm instance is closed" }
        jsExportMemorySize(current, exportName)
        return WasmJsNanoWasmMemory(this, exportName)
    }

    override suspend fun awaitPendingHttp(timeoutMillis: Long): Boolean {
        if (httpWakeups.tryReceive().isSuccess) return true
        if (activeHttpJobs.isEmpty()) return false
        if (timeoutMillis <= 0L) {
            httpWakeups.receive()
            return true
        }
        withTimeoutOrNull(timeoutMillis.milliseconds) {
            httpWakeups.receive()
        }
        return true
    }

    override fun close() {
        if (runtime == null) return
        cancelAllHttpJobs()
        httpWakeups.close()
        scope.cancel()
        runtime = null
    }

    fun call(function: JsAny, first: Int, second: Int): Int {
        checkNotNull(runtime) { "NanoWasm instance is closed" }
        val result = jsCallI32(function, first, second)
        checkMemoryLimit()
        return result
    }

    suspend fun callAsync(function: JsAny, first: Int, second: Int): Int {
        checkNotNull(runtime) { "NanoWasm instance is closed" }
        val result = jsCallI32Async(function, first, second).awaitInt { cancelAllHttpJobs() }
        checkMemoryLimit()
        return result
    }

    fun callGeneric(
        function: JsAny,
        type: NanoWasmFunctionType,
        arguments: List<WasmValue>,
    ): List<WasmValue> {
        checkNotNull(runtime) { "NanoWasm instance is closed" }
        val encoded = jsCallGeneric(
            function,
            type.parameters.toKindString(),
            type.results.toKindString(),
            arguments.encodeWasmValues(),
        )
        checkMemoryLimit()
        return decodeWasmValues(encoded, type.results)
    }

    fun memorySize(exportName: String): Int =
        jsExportMemorySize(checkNotNull(runtime) { "NanoWasm instance is closed" }, exportName)

    fun memoryRead(exportName: String, offset: Int, length: Int): ByteArray =
        jsExportMemoryRead(
            checkNotNull(runtime) { "NanoWasm instance is closed" },
            exportName,
            offset,
            length,
        ).toKotlinByteArray()

    fun memoryWrite(exportName: String, offset: Int, bytes: ByteArray) {
        jsExportMemoryWrite(
            checkNotNull(runtime) { "NanoWasm instance is closed" },
            exportName,
            offset,
            bytes.toJsUint8Array(),
        )
    }

    private fun cancelAllHttpJobs() {
        val snapshot = activeHttpJobs.toList()
        activeHttpJobs.clear()
        snapshot.forEach(Job::cancel)
    }

    private fun invokeHostImport(index: Int, encodedArguments: String): String {
        val function = imports.functions[index]
        val arguments = decodeWasmValues(encodedArguments, function.type.parameters)
        val memory = NanoWasmCallerMemory(
            readBlock = { exportName, offset, length -> memoryRead(exportName, offset, length) },
            writeBlock = { exportName, offset, bytes -> memoryWrite(exportName, offset, bytes) },
            sizeBlock = { exportName -> memorySize(exportName) },
        )
        val results = function.callback.invoke(NanoWasmHostCall(arguments, memory))
        validateWasmValues(results, function.type.results, "host import result")
        return results.encodeWasmValues()
    }

    private fun checkMemoryLimit() {
        val current = runtime ?: return
        val max = limits.maxMemoryBytes
        if (max > 0) {
            check(jsMemorySize(current).toLong() <= max) {
                "Wasm memory limit exceeded: ${jsMemorySize(current)} > $max bytes"
            }
        }
    }

    private fun executeHttp(metadata: JsAny, body: JsAny): Promise<JsAny> =
        launchHttpPromise(
            scope = scope,
            handler = httpHandler,
            limits = limits,
            metadata = metadata,
            body = body,
            onJobCreated = { job ->
                activeHttpJobs.add(job)
                job.invokeOnCompletion {
                    activeHttpJobs.remove(job)
                    httpWakeups.trySend(Unit)
                }
            },
        )
}

private class WasmJsNanoWasmFunction(
    private val instance: WasmJsNanoWasmInstance,
    private var function: JsAny?,
    private val type: NanoWasmFunctionType,
) : PlatformNanoWasmFunction {
    override fun call(arguments: List<WasmValue>): List<WasmValue> =
        instance.callGeneric(checkNotNull(function) { "NanoWasm function is closed" }, type, arguments)

    override fun close() {
        function = null
    }
}

private class WasmJsNanoWasmMemory(
    private val instance: WasmJsNanoWasmInstance,
    private val exportName: String,
) : PlatformNanoWasmMemory {
    override fun size(): Int = instance.memorySize(exportName)
    override fun read(offset: Int, length: Int): ByteArray = instance.memoryRead(exportName, offset, length)

    override fun readInto(offset: Int, destination: ByteArray, destinationOffset: Int, length: Int) {
        if (length == 0) return
        instance.memoryRead(exportName, offset, length).copyInto(destination, destinationOffset)
    }

    override fun write(offset: Int, bytes: ByteArray) = instance.memoryWrite(exportName, offset, bytes)

    override fun writeFrom(offset: Int, source: ByteArray, sourceOffset: Int, length: Int) {
        if (length == 0) return
        val slice = if (sourceOffset == 0 && length == source.size) {
            source
        } else {
            source.copyOfRange(sourceOffset, sourceOffset + length)
        }
        instance.memoryWrite(exportName, offset, slice)
    }
}

private class WasmJsNanoWasmI32Function(
    private val instance: WasmJsNanoWasmInstance,
    private var function: JsAny?,
) : PlatformNanoWasmI32Function {
    override fun call(first: Int, second: Int): Int =
        instance.call(checkNotNull(function) { "NanoWasm function is closed" }, first, second)

    override suspend fun callAsync(first: Int, second: Int): Int =
        instance.callAsync(checkNotNull(function) { "NanoWasm function is closed" }, first, second)

    override fun close() {
        function = null
    }
}

internal fun List<WasmValueType>.toKindString(): String =
    joinToString(",") { it.ordinal.toString() }

private fun List<WasmValue>.encodeWasmValues(): String =
    joinToString(",") { value ->
        val bits = when (value) {
            is WasmValue.I32 -> value.value.toUInt().toULong()
            is WasmValue.I64 -> value.value.toULong()
            is WasmValue.F32 -> value.value.toBits().toUInt().toULong()
            is WasmValue.F64 -> value.value.toBits().toULong()
        }
        bits.toString(16)
    }

private fun decodeWasmValues(
    encoded: String,
    types: List<WasmValueType>,
): List<WasmValue> {
    if (types.isEmpty()) {
        require(encoded.isEmpty()) { "Wasm returned unexpected scalar values" }
        return emptyList()
    }
    val values = encoded.split(',')
    require(values.size == types.size) {
        "Wasm result count mismatch: expected ${types.size}, got ${values.size}"
    }
    return types.mapIndexed { index, type ->
        val bits = values[index].toULong(16)
        when (type) {
            WasmValueType.I32 -> WasmValue.I32(bits.toInt())
            WasmValueType.I64 -> WasmValue.I64(bits.toLong())
            WasmValueType.F32 -> WasmValue.F32(Float.fromBits(bits.toInt()))
            WasmValueType.F64 -> WasmValue.F64(Double.fromBits(bits.toLong()))
        }
    }
}
