package dev.brahmkshatriya.nanowasm.internal

import dev.brahmkshatriya.nanowasm.NanoWasmCallerMemory
import dev.brahmkshatriya.nanowasm.NanoWasmHostCall
import dev.brahmkshatriya.nanowasm.NanoWasmHttpHandler
import dev.brahmkshatriya.nanowasm.NanoWasmImports
import dev.brahmkshatriya.nanowasm.WasmValue
import dev.brahmkshatriya.nanowasm.WasmValueType
import dev.brahmkshatriya.nanowasm.decodeHttpRequestMetadata
import dev.brahmkshatriya.nanowasm.encodeBoundedHttpResponse
import dev.brahmkshatriya.nanowasm.validateWasmValues
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.atomic.AtomicInteger
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.launch
import kotlinx.coroutines.withTimeoutOrNull
import kotlin.time.Duration.Companion.milliseconds
import kotlinx.coroutines.yield

internal object NativeNanoWasm {
    const val ASYNC_PENDING: Long = Long.MIN_VALUE

    init {
        PlatformNativeLoader.load()
        nativeSetDefaultCacheDirectory(PlatformNativeLoader.cacheDirectory())
    }

    external fun nativeSetDefaultCacheDirectory(directory: String?)
    external fun nativeCompile(wasm: ByteArray): Long
    external fun nativeModuleClose(moduleHandle: Long)
    external fun nativeInstantiate(
        moduleHandle: Long,
        maxMemoryBytes: Long,
        fuel: Long,
        maxExecutionMillis: Long,
        maxTableElements: Long,
        maxHostCallBytes: Int,
        maxOutputBytes: Long,
        maxHttpResponseBytes: Int,
        maxWasiPollMillis: Long,
        httpHandler: JniHttpHandlerBridge?,
        storageBackingPath: String?,
        storageGuestPath: String?,
        storageReadOnly: Boolean,
        storageMaxBytes: Long,
        storageMaxEntries: Int,
        storageMaxFileBytes: Long,
    ): Long
    external fun nativeInstantiateWithRuntime(
        moduleHandle: Long,
        runtimeModuleNames: Array<String>,
        runtimeModules: Array<ByteArray>,
        maxMemoryBytes: Long,
        fuel: Long,
        maxExecutionMillis: Long,
        maxTableElements: Long,
        maxHostCallBytes: Int,
        maxOutputBytes: Long,
        maxHttpResponseBytes: Int,
        maxWasiPollMillis: Long,
        httpHandler: JniHttpHandlerBridge?,
        storageBackingPath: String?,
        storageGuestPath: String?,
        storageReadOnly: Boolean,
        storageMaxBytes: Long,
        storageMaxEntries: Int,
        storageMaxFileBytes: Long,
    ): Long
    external fun nativeInstantiateWithRuntimeAndImports(
        moduleHandle: Long,
        runtimeModuleNames: Array<String>,
        runtimeModules: Array<ByteArray>,
        importModules: Array<String>,
        importNames: Array<String>,
        importParameterKinds: Array<IntArray>,
        importResultKinds: Array<IntArray>,
        importsBridge: JniHostImportsBridge?,
        maxMemoryBytes: Long,
        fuel: Long,
        maxExecutionMillis: Long,
        maxTableElements: Long,
        maxHostCallBytes: Int,
        maxOutputBytes: Long,
        maxHttpResponseBytes: Int,
        maxWasiPollMillis: Long,
        httpHandler: JniHttpHandlerBridge?,
        storageBackingPath: String?,
        storageGuestPath: String?,
        storageReadOnly: Boolean,
        storageMaxBytes: Long,
        storageMaxEntries: Int,
        storageMaxFileBytes: Long,
    ): Long
    external fun nativeLoad(
        wasm: ByteArray,
        maxMemoryBytes: Long,
        fuel: Long,
        maxExecutionMillis: Long,
        maxTableElements: Long,
        maxHostCallBytes: Int,
        maxOutputBytes: Long,
        maxHttpResponseBytes: Int,
        maxWasiPollMillis: Long,
        httpHandler: JniHttpHandlerBridge?,
        storageBackingPath: String?,
        storageGuestPath: String?,
        storageReadOnly: Boolean,
        storageMaxBytes: Long,
        storageMaxEntries: Int,
        storageMaxFileBytes: Long,
    ): Long
    external fun nativeLoadWithRuntime(
        wasm: ByteArray,
        runtimeModuleNames: Array<String>,
        runtimeModules: Array<ByteArray>,
        maxMemoryBytes: Long,
        fuel: Long,
        maxExecutionMillis: Long,
        maxTableElements: Long,
        maxHostCallBytes: Int,
        maxOutputBytes: Long,
        maxHttpResponseBytes: Int,
        maxWasiPollMillis: Long,
        httpHandler: JniHttpHandlerBridge?,
        storageBackingPath: String?,
        storageGuestPath: String?,
        storageReadOnly: Boolean,
        storageMaxBytes: Long,
        storageMaxEntries: Int,
        storageMaxFileBytes: Long,
    ): Long
    external fun nativeLoadWithRuntimeAndImports(
        wasm: ByteArray,
        runtimeModuleNames: Array<String>,
        runtimeModules: Array<ByteArray>,
        importModules: Array<String>,
        importNames: Array<String>,
        importParameterKinds: Array<IntArray>,
        importResultKinds: Array<IntArray>,
        importsBridge: JniHostImportsBridge?,
        maxMemoryBytes: Long,
        fuel: Long,
        maxExecutionMillis: Long,
        maxTableElements: Long,
        maxHostCallBytes: Int,
        maxOutputBytes: Long,
        maxHttpResponseBytes: Int,
        maxWasiPollMillis: Long,
        httpHandler: JniHttpHandlerBridge?,
        storageBackingPath: String?,
        storageGuestPath: String?,
        storageReadOnly: Boolean,
        storageMaxBytes: Long,
        storageMaxEntries: Int,
        storageMaxFileBytes: Long,
    ): Long
    external fun nativeCallI32(handle: Long, exportName: String, first: Int, second: Int): Int
    external fun nativeResolveI32(handle: Long, exportName: String): Long
    external fun nativeCallResolvedI32(functionHandle: Long, first: Int, second: Int): Int
    external fun nativeCallResolvedI32AsyncStart(functionHandle: Long, first: Int, second: Int): Long
    external fun nativeCallResolvedI32AsyncPoll(futureHandle: Long): Long
    external fun nativeCallResolvedI32AsyncClose(futureHandle: Long)
    external fun nativeFunctionClose(functionHandle: Long)
    external fun nativeResolveFunction(
        handle: Long,
        exportName: String,
        parameterKinds: IntArray,
        resultKinds: IntArray,
    ): Long
    external fun nativeCallResolvedFunction(functionHandle: Long, argumentBits: LongArray): LongArray
    external fun nativeGenericFunctionClose(functionHandle: Long)
    external fun nativeMemorySize(handle: Long, exportName: String): Int
    external fun nativeMemoryRead(handle: Long, exportName: String, offset: Int, length: Int): ByteArray
    external fun nativeMemoryReadInto(
        handle: Long,
        exportName: String,
        offset: Int,
        destination: ByteArray,
        destinationOffset: Int,
        length: Int,
    )
    external fun nativeMemoryWrite(handle: Long, exportName: String, offset: Int, bytes: ByteArray)
    external fun nativeMemoryWriteFrom(
        handle: Long,
        exportName: String,
        offset: Int,
        source: ByteArray,
        sourceOffset: Int,
        length: Int,
    )
    external fun nativeCallerMemorySize(callerHandle: Long, exportName: String): Int
    external fun nativeCallerMemoryRead(callerHandle: Long, exportName: String, offset: Int, length: Int): ByteArray
    external fun nativeCallerMemoryWrite(callerHandle: Long, exportName: String, offset: Int, bytes: ByteArray)
    external fun nativeSetDeadlinePaused(handle: Long, paused: Boolean)
    external fun nativeInterrupt(handle: Long)
    external fun nativeClearInterrupt(handle: Long)
    external fun nativeGc(handle: Long)
    external fun nativeClose(handle: Long)
}

internal class JniHostImportsBridge(
    private val imports: NanoWasmImports,
) {
    @Volatile
    private var error: String? = null

    @Suppress("unused") // Called from JNI.
    fun invoke(functionIndex: Int, callerHandle: Long, argumentBits: LongArray): LongArray? = try {
        val function = imports.functions[functionIndex]
        require(argumentBits.size == function.type.parameters.size)
        val arguments = function.type.parameters.mapIndexed { index, type ->
            argumentBits[index].toWasmValue(type)
        }
        val memory = NanoWasmCallerMemory(
            readBlock = { exportName, offset, length ->
                NativeNanoWasm.nativeCallerMemoryRead(callerHandle, exportName, offset, length)
            },
            writeBlock = { exportName, offset, bytes ->
                NativeNanoWasm.nativeCallerMemoryWrite(callerHandle, exportName, offset, bytes)
            },
            sizeBlock = { exportName ->
                NativeNanoWasm.nativeCallerMemorySize(callerHandle, exportName)
            },
        )
        val results = function.callback.invoke(NanoWasmHostCall(arguments, memory))
        validateWasmValues(results, function.type.results, "host import result")
        results.map(WasmValue::toBits).toLongArray()
    } catch (throwable: Throwable) {
        error = throwable.message ?: throwable.toString()
        null
    }

    @Suppress("unused") // Called from JNI.
    fun consumeError(): String? = error.also { error = null }
}

internal fun WasmValue.toBits(): Long = when (this) {
    is WasmValue.I32 -> value.toUInt().toLong()
    is WasmValue.I64 -> value
    is WasmValue.F32 -> value.toBits().toUInt().toLong()
    is WasmValue.F64 -> value.toBits()
}

internal fun Long.toWasmValue(type: WasmValueType): WasmValue = when (type) {
    WasmValueType.I32 -> WasmValue.I32(toInt())
    WasmValueType.I64 -> WasmValue.I64(this)
    WasmValueType.F32 -> WasmValue.F32(Float.fromBits(toInt()))
    WasmValueType.F64 -> WasmValue.F64(Double.fromBits(this))
}

internal expect object PlatformNativeLoader {
    fun load()
    fun cacheDirectory(): String?
}

internal class JniHttpHandlerBridge(
    private val handler: NanoWasmHttpHandler,
    private val maxHttpResponseBytes: Int,
) {
    private val supervisorJob = SupervisorJob()
    private val scope = CoroutineScope(supervisorJob + Dispatchers.IO)
    private val unconsumedOperations = ConcurrentHashMap.newKeySet<JniHttpOperation>()
    private val progressChannel = Channel<Unit>(Channel.CONFLATED)
    private val httpCompletionChannel = Channel<Unit>(Channel.CONFLATED)

    @Suppress("unused") // Called from JNI.
    fun start(metadata: ByteArray, body: ByteArray): JniHttpOperation {
        var created: JniHttpOperation? = null
        val operation = JniHttpOperation(
            scope = scope,
            handler = handler,
            metadata = metadata,
            body = body,
            maxHttpResponseBytes = maxHttpResponseBytes,
            onCompleted = {
                progressChannel.trySend(Unit)
                httpCompletionChannel.trySend(Unit)
            },
            onDisposed = {
                created?.let(unconsumedOperations::remove)
            },
        )
        created = operation
        unconsumedOperations.add(operation)
        if (operation.isDisposed()) {
            unconsumedOperations.remove(operation)
        } else if (operation.pollStatus() != 0) {
            progressChannel.trySend(Unit)
            httpCompletionChannel.trySend(Unit)
        }
        return operation
    }

    suspend fun awaitProgress() {
        if (progressChannel.tryReceive().isSuccess) return
        if (unconsumedOperations.none { it.pollStatus() == 0 }) {
            yield()
            return
        }
        withTimeoutOrNull(10.milliseconds) { progressChannel.receive() }
    }

    fun wakePendingHttp() {
        httpCompletionChannel.trySend(Unit)
    }

    suspend fun awaitPendingHttp(timeoutMillis: Long): Boolean {
        if (unconsumedOperations.any { it.pollStatus() != 0 }) {
            httpCompletionChannel.tryReceive()
            return true
        }
        if (httpCompletionChannel.tryReceive().isSuccess) return true
        if (unconsumedOperations.isEmpty()) return false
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
        val snapshot = unconsumedOperations.toList()
        unconsumedOperations.clear()
        snapshot.forEach(JniHttpOperation::cancel)
    }

    @Suppress("unused") // Called from JNI.
    fun close() {
        cancelAll()
        progressChannel.close()
        httpCompletionChannel.close()
        supervisorJob.cancel()
    }
}

internal class JniHttpOperation(
    scope: CoroutineScope,
    handler: NanoWasmHttpHandler,
    metadata: ByteArray,
    body: ByteArray,
    maxHttpResponseBytes: Int,
    onCompleted: () -> Unit,
    private val onDisposed: () -> Unit = {},
) {
    private val status = AtomicInteger(0)
    private val disposed = AtomicInteger(0)

    @Volatile
    private var response: JniHttpResponse? = null

    private val job: Job = scope.launch {
        try {
            val value = encodeBoundedHttpResponse(
                handler.execute(decodeHttpRequestMetadata(metadata, body)),
                maxHttpResponseBytes,
            )
            response = JniHttpResponse(metadata = value.metadata, body = value.body)
            status.compareAndSet(0, 1)
        } catch (_: CancellationException) {
            status.compareAndSet(0, -1)
        } catch (_: Throwable) {
            status.compareAndSet(0, -1)
        }
    }.apply {
        invokeOnCompletion {
            status.compareAndSet(0, -1)
            onCompleted()
        }
    }

    @Suppress("unused") // Called from JNI.
    fun pollStatus(): Int = status.get()

    fun isDisposed(): Boolean = disposed.get() != 0

    @Suppress("unused") // Called from JNI.
    fun takeResponse(): JniHttpResponse? = response.also { response = null }

    @Suppress("unused") // Called from JNI.
    fun cancel() {
        if (disposed.compareAndSet(0, 1)) {
            onDisposed()
        }
        status.compareAndSet(0, -1)
        job.cancel()
    }
}

internal class JniHttpResponse(
    @get:Suppress("unused")
    val metadata: ByteArray,
    @get:Suppress("unused")
    val body: ByteArray,
)
