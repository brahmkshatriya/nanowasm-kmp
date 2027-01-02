package dev.brahmkshatriya.nanowasm

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.async
import kotlinx.coroutines.cancel
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.delay
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.Semaphore
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeoutOrNull
import kotlinx.coroutines.yield
import kotlin.concurrent.Volatile
import kotlin.concurrent.atomics.AtomicInt
import kotlin.concurrent.atomics.ExperimentalAtomicApi
import kotlin.coroutines.AbstractCoroutineContextElement
import kotlin.coroutines.CoroutineContext
import kotlin.time.Duration
import kotlin.time.Duration.Companion.milliseconds
import kotlin.time.TimeSource

/**
 * Coroutine context element marking a long-lived pull/stream invocation (such as `backgroundEvents`)
 * so the host skips the per-invocation wall-clock timeout while still enforcing per-step Wasm CPU
 * execution limits.
 */
class NanoWasmUnboundedWaitContext : AbstractCoroutineContextElement(Key) {
    companion object Key : CoroutineContext.Key<NanoWasmUnboundedWaitContext>
}

suspend fun <T> withNanoWasmUnboundedWait(block: suspend () -> T): T =
    withContext(NanoWasmUnboundedWaitContext()) { block() }

interface NanoWasmExtensionTransport {
    val supportsPersistentResources: Boolean get() = false
    val supportsConcurrentInvocations: Boolean get() = false

    suspend fun invoke(methodId: Int, arguments: ByteArray = ByteArray(0)): ByteArray

    fun invokeSync(methodId: Int, arguments: ByteArray = ByteArray(0)): ByteArray =
        error("Synchronous extension invocation is not supported by this transport")

    fun pauseExecutionDeadline(): AutoCloseable? = null

    fun close() {}
}

class NanoWasmExtensionException(
    val remoteType: String,
    message: String,
    val guestStackTrace: String? = null,
) : RuntimeException(message)

internal interface NanoWasmServiceAwareTransport : NanoWasmExtensionTransport {
    suspend fun closeHostServices()
}

fun createNanoWasmExtensionTransport(
    wasm: ByteArray,
    limits: NanoWasmLimits = NanoWasmLimits(),
    services: NanoWasmHostServices = NanoWasmHostServices(),
    runtime: NanoWasmRuntime? = null,
    manifest: NanoWasmExtensionManifest? = null,
    maxArgumentBytes: Int = limits.maxHostCallBytes,
    maxResultBytes: Int = 16 * 1024 * 1024,
): NanoWasmExtensionTransport {
    require(wasm.isNotEmpty()) { "wasm must not be empty" }
    require(limits.maxModuleBytes == 0 || wasm.size <= limits.maxModuleBytes) {
        "wasm module is too large: ${wasm.size} > ${limits.maxModuleBytes} bytes"
    }
    validateRuntimeModuleSizes(limits, runtime)
    require(maxArgumentBytes >= 0) { "maxArgumentBytes must be >= 0" }
    require(maxResultBytes >= 0) { "maxResultBytes must be >= 0" }
    val router = services.createServiceRouter(manifest?.id, limits.maxHostCallBytes)
    createPlatformNanoWasmExtensionTransport(
        wasm = wasm,
        limits = limits,
        httpHandler = router,
        storage = services.effectiveStorage(),
        runtime = runtime,
        maxArgumentBytes = maxArgumentBytes,
        maxResultBytes = maxResultBytes,
    )?.let { platformTransport ->
        return object : NanoWasmServiceAwareTransport, NanoWasmExtensionTransport by platformTransport {
            override suspend fun closeHostServices() {
                router?.closeAll()
            }

            override fun close() {
                try {
                    router?.closeSync()
                } finally {
                    platformTransport.close()
                }
            }
        }
    }

    return createLocalExtensionTransport(
        wasm = wasm,
        limits = limits,
        httpHandler = router,
        router = router,
        storage = services.effectiveStorage(),
        runtime = runtime,
        manifest = manifest,
        services = services,
        maxArgumentBytes = maxArgumentBytes,
        maxResultBytes = maxResultBytes,
    )
}

fun createRawNanoWasmExtensionTransport(
    wasm: ByteArray,
    limits: NanoWasmLimits = NanoWasmLimits(),
    httpHandler: NanoWasmHttpHandler? = null,
    storage: NanoWasmStorage? = null,
    runtime: NanoWasmRuntime? = null,
    maxArgumentBytes: Int = limits.maxHostCallBytes,
    maxResultBytes: Int = 16 * 1024 * 1024,
): NanoWasmExtensionTransport {
    require(wasm.isNotEmpty()) { "wasm must not be empty" }
    require(limits.maxModuleBytes == 0 || wasm.size <= limits.maxModuleBytes) {
        "wasm module is too large: ${wasm.size} > ${limits.maxModuleBytes} bytes"
    }
    validateRuntimeModuleSizes(limits, runtime)
    require(maxArgumentBytes >= 0) { "maxArgumentBytes must be >= 0" }
    require(maxResultBytes >= 0) { "maxResultBytes must be >= 0" }
    return createLocalExtensionTransport(
        wasm = wasm,
        limits = limits,
        httpHandler = httpHandler,
        router = null,
        storage = storage,
        runtime = runtime,
        manifest = null,
        services = NanoWasmHostServices(),
        maxArgumentBytes = maxArgumentBytes,
        maxResultBytes = maxResultBytes,
    )
}

private fun createLocalExtensionTransport(
    wasm: ByteArray,
    limits: NanoWasmLimits,
    httpHandler: NanoWasmHttpHandler?,
    router: NanoWasmHostServiceRouter?,
    storage: NanoWasmStorage?,
    runtime: NanoWasmRuntime?,
    manifest: NanoWasmExtensionManifest?,
    services: NanoWasmHostServices,
    maxArgumentBytes: Int,
    maxResultBytes: Int,
): NanoWasmExtensionTransport {
    val instance = NanoWasm.load(
        wasm = wasm,
        limits = limits,
        httpHandler = httpHandler,
        storage = storage,
        runtime = runtime,
    )
    try {
        instance.ensureExtensionStarted()
    } catch (failure: Throwable) {
        try {
            router?.closeSync()
        } finally {
            instance.close()
        }
        throw failure
    }
    return LocalNanoWasmExtensionTransport(
        instance = instance,
        router = router,
        manifest = manifest,
        services = services,
        limits = limits,
        maxArgumentBytes = maxArgumentBytes,
        maxResultBytes = maxResultBytes,
    )
}

private class LocalNanoWasmExtensionTransport(
    private val instance: NanoWasmInstance,
    private val router: NanoWasmHostServiceRouter?,
    private val manifest: NanoWasmExtensionManifest?,
    private val services: NanoWasmHostServices,
    private val limits: NanoWasmLimits,
    private val maxArgumentBytes: Int,
    private val maxResultBytes: Int,
) : NanoWasmServiceAwareTransport {
    private val callGate = Mutex()
    private val muxSession: MultiplexedExtensionSession? = MultiplexedExtensionSession.tryCreate(
        instance = instance,
        maxArgumentBytes = maxArgumentBytes,
        maxResultBytes = maxResultBytes,
    )
    private val executionDeadline = PauseableExecutionDeadline { paused ->
        instance.setExecutionDeadlinePaused(paused)
    }
    override val supportsPersistentResources: Boolean = true
    override val supportsConcurrentInvocations: Boolean
        get() = muxSession != null

    override suspend fun invoke(methodId: Int, arguments: ByteArray): ByteArray =
        withContext(Dispatchers.Default) {
            val mux = muxSession
            if (mux != null) {
                invokeMultiplexed(mux, methodId, arguments)
            } else {
                callGate.withLock { invokeLegacyLocked(methodId, arguments) }
            }
        }

    private suspend fun invokeMultiplexed(
        mux: MultiplexedExtensionSession,
        methodId: Int,
        arguments: ByteArray,
    ): ByteArray = invokeLogged(methodId, arguments) {
        executeWithDeadline { mux.invoke(methodId, arguments) }
    }

    private suspend fun invokeLegacyLocked(
        methodId: Int,
        arguments: ByteArray,
    ): ByteArray = invokeLogged(methodId, arguments) {
        executeWithDeadline {
            instance.callExtension(methodId, arguments, maxArgumentBytes, maxResultBytes)
        }
    }

    private suspend fun invokeLogged(
        methodId: Int,
        arguments: ByteArray,
        block: suspend () -> ByteArray,
    ): ByteArray {
        services.logger?.log(
            NanoWasmExtensionLogEvent(
                manifest?.id,
                NanoWasmExtensionLogEvent.Level.Debug,
                "Calling extension method $methodId (${arguments.size} argument bytes)",
            ),
        )
        try {
            val result = block()
            services.logger?.log(
                NanoWasmExtensionLogEvent(
                    manifest?.id,
                    NanoWasmExtensionLogEvent.Level.Debug,
                    "Extension method $methodId completed (${result.size} result bytes)",
                ),
            )
            return result
        } catch (cancelled: CancellationException) {
            services.logger?.log(
                NanoWasmExtensionLogEvent(
                    manifest?.id,
                    NanoWasmExtensionLogEvent.Level.Debug,
                    "Extension method $methodId cancelled: ${cancelled.message ?: cancelled::class.simpleName}",
                ),
            )
            throw cancelled
        } catch (failure: Throwable) {
            services.logger?.log(
                NanoWasmExtensionLogEvent(
                    manifest?.id,
                    NanoWasmExtensionLogEvent.Level.Error,
                    "Extension method $methodId failed",
                    failure,
                ),
            )
            throw failure
        }
    }

    private suspend fun executeWithDeadline(block: suspend () -> ByteArray): ByteArray =
        if (limits.maxExecutionMillis > 0 && currentCoroutineContext()[NanoWasmUnboundedWaitContext] == null) {
            executionDeadline.withDeadline(limits.maxExecutionMillis.milliseconds, block)
        } else {
            block()
        }

    override fun pauseExecutionDeadline(): AutoCloseable = executionDeadline.pause()

    override fun invokeSync(methodId: Int, arguments: ByteArray): ByteArray {
        val mux = muxSession
        if (mux != null) {
            services.logger?.log(
                NanoWasmExtensionLogEvent(
                    manifest?.id,
                    NanoWasmExtensionLogEvent.Level.Debug,
                    "Calling synchronous extension method $methodId (${arguments.size} argument bytes)",
                ),
            )
            return mux.invokeSync(methodId, arguments)
        }
        check(callGate.tryLock()) {
            "extension transport is busy; a synchronous call cannot wait for another invocation"
        }
        try {
            services.logger?.log(
                NanoWasmExtensionLogEvent(
                    manifest?.id,
                    NanoWasmExtensionLogEvent.Level.Debug,
                    "Calling synchronous extension method $methodId (${arguments.size} argument bytes)",
                ),
            )
            return instance.callExtensionSync(methodId, arguments, maxArgumentBytes, maxResultBytes)
        } finally {
            callGate.unlock()
        }
    }

    override suspend fun closeHostServices() {
        try {
            muxSession?.closeAsync()
        } finally {
            router?.closeAll()
        }
    }

    override fun close() {
        try {
            muxSession?.close()
        } finally {
            try {
                router?.closeSync()
            } finally {
                instance.close()
            }
        }
    }
}

private class MultiplexedExtensionSession private constructor(
    private val instance: NanoWasmInstance,
    private val memory: NanoWasmMemory,
    private val muxOpen: NanoWasmI32Function,
    private val muxArgWindow: NanoWasmI32Function,
    private val muxArgCommit: NanoWasmI32Function,
    private val muxStart: NanoWasmI32Function,
    private val muxPoll: NanoWasmI32Function,
    private val muxNextWakeMillis: NanoWasmI32Function,
    private val muxStatus: NanoWasmI32Function,
    private val muxCancel: NanoWasmI32Function,
    private val muxPayloadLength: NanoWasmI32Function,
    private val muxPayloadWindow: NanoWasmI32Function,
    private val muxClose: NanoWasmI32Function,
    private val maxArgumentBytes: Int,
    private val maxResultBytes: Int,
) {
    private val vmLock = Mutex()
    private val concurrencyPermits = Semaphore(60)
    private val activeCalls = linkedMapOf<Int, CompletableDeferred<ByteArray>>()
    private val pumpScope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
    private val pumpWake = Channel<Unit>(Channel.CONFLATED)
    private var pumpJob: Job? = null
    private var lastPollMark = TimeSource.Monotonic.markNow()

    @Volatile
    private var closed: Boolean = false

    suspend fun invoke(methodId: Int, arguments: ByteArray): ByteArray {
        validateArgumentSize(arguments)
        currentCoroutineContext().ensureActive()
        concurrencyPermits.acquire()
        try {
            return invokeWithPermit(methodId, arguments)
        } finally {
            concurrencyPermits.release()
        }
    }

    private suspend fun invokeWithPermit(methodId: Int, arguments: ByteArray): ByteArray {

        val deferred = CompletableDeferred<ByteArray>()
        var callId = 0
        var immediate: Result<ByteArray>? = null
        var preFinished: List<Pair<CompletableDeferred<ByteArray>, Result<ByteArray>>> = emptyList()
        var otherFinished: List<Pair<CompletableDeferred<ByteArray>, Result<ByteArray>>> = emptyList()
        withContext(NonCancellable) {
            vmLock.withLock {
                check(!closed) { "NanoWasm extension transport is closed" }
                val hadActiveCalls = activeCalls.isNotEmpty()
                preFinished = syncClockBeforeMuxStartLocked(hadActiveCalls)
                val opened = openAndStageArgumentsLocked(arguments)
                callId = opened
                try {
                    val state = muxStart.invokeAsync(opened, methodId)
                    if (state != ExtensionProtocol.PENDING) {
                        immediate = collectAndCloseLocked(opened, state)
                    } else {
                        registerPendingMuxCallLocked(opened, deferred, hadActiveCalls)
                    }
                    otherFinished = drainOtherFinishedCallsLocked()
                } catch (failure: Throwable) {
                    closeCallQuietly(opened)
                    throw failure
                }
            }
        }
        completeFinishedCalls(preFinished)
        completeFinishedCalls(otherFinished)
        immediate?.let { return it.getOrThrow() }

        return try {
            deferred.await()
        } catch (cancelled: CancellationException) {
            cancelActiveCall(callId)
            throw cancelled
        }
    }

    fun invokeSync(methodId: Int, arguments: ByteArray): ByteArray {
        validateArgumentSize(arguments)
        check(vmLock.tryLock()) {
            "extension transport is busy; a synchronous call cannot wait for another invocation"
        }
        try {
            check(!closed) { "NanoWasm extension transport is closed" }
            val callId = openAndStageArgumentsLocked(arguments)
            try {
                val state = muxStart(callId, methodId)
                if (state == ExtensionProtocol.PENDING) {
                    muxCancel(callId, 0)
                    muxClose(callId, 0)
                    error("non-suspending extension method $methodId attempted to suspend")
                }
                return collectAndCloseLocked(callId, state).getOrThrow()
            } catch (failure: Throwable) {
                closeCallQuietly(callId)
                throw failure
            }
        } finally {
            vmLock.unlock()
        }
    }

    suspend fun closeAsync() {
        val jobToJoin: Job?
        val pending: List<CompletableDeferred<ByteArray>>
        withContext(NonCancellable) {
            closed = true
            signalPumpWake()
            jobToJoin = pumpJob
            vmLock.withLock {
                pending = activeCalls.values.toList()
                val ids = activeCalls.keys.toList()
                activeCalls.clear()
                for (id in ids) {
                    cancelCallQuietly(id)
                    closeCallQuietly(id)
                }
            }
        }
        val cause = IllegalStateException("NanoWasm extension transport closed")
        pending.forEach { it.completeExceptionally(cause) }
        pumpWake.close()
        pumpScope.cancel()
        try {
            withContext(NonCancellable) { jobToJoin?.join() }
        } catch (cancelled: CancellationException) {
            throw cancelled
        } catch (_: Throwable) {
        }
    }

    fun close() {
        if (closed) return
        closed = true
        signalPumpWake()
        pumpWake.close()
        pumpScope.cancel()
        val cause = IllegalStateException("NanoWasm extension transport closed")
        if (vmLock.tryLock()) {
            try {
                val pending = activeCalls.values.toList()
                activeCalls.clear()
                pending.forEach { it.completeExceptionally(cause) }
            } finally {
                vmLock.unlock()
            }
        }
    }

    private fun validateArgumentSize(arguments: ByteArray) {
        require(maxArgumentBytes == 0 || arguments.size <= maxArgumentBytes) {
            "extension argument payload is too large: ${arguments.size} > $maxArgumentBytes bytes"
        }
    }

    private fun openAndStageArgumentsLocked(arguments: ByteArray): Int {
        val callId = muxOpen(arguments.size, 0)
        check(callId > 0) { "extension rejected multiplexed call open (size=${arguments.size})" }
        if (arguments.isEmpty()) return callId
        var offset = 0
        try {
            while (offset < arguments.size) {
                val chunk = minOf(ExtensionProtocol.BULK_WINDOW_BYTES, arguments.size - offset)
                val ptr = muxArgWindow(callId, chunk)
                check(ptr >= 0) { "extension rejected multiplexed argument window of $chunk bytes" }
                memory.writeFrom(ptr, arguments, offset, chunk)
                check(muxArgCommit(callId, offset) == 0) {
                    "extension rejected multiplexed argument commit at $offset ($chunk bytes)"
                }
                offset += chunk
            }
            return callId
        } catch (failure: Throwable) {
            closeCallQuietly(callId)
            throw failure
        }
    }

    private suspend fun cancelActiveCall(callId: Int) {
        val finished = withContext(NonCancellable) {
            vmLock.withLock {
                if (closed) return@withLock emptyList()
                val removed = activeCalls.remove(callId)
                if (removed != null) {
                    cancelCallQuietly(callId)
                    closeCallQuietly(callId)
                    signalPumpWake()
                    drainOtherFinishedCallsLocked()
                } else {
                    emptyList()
                }
            }
        }
        completeFinishedCalls(finished)
    }

    private suspend fun cancelCallQuietly(callId: Int) {
        try {
            muxCancel.invokeAsync(callId, 0)
        } catch (cancelled: CancellationException) {
            throw cancelled
        } catch (_: Throwable) {
        }
    }

    private fun closeCallQuietly(callId: Int) {
        try {
            muxClose(callId, 0)
        } catch (_: Throwable) {
        }
    }

    private suspend fun syncClockBeforeMuxStartLocked(
        hadActiveCalls: Boolean,
    ): List<Pair<CompletableDeferred<ByteArray>, Result<ByteArray>>> {
        val pendingElapsed = lastPollMark.elapsedNow().inWholeMilliseconds
            .coerceIn(0L, Int.MAX_VALUE.toLong())
            .toInt()
        lastPollMark = TimeSource.Monotonic.markNow()
        if (pendingElapsed > 0 && (hadActiveCalls || muxNextWakeMillis(0, 0) >= 0)) {
            muxPoll.invokeAsync(pendingElapsed, 0)
            return drainOtherFinishedCallsLocked()
        }
        return emptyList()
    }

    private fun registerPendingMuxCallLocked(
        callId: Int,
        deferred: CompletableDeferred<ByteArray>,
        hadActiveCalls: Boolean,
    ) {
        if (!hadActiveCalls) {
            lastPollMark = TimeSource.Monotonic.markNow()
        }
        activeCalls[callId] = deferred
        ensurePumpRunningLocked()
        signalPumpWake()
    }

    private fun ensurePumpRunningLocked() {
        val existing = pumpJob
        if (existing != null && existing.isActive) return
        lastPollMark = TimeSource.Monotonic.markNow()
        pumpJob = pumpScope.launch { pumpLoop() }
    }

    private fun signalPumpWake() {
        pumpWake.trySend(Unit)
        instance.wakePendingHttp()
    }

    private suspend fun pumpLoop() {
        try {
            while (!closed) {
                val step = try {
                    pollStep()
                } catch (cancelled: CancellationException) {
                    throw cancelled
                } catch (failure: Throwable) {
                    failAllActiveCalls(failure)
                    return
                }
                completeFinishedCalls(step.finished)
                if (!step.hasRemaining) {
                    val received = pumpWake.receiveCatching()
                    if (received.isClosed) return
                    continue
                }
                waitForNextMuxWake(step.nextWakeMillis)
            }
        } finally {
            if (closed) {
                failAllActiveCalls(IllegalStateException("NanoWasm extension transport closed"))
            }
        }
    }

    private class PollStep(
        val finished: List<Pair<CompletableDeferred<ByteArray>, Result<ByteArray>>>,
        val hasRemaining: Boolean,
        val nextWakeMillis: Int,
    )

    private suspend fun pollStep(): PollStep = withContext(NonCancellable) {
        vmLock.withLock {
            if (closed || activeCalls.isEmpty()) {
                return@withLock PollStep(emptyList(), hasRemaining = false, nextWakeMillis = -1)
            }
            val elapsedMillis = lastPollMark.elapsedNow().inWholeMilliseconds
                .coerceIn(0L, Int.MAX_VALUE.toLong())
                .toInt()
            lastPollMark = TimeSource.Monotonic.markNow()
            muxPoll.invokeAsync(elapsedMillis, 0)
            val finished = drainOtherFinishedCallsLocked()
            val hasRemaining = activeCalls.isNotEmpty()
            val nextWake = if (hasRemaining) muxNextWakeMillis(0, 0) else -1
            PollStep(finished, hasRemaining, nextWake)
        }
    }

    private fun drainOtherFinishedCallsLocked(): List<Pair<CompletableDeferred<ByteArray>, Result<ByteArray>>> {
        if (activeCalls.isEmpty()) return emptyList()
        var finished: MutableList<Pair<CompletableDeferred<ByteArray>, Result<ByteArray>>>? = null
        val iterator = activeCalls.entries.iterator()
        while (iterator.hasNext()) {
            val entry = iterator.next()
            val callId = entry.key
            val deferred = entry.value
            val state = muxStatus(callId, 0)
            if (state == ExtensionProtocol.PENDING) continue
            iterator.remove()
            val outcome = collectAndCloseLocked(callId, state)
            if (finished == null) finished = mutableListOf()
            finished.add(deferred to outcome)
        }
        return finished ?: emptyList()
    }

    private fun collectAndCloseLocked(callId: Int, state: Int): Result<ByteArray> = try {
        val result = when (state) {
            ExtensionProtocol.SUCCESS -> Result.success(readMuxPayloadLocked(callId, "result"))
            ExtensionProtocol.FAILURE -> {
                val bytes = readMuxPayloadLocked(callId, "error")
                Result.failure(decodeExtensionFailure(bytes))
            }
            ExtensionProtocol.CANCELLED -> {
                val bytes = readMuxPayloadLocked(callId, "error")
                val failure = decodeExtensionFailure(bytes)
                Result.failure(CancellationException("extension call cancelled: ${failure.message}"))
            }
            else -> Result.failure(IllegalStateException("invalid extension call state: $state"))
        }
        result
    } catch (failure: Throwable) {
        Result.failure(failure)
    } finally {
        closeCallQuietly(callId)
    }

    private fun readMuxPayloadLocked(callId: Int, label: String): ByteArray {
        val length = muxPayloadLength(callId, 0)
        if (length == 0) return ByteArray(0)
        require(length in 0..maxResultBytes) { "invalid extension $label length: $length" }
        val output = ByteArray(length)
        var offset = 0
        while (offset < length) {
            val chunk = minOf(ExtensionProtocol.BULK_WINDOW_BYTES, length - offset)
            val ptr = muxPayloadWindow(callId, offset)
            check(ptr >= 0) { "extension rejected multiplexed $label window at $offset ($chunk bytes)" }
            memory.readInto(ptr, output, offset, chunk)
            offset += chunk
        }
        return output
    }

    private fun completeFinishedCalls(
        finished: List<Pair<CompletableDeferred<ByteArray>, Result<ByteArray>>>,
    ) {
        for ([deferred, outcome] in finished) {
            val value = outcome.getOrNull()
            if (outcome.isSuccess && value != null) {
                deferred.complete(value)
            } else {
                val err = outcome.exceptionOrNull() ?: IllegalStateException("extension call failed")
                if (err is CancellationException) {
                    deferred.cancel(err)
                } else {
                    deferred.completeExceptionally(err)
                }
            }
        }
    }

    private suspend fun failAllActiveCalls(failure: Throwable) {
        val pending = withContext(NonCancellable) {
            vmLock.withLock {
                val copy = activeCalls.values.toList()
                activeCalls.clear()
                copy
            }
        }
        pending.forEach { it.completeExceptionally(failure) }
    }

    private suspend fun waitForNextMuxWake(wakeMillis: Int) {
        if (pumpWake.tryReceive().isSuccess) return
        when {
            wakeMillis == 0 -> yield()
            wakeMillis > 0 -> {
                if (!instance.awaitPendingHttp(wakeMillis.toLong())) {
                    withTimeoutOrNull(wakeMillis.milliseconds) { pumpWake.receive() }
                }
            }
            else -> {
                if (!instance.awaitPendingHttp(50L)) {
                    withTimeoutOrNull(1.milliseconds) { pumpWake.receive() }
                }
            }
        }
    }

    companion object {
        fun tryCreate(
            instance: NanoWasmInstance,
            maxArgumentBytes: Int,
            maxResultBytes: Int,
        ): MultiplexedExtensionSession? {
            val open = instance.resolveI32OrNull(ExtensionProtocol.MUX_OPEN) ?: return null
            val argWindow = instance.resolveI32OrNull(ExtensionProtocol.MUX_ARG_WINDOW) ?: return null
            val argCommit = instance.resolveI32OrNull(ExtensionProtocol.MUX_ARG_COMMIT) ?: return null
            val start = instance.resolveI32OrNull(ExtensionProtocol.MUX_START) ?: return null
            val poll = instance.resolveI32OrNull(ExtensionProtocol.MUX_POLL) ?: return null
            val nextWake = instance.resolveI32OrNull(ExtensionProtocol.MUX_NEXT_WAKE_MILLIS) ?: return null
            val status = instance.resolveI32OrNull(ExtensionProtocol.MUX_STATUS) ?: return null
            val cancel = instance.resolveI32OrNull(ExtensionProtocol.MUX_CANCEL) ?: return null
            val payloadLen = instance.resolveI32OrNull(ExtensionProtocol.MUX_PAYLOAD_LENGTH) ?: return null
            val payloadWin = instance.resolveI32OrNull(ExtensionProtocol.MUX_PAYLOAD_WINDOW) ?: return null
            val close = instance.resolveI32OrNull(ExtensionProtocol.MUX_CLOSE) ?: return null
            val memory = instance.memory("memory")
            return MultiplexedExtensionSession(
                instance = instance,
                memory = memory,
                muxOpen = open,
                muxArgWindow = argWindow,
                muxArgCommit = argCommit,
                muxStart = start,
                muxPoll = poll,
                muxNextWakeMillis = nextWake,
                muxStatus = status,
                muxCancel = cancel,
                muxPayloadLength = payloadLen,
                muxPayloadWindow = payloadWin,
                muxClose = close,
                maxArgumentBytes = maxArgumentBytes,
                maxResultBytes = maxResultBytes,
            )
        }
    }
}

private fun NanoWasmInstance.resolveI32OrNull(exportName: String): NanoWasmI32Function? = try {
    functionI32(exportName)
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

@OptIn(ExperimentalAtomicApi::class)
internal class PauseableExecutionDeadline(
    private val onPauseStateChanged: (Boolean) -> Unit = {},
) {
    private val stateLock = AtomicInt(0)
    private var pauseDepth: Int = 0
    private val activeBudgets = mutableListOf<ActiveBudget>()

    fun pause(): AutoCloseable {
        withStateLock {
            val enteredPause = pauseDepth == 0
            pauseDepth++
            if (enteredPause) {
                activeBudgets.forEach(ActiveBudget::pauseLocked)
                onPauseStateChanged(true)
            }
        }
        val released = AtomicInt(0)
        return AutoCloseable {
            if (!released.compareAndSet(0, 1)) return@AutoCloseable
            withStateLock {
                if (pauseDepth <= 0) return@withStateLock
                pauseDepth--
                if (pauseDepth == 0) {
                    activeBudgets.forEach(ActiveBudget::resumeLocked)
                    onPauseStateChanged(false)
                }
            }
        }
    }

    suspend fun <T> withDeadline(budget: Duration, block: suspend () -> T): T {
        if (budget <= Duration.ZERO) return block()
        val tracker = ActiveBudget(budget)
        withStateLock {
            if (pauseDepth > 0) tracker.runningSince = null
            activeBudgets.add(tracker)
        }
        return try {
            runWithWatchdog(budget, tracker, block)
        } finally {
            withStateLock { activeBudgets.remove(tracker) }
        }
    }

    private suspend fun <T> runWithWatchdog(
        budget: Duration,
        tracker: ActiveBudget,
        block: suspend () -> T,
    ): T = coroutineScope {
        val expired = AtomicInt(0)
        val work = async(start = CoroutineStart.UNDISPATCHED) { block() }
        if (work.isCompleted) return@coroutineScope work.await()
        val watchdog = launch(start = CoroutineStart.UNDISPATCHED) {
            watchBudget(tracker)
            expired.store(1)
            work.cancel(DeadlineExpiredCancellation(budget))
        }
        try {
            work.await()
        } catch (cancelled: CancellationException) {
            if (expired.load() != 0 && currentCoroutineContext().isActive) {
                throw NanoWasmTimeoutException("NanoWasm execution deadline exceeded after $budget")
            }
            throw cancelled
        } finally {
            watchdog.cancel()
        }
    }

    private suspend fun watchBudget(tracker: ActiveBudget) {
        while (true) {
            val (remaining, wakeup) = withStateLock { tracker.snapshotLocked() }
            if (remaining == null) {
                wakeup.await()
                continue
            }
            if (remaining <= Duration.ZERO) return
            withTimeoutOrNull(remaining) { wakeup.await() }
        }
    }

    private inline fun <T> withStateLock(block: () -> T): T {
        while (!stateLock.compareAndSet(0, 1)) {
            // In-memory counters and deferred signals only.
        }
        try {
            return block()
        } finally {
            stateLock.store(0)
        }
    }

    private class DeadlineExpiredCancellation(budget: Duration) :
        CancellationException("NanoWasm execution deadline exceeded after $budget")

    private class ActiveBudget(
        var remaining: Duration,
    ) {
        var runningSince: TimeSource.Monotonic.ValueTimeMark? = TimeSource.Monotonic.markNow()
        var wakeup: CompletableDeferred<Unit> = CompletableDeferred()

        fun pauseLocked() {
            val started = runningSince ?: return
            remaining -= started.elapsedNow()
            runningSince = null
            signalLocked()
        }

        fun resumeLocked() {
            if (runningSince != null) return
            runningSince = TimeSource.Monotonic.markNow()
            signalLocked()
        }

        fun snapshotLocked(): Pair<Duration?, CompletableDeferred<Unit>> {
            val started = runningSince ?: return null to wakeup
            return (remaining - started.elapsedNow()) to wakeup
        }

        private fun signalLocked() {
            val previous = wakeup
            wakeup = CompletableDeferred()
            previous.complete(Unit)
        }
    }
}

internal expect fun createPlatformNanoWasmExtensionTransport(
    wasm: ByteArray,
    limits: NanoWasmLimits,
    httpHandler: NanoWasmHttpHandler?,
    storage: NanoWasmStorage?,
    runtime: NanoWasmRuntime?,
    maxArgumentBytes: Int,
    maxResultBytes: Int,
): NanoWasmExtensionTransport?

suspend fun NanoWasmInstance.callExtension(
    methodId: Int,
    arguments: ByteArray = ByteArray(0),
    maxArgumentBytes: Int = NanoWasmLimits().maxHostCallBytes,
    maxResultBytes: Int = 16 * 1024 * 1024,
): ByteArray {
    require(maxArgumentBytes >= 0) { "maxArgumentBytes must be >= 0" }
    require(maxArgumentBytes == 0 || arguments.size <= maxArgumentBytes) {
        "extension argument payload is too large: ${arguments.size} > $maxArgumentBytes bytes"
    }
    require(maxResultBytes >= 0) { "maxResultBytes must be >= 0" }

    ensureExtensionStarted()
    val memory = memory("memory")
    val prepareArguments = functionI32(ExtensionProtocol.ARGUMENT_PREPARE)
    val argumentWindow = functionI32(ExtensionProtocol.ARGUMENT_WINDOW)
    val argumentCommit = functionI32(ExtensionProtocol.ARGUMENT_COMMIT)
    val start = functionI32(ExtensionProtocol.START)
    val poll = functionI32(ExtensionProtocol.POLL)
    val nextWakeMillis = functionI32(ExtensionProtocol.NEXT_WAKE_MILLIS)
    val cancel = functionI32(ExtensionProtocol.CANCEL)
    val resultLength = functionI32(ExtensionProtocol.RESULT_LENGTH)
    val resultWindow = functionI32(ExtensionProtocol.RESULT_WINDOW)
    val errorLength = functionI32(ExtensionProtocol.ERROR_LENGTH)
    val errorWindow = functionI32(ExtensionProtocol.ERROR_WINDOW)

    writeExtensionArguments(memory, prepareArguments, argumentWindow, argumentCommit, arguments)

    var state = ExtensionProtocol.PENDING
    try {
        currentCoroutineContext().ensureActive()
        state = start.invokeAsync(methodId, 0)
        var elapsedFromLastPoll = TimeSource.Monotonic.markNow()

        while (state == ExtensionProtocol.PENDING) {
            waitForNextWake(nextWakeMillis(0, 0))
            currentCoroutineContext().ensureActive()
            val elapsedMillis = elapsedFromLastPoll.elapsedNow().inWholeMilliseconds
                .coerceIn(0L, Int.MAX_VALUE.toLong())
                .toInt()
            state = poll.invokeAsync(elapsedMillis, 0)
            elapsedFromLastPoll = TimeSource.Monotonic.markNow()
        }

        return decodeExtensionState(state, memory, resultLength, resultWindow, errorLength, errorWindow, maxResultBytes)
    } finally {
        if (state == ExtensionProtocol.PENDING) {
            try {
                withContext(NonCancellable) { cancel.invokeAsync(0, 0) }
            } catch (_: Throwable) {
            }
        }
    }
}

private suspend fun NanoWasmInstance.waitForNextWake(wakeMillis: Int) {
    when {
        wakeMillis == 0 -> yield()
        wakeMillis > 0 -> {
            if (!awaitPendingHttp(wakeMillis.toLong())) {
                delay(wakeMillis.milliseconds)
            }
        }
        else -> {
            if (!awaitPendingHttp(50L)) {
                delay(1.milliseconds)
            }
        }
    }
}

fun NanoWasmInstance.callExtensionSync(
    methodId: Int,
    arguments: ByteArray = ByteArray(0),
    maxArgumentBytes: Int = NanoWasmLimits().maxHostCallBytes,
    maxResultBytes: Int = 16 * 1024 * 1024,
): ByteArray {
    require(maxArgumentBytes >= 0) { "maxArgumentBytes must be >= 0" }
    require(maxArgumentBytes == 0 || arguments.size <= maxArgumentBytes) {
        "extension argument payload is too large: ${arguments.size} > $maxArgumentBytes bytes"
    }
    require(maxResultBytes >= 0) { "maxResultBytes must be >= 0" }

    ensureExtensionStarted()
    val memory = memory("memory")
    val prepareArguments = functionI32(ExtensionProtocol.ARGUMENT_PREPARE)
    val argumentWindow = functionI32(ExtensionProtocol.ARGUMENT_WINDOW)
    val argumentCommit = functionI32(ExtensionProtocol.ARGUMENT_COMMIT)
    val start = functionI32(ExtensionProtocol.START)
    val cancel = functionI32(ExtensionProtocol.CANCEL)
    val resultLength = functionI32(ExtensionProtocol.RESULT_LENGTH)
    val resultWindow = functionI32(ExtensionProtocol.RESULT_WINDOW)
    val errorLength = functionI32(ExtensionProtocol.ERROR_LENGTH)
    val errorWindow = functionI32(ExtensionProtocol.ERROR_WINDOW)

    writeExtensionArguments(memory, prepareArguments, argumentWindow, argumentCommit, arguments)

    val state = start(methodId, 0)
    if (state == ExtensionProtocol.PENDING) {
        cancel(0, 0)
        error("non-suspending extension method $methodId attempted to suspend")
    }
    return decodeExtensionState(state, memory, resultLength, resultWindow, errorLength, errorWindow, maxResultBytes)
}

private fun decodeExtensionState(
    state: Int,
    memory: NanoWasmMemory,
    resultLength: NanoWasmI32Function,
    resultWindow: NanoWasmI32Function,
    errorLength: NanoWasmI32Function,
    errorWindow: NanoWasmI32Function,
    maxResultBytes: Int,
): ByteArray = when (state) {
    ExtensionProtocol.SUCCESS ->
        readExtensionBytes(memory, resultLength, resultWindow, maxResultBytes, "result")
    ExtensionProtocol.FAILURE -> {
        val bytes = readExtensionBytes(memory, errorLength, errorWindow, maxResultBytes, "error")
        throw decodeExtensionFailure(bytes)
    }
    ExtensionProtocol.CANCELLED -> {
        val bytes = readExtensionBytes(memory, errorLength, errorWindow, maxResultBytes, "error")
        val failure = decodeExtensionFailure(bytes)
        throw CancellationException("extension call cancelled: ${failure.message}")
    }
    else -> error("invalid extension call state: $state")
}

private fun writeExtensionArguments(
    memory: NanoWasmMemory,
    prepareArguments: NanoWasmI32Function,
    argumentWindow: NanoWasmI32Function,
    argumentCommit: NanoWasmI32Function,
    arguments: ByteArray,
) {
    check(prepareArguments(arguments.size, 0) == 0) { "extension rejected argument payload" }
    if (arguments.isEmpty()) return
    var offset = 0
    while (offset < arguments.size) {
        val chunk = minOf(ExtensionProtocol.BULK_WINDOW_BYTES, arguments.size - offset)
        val ptr = argumentWindow(chunk, 0)
        check(ptr >= 0) { "extension rejected argument window of $chunk bytes" }
        memory.writeFrom(ptr, arguments, offset, chunk)
        check(argumentCommit(offset, chunk) == 0) { "extension rejected argument commit at $offset ($chunk bytes)" }
        offset += chunk
    }
}

private fun readExtensionBytes(
    memory: NanoWasmMemory,
    lengthFunction: NanoWasmI32Function,
    windowFunction: NanoWasmI32Function,
    maxBytes: Int,
    label: String,
): ByteArray {
    val length = lengthFunction(0, 0)
    if (length == 0) return ByteArray(0)
    require(length in 0..maxBytes) { "invalid extension $label length: $length" }
    val output = ByteArray(length)
    var offset = 0
    while (offset < length) {
        val chunk = minOf(ExtensionProtocol.BULK_WINDOW_BYTES, length - offset)
        val ptr = windowFunction(offset, chunk)
        check(ptr >= 0) { "extension rejected $label window at $offset ($chunk bytes)" }
        memory.readInto(ptr, output, offset, chunk)
        offset += chunk
    }
    return output
}

private fun decodeExtensionFailure(bytes: ByteArray): NanoWasmExtensionException {
    val isNwx = bytes.size >= 4 &&
        bytes[0] == 'N'.code.toByte() && bytes[1] == 'W'.code.toByte() && bytes[2] == 'X'.code.toByte()
    val isWex = bytes.size >= 4 &&
        bytes[0] == 'W'.code.toByte() && bytes[1] == 'E'.code.toByte() && bytes[2] == 'X'.code.toByte()
    if (!isNwx && !isWex) {
        return NanoWasmExtensionException("Throwable", bytes.decodeToString().ifBlank { "unknown extension error" })
    }
    var offset = 4
    fun field(): String {
        if (offset + 4 > bytes.size) return ""
        val length = (bytes[offset].toInt() and 0xff) or
            ((bytes[offset + 1].toInt() and 0xff) shl 8) or
            ((bytes[offset + 2].toInt() and 0xff) shl 16) or
            ((bytes[offset + 3].toInt() and 0xff) shl 24)
        offset += 4
        if (length < 0 || offset + length > bytes.size) return ""
        return bytes.copyOfRange(offset, offset + length).decodeToString().also { offset += length }
    }
    val type = field().ifBlank { "Throwable" }
    val message = field().ifBlank { "extension call failed" }
    val stack = field().takeIf(String::isNotBlank)
    return NanoWasmExtensionException(type, message, stack)
}

private object ExtensionProtocol {
    const val BULK_WINDOW_BYTES = 256 * 1024

    const val ARGUMENT_PREPARE = "__nanowasm_extension_argument_prepare"
    const val ARGUMENT_WINDOW = "__nanowasm_extension_argument_window"
    const val ARGUMENT_COMMIT = "__nanowasm_extension_argument_commit"
    const val START = "__nanowasm_extension_start"
    const val POLL = "__nanowasm_extension_poll"
    const val NEXT_WAKE_MILLIS = "__nanowasm_extension_next_wake_millis"
    const val CANCEL = "__nanowasm_extension_cancel"
    const val RESULT_LENGTH = "__nanowasm_extension_result_length"
    const val RESULT_WINDOW = "__nanowasm_extension_result_window"
    const val ERROR_LENGTH = "__nanowasm_extension_error_length"
    const val ERROR_WINDOW = "__nanowasm_extension_error_window"

    const val MUX_OPEN = "__nanowasm_extension_mux_open"
    const val MUX_ARG_WINDOW = "__nanowasm_extension_mux_arg_window"
    const val MUX_ARG_COMMIT = "__nanowasm_extension_mux_arg_commit"
    const val MUX_START = "__nanowasm_extension_mux_start"
    const val MUX_POLL = "__nanowasm_extension_mux_poll"
    const val MUX_NEXT_WAKE_MILLIS = "__nanowasm_extension_mux_next_wake_millis"
    const val MUX_STATUS = "__nanowasm_extension_mux_status"
    const val MUX_CANCEL = "__nanowasm_extension_mux_cancel"
    const val MUX_PAYLOAD_LENGTH = "__nanowasm_extension_mux_payload_length"
    const val MUX_PAYLOAD_WINDOW = "__nanowasm_extension_mux_payload_window"
    const val MUX_CLOSE = "__nanowasm_extension_mux_close"

    const val PENDING = 0
    const val SUCCESS = 1
    const val FAILURE = 2
    const val CANCELLED = 3
}
