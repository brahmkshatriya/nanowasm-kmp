@file:OptIn(
    ExperimentalWasmInterop::class,
    UnsafeWasmMemoryApi::class,
)

package dev.brahmkshatriya.nanowasm.extension

import kotlinx.coroutines.CancellableContinuation
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CompletableJob
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.Delay
import kotlinx.coroutines.DisposableHandle
import kotlinx.coroutines.InternalCoroutinesApi
import kotlinx.coroutines.Job
import kotlinx.coroutines.Runnable
import kotlin.coroutines.Continuation
import kotlin.coroutines.CoroutineContext
import kotlin.coroutines.EmptyCoroutineContext
import kotlin.coroutines.intrinsics.COROUTINE_SUSPENDED
import kotlin.coroutines.intrinsics.suspendCoroutineUninterceptedOrReturn
import kotlin.coroutines.resume
import kotlin.coroutines.startCoroutine
import kotlin.time.TimeSource
import kotlin.wasm.ExperimentalWasmInterop
import kotlin.wasm.WasmExport
import kotlin.wasm.unsafe.Pointer
import kotlin.wasm.unsafe.UnsafeWasmMemoryApi
import kotlin.wasm.unsafe.withScopedMemoryAllocator

private var registeredExtensionCall: NanoWasmExtensionCall? = null

/**
 * Registers the active [NanoWasmExtensionCall] dispatched by this Wasm instance's shared
 * `__nanowasm_extension_*` ABI exports.
 */
fun registerNanoWasmExtensionCall(call: NanoWasmExtensionCall) {
    registeredExtensionCall = call
}

private fun activeExtensionCall(): NanoWasmExtensionCall =
    registeredExtensionCall ?: error(
        "No NanoWasmExtensionCall registered in guest-runtime; call registerNanoWasmExtensionCall(...) from main()",
    )

@Suppress("unused")
@WasmExport("__nanowasm_extension_argument_prepare")
internal fun nanowasmRuntimeExtensionArgumentPrepare(length: Int, unused: Int): Int =
    activeExtensionCall().prepareArguments(length)

@Suppress("unused")
@WasmExport("__nanowasm_extension_argument_window")
internal fun nanowasmRuntimeExtensionArgumentWindow(chunkLength: Int, unused: Int): Int =
    activeExtensionCall().prepareArgumentWindow(chunkLength)

@WasmExport("__nanowasm_extension_argument_commit")
internal fun nanowasmRuntimeExtensionArgumentCommit(offset: Int, chunkLength: Int): Int =
    activeExtensionCall().commitArgumentWindow(offset, chunkLength)

@Suppress("unused")
@WasmExport("__nanowasm_extension_start")
internal fun nanowasmRuntimeExtensionStart(methodId: Int, unused: Int): Int =
    activeExtensionCall().start(methodId)

@Suppress("unused")
@WasmExport("__nanowasm_extension_poll")
internal fun nanowasmRuntimeExtensionPoll(elapsedMillis: Int, unused: Int): Int =
    activeExtensionCall().poll(elapsedMillis)

@Suppress("unused")
@WasmExport("__nanowasm_extension_next_wake_millis")
internal fun nanowasmRuntimeExtensionNextWakeMillis(unused1: Int, unused2: Int): Int =
    activeExtensionCall().nextWakeMillis()

@Suppress("unused")
@WasmExport("__nanowasm_extension_cancel")
internal fun nanowasmRuntimeExtensionCancel(unused1: Int, unused2: Int): Int =
    activeExtensionCall().cancel()

@Suppress("unused")
@WasmExport("__nanowasm_extension_result_length")
internal fun nanowasmRuntimeExtensionResultLength(unused1: Int, unused2: Int): Int =
    activeExtensionCall().resultLength()

@WasmExport("__nanowasm_extension_result_window")
internal fun nanowasmRuntimeExtensionResultWindow(offset: Int, chunkLength: Int): Int =
    activeExtensionCall().resultWindow(offset, chunkLength)

@Suppress("unused")
@WasmExport("__nanowasm_extension_error_length")
internal fun nanowasmRuntimeExtensionErrorLength(unused1: Int, unused2: Int): Int =
    activeExtensionCall().errorLength()

@WasmExport("__nanowasm_extension_error_window")
internal fun nanowasmRuntimeExtensionErrorWindow(offset: Int, chunkLength: Int): Int =
    activeExtensionCall().errorWindow(offset, chunkLength)

@Suppress("unused")
@WasmExport("__nanowasm_extension_mux_open")
internal fun nanowasmRuntimeExtensionMuxOpen(argLength: Int, unused: Int): Int =
    activeExtensionCall().muxOpen(argLength)

@Suppress("unused")
@WasmExport("__nanowasm_extension_mux_arg_window")
internal fun nanowasmRuntimeExtensionMuxArgWindow(callId: Int, chunkLength: Int): Int =
    activeExtensionCall().muxArgWindow(callId, chunkLength)

@Suppress("unused")
@WasmExport("__nanowasm_extension_mux_arg_commit")
internal fun nanowasmRuntimeExtensionMuxArgCommit(callId: Int, offset: Int): Int =
    activeExtensionCall().muxArgCommit(callId, offset)

@Suppress("unused")
@WasmExport("__nanowasm_extension_mux_start")
internal fun nanowasmRuntimeExtensionMuxStart(callId: Int, methodId: Int): Int =
    activeExtensionCall().muxStart(callId, methodId)

@Suppress("unused")
@WasmExport("__nanowasm_extension_mux_poll")
internal fun nanowasmRuntimeExtensionMuxPoll(elapsedMillis: Int, unused: Int): Int =
    activeExtensionCall().muxPoll(elapsedMillis)

@Suppress("unused")
@WasmExport("__nanowasm_extension_mux_next_wake_millis")
internal fun nanowasmRuntimeExtensionMuxNextWakeMillis(unused1: Int, unused2: Int): Int =
    activeExtensionCall().muxNextWakeMillis()

@Suppress("unused")
@WasmExport("__nanowasm_extension_mux_status")
internal fun nanowasmRuntimeExtensionMuxStatus(callId: Int, unused: Int): Int =
    activeExtensionCall().muxStatus(callId)

@Suppress("unused")
@WasmExport("__nanowasm_extension_mux_cancel")
internal fun nanowasmRuntimeExtensionMuxCancel(callId: Int, unused: Int): Int =
    activeExtensionCall().muxCancel(callId)

@Suppress("unused")
@WasmExport("__nanowasm_extension_mux_payload_length")
internal fun nanowasmRuntimeExtensionMuxPayloadLength(callId: Int, unused: Int): Int =
    activeExtensionCall().muxPayloadLength(callId)

@Suppress("unused")
@WasmExport("__nanowasm_extension_mux_payload_window")
internal fun nanowasmRuntimeExtensionMuxPayloadWindow(callId: Int, offset: Int): Int =
    activeExtensionCall().muxPayloadWindow(callId, offset)

@Suppress("unused")
@WasmExport("__nanowasm_extension_mux_close")
internal fun nanowasmRuntimeExtensionMuxClose(callId: Int, unused: Int): Int =
    activeExtensionCall().muxClose(callId)

/** Guest-side coroutine state machine with cooperative timers and parallel async HTTP wakeups. */
class NanoWasmExtensionCall(
    private val execute: suspend (methodId: Int, arguments: ByteArray) -> NanoWasmExtensionExecution,
) {
    private val dispatcher = ExtensionDispatcher()
    private val transferWindow = PersistentLinearWindow()

    private var state: Int = IDLE
    private var operation: CompletableJob? = null
    private var argumentBytes: ByteArray = ByteArray(0)
    private var argumentWindowPtr: Int = 0
    private var argumentWindowCapacity: Int = 0
    private var resultBytes: ByteArray = ByteArray(0)
    private var errorBytes: ByteArray = ByteArray(0)

    private val muxCalls = linkedMapOf<Int, MuxCall>()
    private var nextMuxCallId: Int = 1

    fun prepareArguments(length: Int): Int {
        if (state == PENDING || length < 0) return -1
        transferWindow.release()
        argumentBytes = ByteArray(length)
        argumentWindowPtr = 0
        argumentWindowCapacity = 0
        return 0
    }

    fun prepareArgumentWindow(chunkLength: Int): Int {
        if (state == PENDING || chunkLength < 0 || chunkLength > argumentBytes.size) return -1
        if (chunkLength == 0) {
            argumentWindowPtr = 0
            argumentWindowCapacity = 0
            return 0
        }
        val ptr = transferWindow.allocate(chunkLength).address.toInt()
        argumentWindowPtr = ptr
        argumentWindowCapacity = chunkLength
        return ptr
    }

    fun commitArgumentWindow(offset: Int, chunkLength: Int): Int {
        if (state == PENDING || offset < 0 || chunkLength < 0) return -1
        if (chunkLength > argumentWindowCapacity || offset > argumentBytes.size - chunkLength) return -1
        if (chunkLength > 0) {
            copyPointerToBytes(Pointer(argumentWindowPtr.toUInt()), argumentBytes, offset, chunkLength)
        }
        return 0
    }

    fun start(methodId: Int): Int {
        if (state == PENDING) return PENDING

        transferWindow.release()
        ParallelHttpWakeups.cancelAll()
        operation?.cancel()
        operation = null
        dispatcher.reset()
        resultBytes = ByteArray(0)
        errorBytes = ByteArray(0)
        state = PENDING
        val arguments = argumentBytes
        argumentBytes = ByteArray(0)

        val job = Job()
        operation = job
        val completion = createCompletion(job)
        suspend {
            applyExecutionResult(execute(methodId, arguments))
        }.startCoroutine(completion)

        drainReadyAndHttp()
        return state
    }

    fun poll(elapsedMillis: Int): Int {
        if (state != PENDING) return state
        ParallelHttpWakeups.drainCompleted()
        dispatcher.advance(elapsedMillis.coerceAtLeast(0))
        drainReadyAndHttp()
        return state
    }

    fun nextWakeMillis(): Int {
        if (state != PENDING) return 0
        if (dispatcher.hasReady()) return 0
        return dispatcher.nextWakeMillis()
    }

    fun cancel(): Int {
        if (state != PENDING) return state
        val active = operation
        operation = null
        resultBytes = ByteArray(0)
        errorBytes = NanoWasmExtensionExecution.cancelled(
            message = "host cancelled extension call",
        ).payload
        state = CANCELLED
        transferWindow.release()
        try {
            ParallelHttpWakeups.cancelAll()
            active?.cancel(CancellationException("host cancelled extension call"))
            dispatcher.runReady()
        } finally {
            ParallelHttpWakeups.cancelAll()
            dispatcher.reset()
            transferWindow.release()
            if (state == PENDING) state = CANCELLED
        }
        return state
    }

    fun resultLength(): Int = if (state == SUCCESS) resultBytes.size else -1

    fun resultWindow(offset: Int, chunkLength: Int): Int {
        if (state != SUCCESS || offset < 0 || chunkLength < 0 || offset > resultBytes.size - chunkLength) return -1
        if (chunkLength == 0) return 0
        val ptr = transferWindow.allocate(chunkLength)
        copyBytesToPointer(resultBytes, offset, ptr, chunkLength)
        return ptr.address.toInt()
    }

    fun errorLength(): Int = if (state == FAILURE || state == CANCELLED) errorBytes.size else 0

    fun errorWindow(offset: Int, chunkLength: Int): Int {
        val hasError = state == FAILURE || state == CANCELLED
        if (!hasError || offset < 0 || chunkLength < 0 || offset > errorBytes.size - chunkLength) return -1
        if (chunkLength == 0) return 0
        val ptr = transferWindow.allocate(chunkLength)
        copyBytesToPointer(errorBytes, offset, ptr, chunkLength)
        return ptr.address.toInt()
    }

    // ---- Multiplexed concurrent RPC ABI ----

    fun muxOpen(argLength: Int): Int {
        if (argLength < 0 || muxCalls.size >= MAX_CONCURRENT_MUX_CALLS) return -1
        val callId = allocateMuxCallId() ?: return -1
        muxCalls[callId] = MuxCall(callId, ByteArray(argLength))
        return callId
    }

    fun muxArgWindow(callId: Int, chunkLength: Int): Int {
        val call = muxCalls[callId] ?: return -1
        if (call.state != STAGED || chunkLength < 0 || chunkLength > call.argumentBytes.size) return -1
        if (chunkLength == 0) {
            call.stagedArgPtr = 0
            call.stagedArgLen = 0
            return 0
        }
        val ptr = transferWindow.allocate(chunkLength).address.toInt()
        call.stagedArgPtr = ptr
        call.stagedArgLen = chunkLength
        return ptr
    }

    fun muxArgCommit(callId: Int, offset: Int): Int {
        val call = muxCalls[callId] ?: return -1
        val chunkLength = call.stagedArgLen
        if (call.state != STAGED || offset < 0 || chunkLength < 0) return -1
        if (offset > call.argumentBytes.size - chunkLength) return -1
        if (chunkLength > 0) {
            copyPointerToBytes(Pointer(call.stagedArgPtr.toUInt()), call.argumentBytes, offset, chunkLength)
        }
        call.stagedArgPtr = 0
        call.stagedArgLen = 0
        return 0
    }

    fun muxStart(callId: Int, methodId: Int): Int {
        val call = muxCalls[callId] ?: return -1
        if (call.state != STAGED) return -1
        call.stagedArgPtr = 0
        call.stagedArgLen = 0
        val arguments = call.argumentBytes
        call.argumentBytes = ByteArray(0)
        call.state = PENDING

        val job = Job()
        call.operation = job
        val completion = createMuxCompletion(call, job)
        suspend {
            applyMuxExecutionResult(call, execute(methodId, arguments))
        }.startCoroutine(completion)

        drainMuxReadyAndHttp()
        return call.state
    }

    fun muxPoll(elapsedMillis: Int): Int {
        ParallelHttpWakeups.drainCompleted()
        dispatcher.advance(elapsedMillis.coerceAtLeast(0))
        drainMuxReadyAndHttp()
        return countCompletedMuxCalls()
    }

    fun muxNextWakeMillis(): Int {
        if (countCompletedMuxCalls() > 0 || dispatcher.hasReady()) return 0
        return dispatcher.nextWakeMillis()
    }

    fun muxStatus(callId: Int): Int = muxCalls[callId]?.state ?: -1

    fun muxCancel(callId: Int): Int {
        val call = muxCalls[callId] ?: return -1
        if (call.state != PENDING) return call.state
        val active = call.operation
        call.operation = null
        call.resultBytes = ByteArray(0)
        call.errorBytes = NanoWasmExtensionExecution.cancelled(
            message = "host cancelled extension call",
        ).payload
        call.state = CANCELLED
        try {
            active?.cancel(CancellationException("host cancelled extension call"))
            drainMuxReadyAndHttp()
        } finally {
            if (call.state == PENDING) call.state = CANCELLED
        }
        return call.state
    }

    fun muxPayloadLength(callId: Int): Int {
        val call = muxCalls[callId] ?: return -1
        return when (call.state) {
            SUCCESS -> call.resultBytes.size
            FAILURE, CANCELLED -> call.errorBytes.size
            else -> -1
        }
    }

    fun muxPayloadWindow(callId: Int, offset: Int): Int {
        val call = muxCalls[callId] ?: return -1
        val payload = when (call.state) {
            SUCCESS -> call.resultBytes
            FAILURE, CANCELLED -> call.errorBytes
            else -> return -1
        }
        if (offset < 0 || offset > payload.size) return -1
        val chunk = minOf(MUX_BULK_WINDOW_BYTES, payload.size - offset)
        if (chunk == 0) return 0
        val ptr = transferWindow.allocate(chunk)
        copyBytesToPointer(payload, offset, ptr, chunk)
        return ptr.address.toInt()
    }

    fun muxClose(callId: Int): Int {
        val call = muxCalls[callId] ?: return -1
        if (call.state == PENDING) muxCancel(callId)
        muxCalls.remove(callId)
        if (muxCalls.isEmpty() && state != PENDING) {
            transferWindow.release()
        }
        return 0
    }

    private fun allocateMuxCallId(): Int? {
        repeat(MAX_CONCURRENT_MUX_CALLS + 4) {
            val candidate = nextMuxCallId
            nextMuxCallId = if (candidate == Int.MAX_VALUE) 1 else candidate + 1
            if (candidate > 0 && candidate !in muxCalls) return candidate
        }
        return null
    }

    private fun countCompletedMuxCalls(): Int {
        var count = 0
        for (call in muxCalls.values) {
            if (call.state == SUCCESS || call.state == FAILURE || call.state == CANCELLED) count++
        }
        return count
    }

    private fun createMuxCompletion(call: MuxCall, job: CompletableJob): Continuation<Unit> =
        object : Continuation<Unit> {
            override val context: CoroutineContext = dispatcher + job

            override fun resumeWith(result: Result<Unit>) {
                if (result.isFailure && call.state == PENDING) {
                    call.errorBytes = NanoWasmExtensionExecution.failure(
                        type = "RuntimeFailure",
                        message = "guest coroutine failed outside the extension adapter",
                    ).payload
                    call.state = FAILURE
                }
                job.complete()
            }
        }

    private fun applyMuxExecutionResult(call: MuxCall, execution: NanoWasmExtensionExecution) {
        if (call.state != PENDING) return
        when (execution.state) {
            SUCCESS -> {
                call.resultBytes = execution.payload
                call.state = SUCCESS
            }
            FAILURE -> {
                call.errorBytes = execution.payload
                call.state = FAILURE
            }
            CANCELLED -> {
                call.errorBytes = execution.payload
                call.state = CANCELLED
            }
            else -> {
                call.errorBytes = NanoWasmExtensionExecution.failure(
                    type = "ProtocolError",
                    message = "invalid extension execution state: ${execution.state}",
                ).payload
                call.state = FAILURE
            }
        }
    }

    private fun drainMuxReadyAndHttp() {
        var remainingBudget = MAX_READY_TASKS_PER_SLICE
        while (remainingBudget > 0) {
            remainingBudget = dispatcher.runReadyBounded(remainingBudget)
            if (remainingBudget <= 0) break
            if (!ParallelHttpWakeups.drainCompleted()) break
        }
    }

    private class MuxCall(
        val id: Int,
        var argumentBytes: ByteArray,
    ) {
        var state: Int = STAGED
        var operation: CompletableJob? = null
        var stagedArgPtr: Int = 0
        var stagedArgLen: Int = 0
        var resultBytes: ByteArray = ByteArray(0)
        var errorBytes: ByteArray = ByteArray(0)
    }

    private fun createCompletion(job: CompletableJob): Continuation<Unit> = object : Continuation<Unit> {
        override val context: CoroutineContext = dispatcher + job

        override fun resumeWith(result: Result<Unit>) {
            if (result.isFailure && state == PENDING) {
                errorBytes = NanoWasmExtensionExecution.failure(
                    type = "RuntimeFailure",
                    message = "guest coroutine failed outside the extension adapter",
                ).payload
                state = FAILURE
            }
            job.complete()
        }
    }

    private fun applyExecutionResult(execution: NanoWasmExtensionExecution) {
        when (execution.state) {
            SUCCESS -> {
                resultBytes = execution.payload
                state = SUCCESS
            }
            FAILURE -> {
                errorBytes = execution.payload
                state = FAILURE
            }
            CANCELLED -> {
                errorBytes = execution.payload
                state = CANCELLED
            }
            else -> {
                errorBytes = NanoWasmExtensionExecution.failure(
                    type = "ProtocolError",
                    message = "invalid extension execution state: ${execution.state}",
                ).payload
                state = FAILURE
            }
        }
    }

    private fun drainReadyAndHttp() {
        while (true) {
            dispatcher.runReady()
            if (state != PENDING) break
            if (!ParallelHttpWakeups.drainCompleted()) break
        }
    }

    private class PersistentLinearWindow {
        private var pointer: Pointer = Pointer(0u)
        private var capacity: Int = 0
        private var releaseContinuation: Continuation<Unit>? = null

        fun allocate(size: Int): Pointer {
            require(size > 0) { "linear transfer window size must be positive: $size" }
            if (releaseContinuation != null && size <= capacity) return pointer
            release()
            var allocated = Pointer(0u)
            val hold: suspend () -> Unit = {
                withScopedMemoryAllocator { allocator ->
                    allocated = allocator.allocate(size)
                    suspendCoroutineUninterceptedOrReturn<Unit> { continuation ->
                        releaseContinuation = continuation
                        COROUTINE_SUSPENDED
                    }
                }
            }
            hold.startCoroutine(NoopContinuation)
            check(releaseContinuation != null && allocated.address != 0u) {
                "failed to retain linear memory window of $size bytes"
            }
            pointer = allocated
            capacity = size
            return allocated
        }

        fun release() {
            val continuation = releaseContinuation ?: return
            releaseContinuation = null
            pointer = Pointer(0u)
            capacity = 0
            continuation.resume(Unit)
        }

        private object NoopContinuation : Continuation<Unit> {
            override val context: CoroutineContext = EmptyCoroutineContext
            override fun resumeWith(result: Result<Unit>) {
                result.getOrThrow()
            }
        }
    }

    @OptIn(InternalCoroutinesApi::class)
    private class ExtensionDispatcher : CoroutineDispatcher(), Delay {
        private val ready = ArrayDeque<Runnable>()
        private val scheduled = mutableListOf<ScheduledTask>()
        private var syntheticTimeMillis = 0L
        private var monotonicOrigin = TimeSource.Monotonic.markNow()

        override fun dispatch(context: CoroutineContext, block: Runnable) {
            ready.addLast(block)
        }

        override fun scheduleResumeAfterDelay(timeMillis: Long, continuation: CancellableContinuation<Unit>) {
            val task = schedule(timeMillis) { continuation.resume(Unit) { _, _, _ -> } }
            continuation.invokeOnCancellation { task.dispose() }
        }

        override fun invokeOnTimeout(timeMillis: Long, block: Runnable, context: CoroutineContext): DisposableHandle =
            schedule(timeMillis) { block.run() }

        fun hasReady(): Boolean = ready.isNotEmpty()

        fun reset() {
            ready.clear()
            scheduled.clear()
            syntheticTimeMillis = 0L
            monotonicOrigin = TimeSource.Monotonic.markNow()
        }

        fun runReady() {
            while (ready.isNotEmpty()) ready.removeFirst().run()
        }

        fun runReadyBounded(maxTasks: Int): Int {
            var remaining = maxTasks
            while (remaining > 0 && ready.isNotEmpty()) {
                ready.removeFirst().run()
                remaining--
            }
            return remaining
        }

        fun advance(elapsedMillis: Int) {
            val safeElapsed = elapsedMillis.coerceAtLeast(0).toLong()
            syntheticTimeMillis = addMillisSaturated(syntheticTimeMillis, safeElapsed)
            val now = currentTimeMillis()
            if (scheduled.isNotEmpty()) {
                val due = scheduled.filter { !it.disposed && it.dueAtMillis <= now }
                scheduled.removeAll { it.disposed || it.dueAtMillis <= now }
                due.forEach { task -> if (!task.disposed) task.action() }
            }
        }

        fun nextWakeMillis(): Int {
            if (ready.isNotEmpty()) return 0
            scheduled.removeAll { it.disposed }
            val dueAt = scheduled.minOfOrNull { it.dueAtMillis } ?: return -1
            val now = currentTimeMillis()
            return (dueAt - now).coerceAtLeast(0L).coerceAtMost(Int.MAX_VALUE.toLong()).toInt()
        }

        private fun currentTimeMillis(): Long {
            val realElapsed = monotonicOrigin.elapsedNow().inWholeMilliseconds.coerceAtLeast(0L)
            return if (realElapsed > syntheticTimeMillis) realElapsed else syntheticTimeMillis
        }

        private fun schedule(delayMillis: Long, action: () -> Unit): ScheduledTask {
            val safeDelay = delayMillis.coerceAtLeast(0L)
            return ScheduledTask(addMillisSaturated(currentTimeMillis(), safeDelay), action).also(scheduled::add)
        }

        private fun addMillisSaturated(base: Long, delta: Long): Long =
            if (delta > Long.MAX_VALUE - base) Long.MAX_VALUE else base + delta
    }

    private class ScheduledTask(val dueAtMillis: Long, val action: () -> Unit) : DisposableHandle {
        var disposed: Boolean = false
            private set
        override fun dispose() {
            disposed = true
        }
    }

    companion object {
        const val PENDING: Int = 0
        const val SUCCESS: Int = 1
        const val FAILURE: Int = 2
        const val CANCELLED: Int = 3
        private const val IDLE: Int = -1
        private const val STAGED: Int = -2
        private const val MAX_CONCURRENT_MUX_CALLS: Int = 64
        private const val MAX_READY_TASKS_PER_SLICE: Int = 32
        private const val MUX_BULK_WINDOW_BYTES: Int = 256 * 1024
    }
}

/** Plain cross-module completion value returned by generated extension adapters. */
class NanoWasmExtensionExecution private constructor(
    val state: Int,
    val payload: ByteArray,
) {
    companion object {
        fun success(bytes: ByteArray): NanoWasmExtensionExecution =
            NanoWasmExtensionExecution(NanoWasmExtensionCall.SUCCESS, bytes)

        fun failure(
            type: String,
            message: String,
            stack: String = "",
        ): NanoWasmExtensionExecution = NanoWasmExtensionExecution(
            NanoWasmExtensionCall.FAILURE,
            encodeFailurePayload(type, message, stack),
        )

        fun cancelled(
            type: String = "CancellationException",
            message: String = "extension call cancelled",
            stack: String = "",
        ): NanoWasmExtensionExecution = NanoWasmExtensionExecution(
            NanoWasmExtensionCall.CANCELLED,
            encodeFailurePayload(type, message, stack),
        )
    }
}

private fun encodeFailurePayload(type: String, message: String, stack: String): ByteArray {
    val fields = listOf(type, message, stack).map(String::encodeToByteArray)
    val output = ByteArray(4 + fields.sumOf { 4 + it.size })
    output[0] = 'N'.code.toByte()
    output[1] = 'W'.code.toByte()
    output[2] = 'X'.code.toByte()
    output[3] = 1
    var offset = 4
    for (field in fields) {
        val size = field.size
        output[offset++] = size.toByte()
        output[offset++] = (size ushr 8).toByte()
        output[offset++] = (size ushr 16).toByte()
        output[offset++] = (size ushr 24).toByte()
        field.copyInto(output, offset)
        offset += size
    }
    return output
}

@OptIn(UnsafeWasmMemoryApi::class)
internal fun copyBytesToPointer(source: ByteArray, sourceOffset: Int, target: Pointer, length: Int) {
    var copied = 0
    val wordLimit = length and 7.inv()
    while (copied < wordLimit) {
        val i = sourceOffset + copied
        val word = (source[i].toLong() and 0xffL) or
            ((source[i + 1].toLong() and 0xffL) shl 8) or
            ((source[i + 2].toLong() and 0xffL) shl 16) or
            ((source[i + 3].toLong() and 0xffL) shl 24) or
            ((source[i + 4].toLong() and 0xffL) shl 32) or
            ((source[i + 5].toLong() and 0xffL) shl 40) or
            ((source[i + 6].toLong() and 0xffL) shl 48) or
            ((source[i + 7].toLong() and 0xffL) shl 56)
        (target + copied).storeLong(word)
        copied += 8
    }
    while (copied < length) {
        (target + copied).storeByte(source[sourceOffset + copied])
        copied++
    }
}

@OptIn(UnsafeWasmMemoryApi::class)
internal fun copyPointerToBytes(source: Pointer, target: ByteArray, targetOffset: Int, length: Int) {
    var copied = 0
    val wordLimit = length and 7.inv()
    while (copied < wordLimit) {
        val word = (source + copied).loadLong()
        val i = targetOffset + copied
        target[i] = word.toByte()
        target[i + 1] = (word ushr 8).toByte()
        target[i + 2] = (word ushr 16).toByte()
        target[i + 3] = (word ushr 24).toByte()
        target[i + 4] = (word ushr 32).toByte()
        target[i + 5] = (word ushr 40).toByte()
        target[i + 6] = (word ushr 48).toByte()
        target[i + 7] = (word ushr 56).toByte()
        copied += 8
    }
    while (copied < length) {
        target[targetOffset + copied] = (source + copied).loadByte()
        copied++
    }
}
