package dev.brahmkshatriya.nanowasm

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.async
import kotlinx.coroutines.delay
import kotlinx.coroutines.runBlocking
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue
import kotlin.time.Duration.Companion.milliseconds
import kotlin.time.TimeSource

class NanoWasmExecutionDeadlineTest {
    @Test
    fun pauseableDeadlineExpiresWhenUnpaused() = runBlocking {
        val deadline = PauseableExecutionDeadline()
        assertFailsWith<NanoWasmTimeoutException> {
            deadline.withDeadline(80.milliseconds) { delay(400.milliseconds) }
        }
        Unit
    }

    @Test
    fun pauseableDeadlineExtendsBudgetWhilePaused() = runBlocking {
        val transitions = mutableListOf<Boolean>()
        val deadline = PauseableExecutionDeadline { paused -> transitions += paused }
        val result = deadline.withDeadline(120.milliseconds) {
            delay(30.milliseconds)
            deadline.pause().use { delay(260.milliseconds) }
            delay(20.milliseconds)
            "ok"
        }
        assertEquals("ok", result)
        assertEquals(listOf(true, false), transitions)
    }

    @Test
    fun nestedPausesStayPausedUntilLastHandleClosesAndCloseIsIdempotent() = runBlocking {
        val transitions = mutableListOf<Boolean>()
        val deadline = PauseableExecutionDeadline { paused -> transitions += paused }
        val result = deadline.withDeadline(100.milliseconds) {
            val first = deadline.pause()
            val second = deadline.pause()
            delay(130.milliseconds)
            first.close()
            first.close()
            delay(130.milliseconds)
            second.close()
            second.close()
            "done"
        }
        assertEquals("done", result)
        assertEquals(listOf(true, false), transitions)
    }

    @Test
    fun callerCancellationPropagatesAsCancellationNotTimeout() = runBlocking {
        val deadline = PauseableExecutionDeadline()
        val entered = CompletableDeferred<Unit>()
        val job = async {
            deadline.withDeadline(500.milliseconds) {
                deadline.pause().use {
                    entered.complete(Unit)
                    delay(5_000.milliseconds)
                }
            }
        }
        entered.await()
        job.cancel()
        assertFailsWith<CancellationException> { job.await() }
        Unit
    }

    @Test
    fun nativeAsyncCallSurvivesLongerPausedHostCallbackAndContinuesExecutingWasm() = runBlocking {
        lateinit var instance: NanoWasmInstance
        instance = NanoWasm.load(
            wasm = buildHttpLoopWasm(),
            limits = NanoWasmLimits(fuel = 0L, maxExecutionMillis = 120L),
            httpHandler = NanoWasmHttpHandler {
                instance.setExecutionDeadlinePaused(true)
                try {
                    delay(320.milliseconds)
                } finally {
                    instance.setExecutionDeadlinePaused(false)
                }
                NanoWasmHttpResponse(statusCode = 200)
            },
        )
        try {
            val result = instance.callI32Async("run", 10_000, 7)
            assertEquals(10_007, result)
        } finally {
            instance.close()
        }
    }

    @Test
    fun nativeAsyncCallStillTimesOutWhenHostCallbackIsNotPaused() = runBlocking {
        val instance = NanoWasm.load(
            wasm = buildHttpLoopWasm(),
            limits = NanoWasmLimits(fuel = 0L, maxExecutionMillis = 100L),
            httpHandler = NanoWasmHttpHandler {
                delay(320.milliseconds)
                NanoWasmHttpResponse(statusCode = 200)
            },
        )
        try {
            val error = assertFailsWith<IllegalStateException> {
                instance.callI32Async("run", 10, 0)
            }
            assertTrue(
                error.message?.contains("deadline", ignoreCase = true) == true,
                "Expected deadline error, got: ${error.message}",
            )
        } finally {
            instance.close()
        }
    }

    @Test
    fun parallelAsyncHttpRequestsExecuteConcurrentlyOnNativeHost() = runBlocking {
        val started = mutableListOf<String>()
        val transport = createNanoWasmExtensionTransport(
            wasm = buildParallelHttpWasm(count = 4),
            limits = NanoWasmLimits(fuel = 0L, maxExecutionMillis = 5_000L),
            services = NanoWasmHostServices(
                http = NanoWasmHttpHandler { req ->
                    started += req.url
                    delay(150.milliseconds)
                    NanoWasmHttpResponse(statusCode = 200, body = "ok".encodeToByteArray())
                },
            ),
        )
        try {
            val mark = TimeSource.Monotonic.markNow()
            val out = transport.invoke(methodId = 1)
            val elapsedMs = mark.elapsedNow().inWholeMilliseconds
            assertEquals("4", out.decodeToString())
            assertEquals(4, started.size)
            assertTrue(
                elapsedMs < 450L,
                "Expected 4 x 150ms parallel HTTP requests to finish in <450ms, took ${elapsedMs}ms",
            )
        } finally {
            transport.close()
        }
    }
}

private fun uleb(value: Int): ByteArray {
    val out = mutableListOf<Byte>()
    var current = value
    do {
        var b = current and 0x7f
        current = current ushr 7
        if (current != 0) b = b or 0x80
        out += b.toByte()
    } while (current != 0)
    return out.toByteArray()
}

private fun sleb(value: Int): ByteArray {
    val out = mutableListOf<Byte>()
    var current = value
    while (true) {
        val b = current and 0x7f
        val next = current shr 7
        val signBit = (b and 0x40) != 0
        val done = (next == 0 && !signBit) || (next == -1 && signBit)
        out += (if (done) b else b or 0x80).toByte()
        current = next
        if (done) return out.toByteArray()
    }
}

private fun concat(vararg parts: ByteArray): ByteArray {
    val result = ByteArray(parts.sumOf { it.size })
    var offset = 0
    for (part in parts) {
        part.copyInto(result, offset)
        offset += part.size
    }
    return result
}

private fun vec(items: List<ByteArray>): ByteArray = concat(uleb(items.size), *items.toTypedArray())
private fun wasmName(text: String): ByteArray = text.encodeToByteArray().let { concat(uleb(it.size), it) }
private fun section(id: Int, payload: ByteArray): ByteArray = concat(byteArrayOf(id.toByte()), uleb(payload.size), payload)
private fun funcType(params: Int): ByteArray = concat(byteArrayOf(0x60), vec(List(params) { byteArrayOf(0x7f) }), vec(listOf(byteArrayOf(0x7f))))
private fun importFunc(mod: String, field: String, typeIdx: Int): ByteArray = concat(wasmName(mod), wasmName(field), byteArrayOf(0x00), uleb(typeIdx))
private fun exportItem(field: String, kind: Int, index: Int): ByteArray = concat(wasmName(field), byteArrayOf(kind.toByte()), uleb(index))
private fun i32Const(v: Int): ByteArray = concat(byteArrayOf(0x41), sleb(v))
private fun body(vararg instructions: ByteArray): ByteArray = concat(*instructions, byteArrayOf(0x0b)).let { concat(uleb(it.size), it) }

private fun buildHttpLoopWasm(): ByteArray {
    val metadata = "GET\u0000https://example.invalid\u0000".encodeToByteArray()
    val typeSec = section(1, vec(listOf(funcType(2), funcType(3), funcType(1))))
    val importSec = section(
        2,
        vec(
            listOf(
                importFunc("ktor_wasi", "request_create", 0),
                importFunc("ktor_wasi", "request_metadata_copy", 1),
                importFunc("ktor_wasi", "request_execute", 2),
                importFunc("ktor_wasi", "request_close", 2),
            ),
        ),
    )
    val funcSec = section(3, vec(listOf(uleb(0))))
    val memSec = section(5, vec(listOf(byteArrayOf(0x00, 0x01))))
    val exportSec = section(7, vec(listOf(exportItem("memory", 2, 0), exportItem("run", 0, 4))))
    val bodyBytes = concat(
        byteArrayOf(0x01, 0x02, 0x7f),
        i32Const(metadata.size), i32Const(0), byteArrayOf(0x10, 0x00, 0x21, 0x02),
        byteArrayOf(0x20, 0x02), i32Const(0), i32Const(metadata.size), byteArrayOf(0x10, 0x01, 0x1a),
        byteArrayOf(0x20, 0x02, 0x10, 0x02, 0x1a),
        byteArrayOf(0x20, 0x02, 0x10, 0x03, 0x1a),
        i32Const(0), byteArrayOf(0x21, 0x03),
        byteArrayOf(0x03, 0x40),
        byteArrayOf(0x20, 0x03), i32Const(1), byteArrayOf(0x6a, 0x22, 0x03, 0x20, 0x00, 0x48, 0x0d, 0x00, 0x0b),
        byteArrayOf(0x20, 0x03, 0x20, 0x01, 0x6a, 0x0b),
    )
    val codeSec = section(10, vec(listOf(concat(uleb(bodyBytes.size), bodyBytes))))
    val dataSec = section(11, vec(listOf(concat(byteArrayOf(0x00), i32Const(0), byteArrayOf(0x0b), uleb(metadata.size), metadata))))
    return concat(byteArrayOf(0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00), typeSec, importSec, funcSec, memSec, exportSec, codeSec, dataSec)
}

/** Minimal extension-protocol module firing [count] concurrent `request_start` HTTP calls and draining with `request_poll_any`. */
private fun buildParallelHttpWasm(count: Int): ByteArray {
    val meta = "GET\u0000https://parallel.test/item\u0000".encodeToByteArray()
    val typeSec = section(1, vec(listOf(funcType(2), funcType(3), funcType(1))))
    val importSec = section(
        2,
        vec(
            listOf(
                importFunc("ktor_wasi", "request_create", 0),
                importFunc("ktor_wasi", "request_metadata_copy", 1),
                importFunc("ktor_wasi", "request_start", 2),
                importFunc("ktor_wasi", "request_poll_any", 2),
                importFunc("ktor_wasi", "request_close", 2),
            ),
        ),
    )
    val baseIdx = 5
    val funcSec = section(3, vec(List(11) { uleb(0) }))
    val memSec = section(5, vec(listOf(byteArrayOf(0x00, 0x01))))
    // Global 0 = completed count
    val globalSec = section(6, vec(listOf(concat(byteArrayOf(0x7f, 0x01), i32Const(0), byteArrayOf(0x0b)))))
    val names = listOf(
        "__nanowasm_extension_argument_prepare",
        "__nanowasm_extension_argument_window",
        "__nanowasm_extension_argument_commit",
        "__nanowasm_extension_start",
        "__nanowasm_extension_poll",
        "__nanowasm_extension_next_wake_millis",
        "__nanowasm_extension_cancel",
        "__nanowasm_extension_result_length",
        "__nanowasm_extension_result_window",
        "__nanowasm_extension_error_length",
        "__nanowasm_extension_error_window",
    )
    val exports = listOf(exportItem("memory", 2, 0)) + names.mapIndexed { i, n -> exportItem(n, 0, baseIdx + i) }
    val exportSec = section(7, vec(exports))

    val fnZero = body(byteArrayOf(0x00), i32Const(0))
    val fnArgWin = body(byteArrayOf(0x00), i32Const(1024))
    // start: reset global 0; loop i=0..count-1: create, copy meta, start; return PENDING(0)
    val fnStart = body(
        byteArrayOf(0x01, 0x02, 0x7f), // local 2=i, local 3=handle
        i32Const(0), byteArrayOf(0x24, 0x00), // global 0 = 0
        i32Const(0), byteArrayOf(0x21, 0x02), // i = 0
        byteArrayOf(0x03, 0x40),
        i32Const(meta.size), i32Const(0), byteArrayOf(0x10, 0x00, 0x21, 0x03),
        byteArrayOf(0x20, 0x03), i32Const(0), i32Const(meta.size), byteArrayOf(0x10, 0x01, 0x1a),
        byteArrayOf(0x20, 0x03, 0x10, 0x02, 0x1a),
        byteArrayOf(0x20, 0x02), i32Const(1), byteArrayOf(0x6a, 0x22, 0x02),
        i32Const(count), byteArrayOf(0x48, 0x0d, 0x00, 0x0b),
        i32Const(0), // PENDING
    )
    // poll: loop { h = request_poll_any(256); if (h <= 0) break; request_close(h); global0++; }; if (global0 >= count) { mem[512] = '0'+global0; return SUCCESS(1); } return PENDING(0)
    val fnPoll = body(
        byteArrayOf(0x01, 0x01, 0x7f), // local 2 = h
        byteArrayOf(0x02, 0x40, 0x03, 0x40),
        i32Const(256), byteArrayOf(0x10, 0x03, 0x22, 0x02),
        i32Const(0), byteArrayOf(0x4c, 0x0d, 0x01), // if h <= 0 br block
        byteArrayOf(0x20, 0x02, 0x10, 0x04, 0x1a), // request_close(h)
        byteArrayOf(0x23, 0x00), i32Const(1), byteArrayOf(0x6a, 0x24, 0x00),
        byteArrayOf(0x0c, 0x00, 0x0b, 0x0b),
        byteArrayOf(0x23, 0x00), i32Const(count), byteArrayOf(0x4e),
        byteArrayOf(0x04, 0x40),
        i32Const(512), i32Const('0'.code), byteArrayOf(0x23, 0x00, 0x6a, 0x3a, 0x00, 0x00),
        i32Const(1), byteArrayOf(0x0f, 0x0b),
        i32Const(0),
    )
    val fnNextWake = body(byteArrayOf(0x00), i32Const(-1))
    val fnResLen = body(byteArrayOf(0x00), i32Const(1))
    val fnResWin = body(byteArrayOf(0x00), i32Const(512))
    val codeSec = section(
        10,
        vec(listOf(fnZero, fnArgWin, fnZero, fnStart, fnPoll, fnNextWake, fnZero, fnResLen, fnResWin, fnZero, fnZero)),
    )
    val dataSec = section(11, vec(listOf(concat(byteArrayOf(0x00), i32Const(0), byteArrayOf(0x0b), uleb(meta.size), meta))))
    return concat(byteArrayOf(0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00), typeSec, importSec, funcSec, memSec, globalSec, exportSec, codeSec, dataSec)
}
