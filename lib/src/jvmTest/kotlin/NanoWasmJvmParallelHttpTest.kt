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

class NanoWasmJvmParallelHttpTest {
    @Test
    fun parallelAsyncHttpExecutesConcurrentlyOverJni() = runBlocking {
        val seen = mutableListOf<String>()
        val transport = createNanoWasmExtensionTransport(
            wasm = buildJniParallelHttpWasm(count = 4),
            limits = NanoWasmLimits(fuel = 0L, maxExecutionMillis = 5_000L),
            services = NanoWasmHostServices(
                http = NanoWasmHttpHandler { req ->
                    synchronized(seen) { seen += req.url }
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
            assertEquals(4, seen.size)
            assertTrue(
                elapsedMs < 450L,
                "Expected 4 x 150ms parallel JNI HTTP calls in <450ms, took ${elapsedMs}ms",
            )
        } finally {
            transport.close()
        }
    }

    @Test
    fun cancelledAsyncJniCallClearsCancelFlagForSubsequentCalls() = runBlocking {
        val entered = CompletableDeferred<Unit>()
        val instance = NanoWasm.load(
            wasm = buildJniBlockingHttpLoopWasm(),
            limits = NanoWasmLimits(fuel = 0L, maxExecutionMillis = 5_000L),
            httpHandler = NanoWasmHttpHandler {
                entered.complete(Unit)
                delay(5_000.milliseconds)
                NanoWasmHttpResponse(statusCode = 200)
            },
        )
        try {
            val first = async { instance.callI32Async("run", 1, 0) }
            entered.await()
            delay(20.milliseconds)
            first.cancel()
            assertFailsWith<CancellationException> { first.await() }

            // Next call on the same instance must succeed instead of trapping with "wasm execution cancelled".
            val recovered = instance.callI32Async("run", 0, 42)
            assertEquals(42, recovered)
        } finally {
            instance.close()
        }
    }

    @Test
    fun multiplexedIdleGapDoesNotJumpGuestClockOnNextCall() = runBlocking {
        val transport = createNanoWasmExtensionTransport(
            wasm = buildJniMuxClockProbeWasm(),
            limits = NanoWasmLimits(fuel = 0L, maxExecutionMillis = 5_000L),
        )
        try {
            val firstBytes = transport.invoke(methodId = 1)
            assertEquals(4, firstBytes.size)

            // Sit idle longer than a short guest timeout window before starting the next call.
            delay(350.milliseconds)

            val secondBytes = transport.invoke(methodId = 1)
            assertEquals(4, secondBytes.size)
            val firstPollElapsedMs = (secondBytes[0].toInt() and 0xff) or
                ((secondBytes[1].toInt() and 0xff) shl 8) or
                ((secondBytes[2].toInt() and 0xff) shl 16) or
                ((secondBytes[3].toInt() and 0xff) shl 24)
            assertTrue(
                firstPollElapsedMs < 150,
                "Idle gap leaked into first mux_poll elapsedMillis=$firstPollElapsedMs (expected <150ms)",
            )
        } finally {
            transport.close()
        }
    }
}

private fun buildJniMuxClockProbeWasm(): ByteArray {
    fun uleb(v: Int): ByteArray {
        val out = mutableListOf<Byte>()
        var c = v
        do {
            var b = c and 0x7f
            c = c ushr 7
            if (c != 0) b = b or 0x80
            out += b.toByte()
        } while (c != 0)
        return out.toByteArray()
    }
    fun sleb(v: Int): ByteArray {
        val out = mutableListOf<Byte>()
        var c = v
        while (true) {
            val b = c and 0x7f
            val n = c shr 7
            val s = (b and 0x40) != 0
            val done = (n == 0 && !s) || (n == -1 && s)
            out += (if (done) b else b or 0x80).toByte()
            c = n
            if (done) return out.toByteArray()
        }
    }
    fun concat(vararg parts: ByteArray): ByteArray {
        val r = ByteArray(parts.sumOf { it.size })
        var o = 0
        for (p in parts) { p.copyInto(r, o); o += p.size }
        return r
    }
    fun vec(items: List<ByteArray>) = concat(uleb(items.size), *items.toTypedArray())
    fun name(s: String) = s.encodeToByteArray().let { concat(uleb(it.size), it) }
    fun sec(id: Int, p: ByteArray) = concat(byteArrayOf(id.toByte()), uleb(p.size), p)
    fun ft(n: Int) = concat(byteArrayOf(0x60), vec(List(n) { byteArrayOf(0x7f) }), vec(listOf(byteArrayOf(0x7f))))
    fun exp(f: String, k: Int, i: Int) = concat(name(f), byteArrayOf(k.toByte()), uleb(i))
    fun i32(v: Int) = concat(byteArrayOf(0x41), sleb(v))
    fun fn(vararg ins: ByteArray) = concat(*ins, byteArrayOf(0x0b)).let { concat(uleb(it.size), it) }

    val typeSec = sec(1, vec(listOf(ft(2))))
    val funcSec = sec(3, vec(List(11) { uleb(0) }))
    val memSec = sec(5, vec(listOf(byteArrayOf(0x00, 0x01))))
    // Global 0: current call state (-1 = idle, 0 = PENDING, 1 = SUCCESS)
    val globalSec = sec(6, vec(listOf(concat(byteArrayOf(0x7f, 0x01), i32(-1), byteArrayOf(0x0b)))))
    val names = listOf(
        "__nanowasm_extension_mux_open",
        "__nanowasm_extension_mux_arg_window",
        "__nanowasm_extension_mux_arg_commit",
        "__nanowasm_extension_mux_start",
        "__nanowasm_extension_mux_poll",
        "__nanowasm_extension_mux_next_wake_millis",
        "__nanowasm_extension_mux_status",
        "__nanowasm_extension_mux_cancel",
        "__nanowasm_extension_mux_payload_length",
        "__nanowasm_extension_mux_payload_window",
        "__nanowasm_extension_mux_close",
    )
    val exportSec = sec(7, vec(listOf(exp("memory", 2, 0)) + names.mapIndexed { i, n -> exp(n, 0, i) }))
    val fnOpen = fn(byteArrayOf(0x00), i32(1))
    val fnArgWin = fn(byteArrayOf(0x00), i32(1024))
    val fnZero = fn(byteArrayOf(0x00), i32(0))
    val fnStart = fn(
        byteArrayOf(0x00),
        i32(0), byteArrayOf(0x24, 0x00), // global 0 = PENDING
        i32(0),
    )
    val fnPoll = fn(
        byteArrayOf(0x00),
        i32(512), byteArrayOf(0x20, 0x00, 0x36, 0x02, 0x00), // mem[512] = elapsedMillis
        i32(1), byteArrayOf(0x24, 0x00), // global 0 = SUCCESS
        i32(1),
    )
    val fnNextWake = fn(
        byteArrayOf(0x00),
        byteArrayOf(0x23, 0x00), i32(0), byteArrayOf(0x46), // state == PENDING?
        byteArrayOf(0x04, 0x7f), i32(10), byteArrayOf(0x05), i32(-1), byteArrayOf(0x0b),
    )
    val fnStatus = fn(byteArrayOf(0x00), byteArrayOf(0x23, 0x00))
    val fnCancel = fn(
        byteArrayOf(0x00),
        i32(3), byteArrayOf(0x24, 0x00),
        i32(3),
    )
    val fnPayloadLen = fn(byteArrayOf(0x00), i32(4))
    val fnPayloadWin = fn(byteArrayOf(0x00), i32(512))
    val fnClose = fn(
        byteArrayOf(0x00),
        i32(-1), byteArrayOf(0x24, 0x00),
        i32(0),
    )
    val codeSec = sec(
        10,
        vec(
            listOf(
                fnOpen, fnArgWin, fnZero, fnStart, fnPoll, fnNextWake,
                fnStatus, fnCancel, fnPayloadLen, fnPayloadWin, fnClose,
            ),
        ),
    )
    return concat(
        byteArrayOf(0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00),
        typeSec, funcSec, memSec, globalSec, exportSec, codeSec,
    )
}

private fun buildJniBlockingHttpLoopWasm(): ByteArray {
    // Module exporting run(doHttp: i32, arg: i32) -> i32:
    // if doHttp != 0, calls sync ktor_wasi.http_execute (which blocks inside C while awaiting HTTP),
    // else returns arg directly.
    fun uleb(v: Int): ByteArray {
        val out = mutableListOf<Byte>()
        var c = v
        do {
            var b = c and 0x7f
            c = c ushr 7
            if (c != 0) b = b or 0x80
            out += b.toByte()
        } while (c != 0)
        return out.toByteArray()
    }
    fun sleb(v: Int): ByteArray {
        val out = mutableListOf<Byte>()
        var c = v
        while (true) {
            val b = c and 0x7f
            val n = c shr 7
            val s = (b and 0x40) != 0
            val done = (n == 0 && !s) || (n == -1 && s)
            out += (if (done) b else b or 0x80).toByte()
            c = n
            if (done) return out.toByteArray()
        }
    }
    fun concat(vararg parts: ByteArray): ByteArray {
        val r = ByteArray(parts.sumOf { it.size })
        var o = 0
        for (p in parts) { p.copyInto(r, o); o += p.size }
        return r
    }
    fun vec(items: List<ByteArray>) = concat(uleb(items.size), *items.toTypedArray())
    fun name(s: String) = s.encodeToByteArray().let { concat(uleb(it.size), it) }
    fun sec(id: Int, p: ByteArray) = concat(byteArrayOf(id.toByte()), uleb(p.size), p)
    fun ft(n: Int) = concat(byteArrayOf(0x60), vec(List(n) { byteArrayOf(0x7f) }), vec(listOf(byteArrayOf(0x7f))))
    fun imp(m: String, f: String, t: Int) = concat(name(m), name(f), byteArrayOf(0x00), uleb(t))
    fun exp(f: String, k: Int, i: Int) = concat(name(f), byteArrayOf(k.toByte()), uleb(i))
    fun i32(v: Int) = concat(byteArrayOf(0x41), sleb(v))
    fun fn(vararg ins: ByteArray) = concat(*ins, byteArrayOf(0x0b)).let { concat(uleb(it.size), it) }

    val meta = "GET\u0000https://cancel-recover.test/\u0000".encodeToByteArray()
    val typeSec = sec(1, vec(listOf(ft(2), ft(3), ft(1))))
    val importSec = sec(
        2,
        vec(
            listOf(
                imp("ktor_wasi", "request_create", 0),
                imp("ktor_wasi", "request_metadata_copy", 1),
                imp("ktor_wasi", "request_execute", 2),
                imp("ktor_wasi", "request_close", 2),
            ),
        ),
    )
    val funcSec = sec(3, vec(listOf(uleb(0))))
    val memSec = sec(5, vec(listOf(byteArrayOf(0x00, 0x01))))
    val exportSec = sec(7, vec(listOf(exp("memory", 2, 0), exp("run", 0, 4))))
    val fnRun = fn(
        byteArrayOf(0x01, 0x01, 0x7f), // 1 local i32 (slot)
        byteArrayOf(0x20, 0x00, 0x04, 0x40), // if (local.get 0)
        i32(meta.size), i32(0), byteArrayOf(0x10, 0x00, 0x21, 0x02), // slot = request_create(meta.size, 0)
        byteArrayOf(0x20, 0x02), i32(0), i32(meta.size), byteArrayOf(0x10, 0x01, 0x1a), // request_metadata_copy
        byteArrayOf(0x20, 0x02, 0x10, 0x02, 0x1a), // request_execute(slot) -> blocks inside C
        byteArrayOf(0x20, 0x02, 0x10, 0x03, 0x1a), // request_close(slot)
        byteArrayOf(0x0b), // end if
        byteArrayOf(0x20, 0x01), // return local.get 1
    )
    val codeSec = sec(10, vec(listOf(fnRun)))
    val dataSec = sec(11, vec(listOf(concat(byteArrayOf(0x00), i32(0), byteArrayOf(0x0b), uleb(meta.size), meta))))
    return concat(byteArrayOf(0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00), typeSec, importSec, funcSec, memSec, exportSec, codeSec, dataSec)
}

private fun buildJniParallelHttpWasm(count: Int): ByteArray {
    fun uleb(v: Int): ByteArray {
        val out = mutableListOf<Byte>()
        var c = v
        do {
            var b = c and 0x7f
            c = c ushr 7
            if (c != 0) b = b or 0x80
            out += b.toByte()
        } while (c != 0)
        return out.toByteArray()
    }
    fun sleb(v: Int): ByteArray {
        val out = mutableListOf<Byte>()
        var c = v
        while (true) {
            val b = c and 0x7f
            val n = c shr 7
            val s = (b and 0x40) != 0
            val done = (n == 0 && !s) || (n == -1 && s)
            out += (if (done) b else b or 0x80).toByte()
            c = n
            if (done) return out.toByteArray()
        }
    }
    fun concat(vararg parts: ByteArray): ByteArray {
        val r = ByteArray(parts.sumOf { it.size })
        var o = 0
        for (p in parts) { p.copyInto(r, o); o += p.size }
        return r
    }
    fun vec(items: List<ByteArray>) = concat(uleb(items.size), *items.toTypedArray())
    fun name(s: String) = s.encodeToByteArray().let { concat(uleb(it.size), it) }
    fun sec(id: Int, p: ByteArray) = concat(byteArrayOf(id.toByte()), uleb(p.size), p)
    fun ft(n: Int) = concat(byteArrayOf(0x60), vec(List(n) { byteArrayOf(0x7f) }), vec(listOf(byteArrayOf(0x7f))))
    fun imp(m: String, f: String, t: Int) = concat(name(m), name(f), byteArrayOf(0x00), uleb(t))
    fun exp(f: String, k: Int, i: Int) = concat(name(f), byteArrayOf(k.toByte()), uleb(i))
    fun i32(v: Int) = concat(byteArrayOf(0x41), sleb(v))
    fun fn(vararg ins: ByteArray) = concat(*ins, byteArrayOf(0x0b)).let { concat(uleb(it.size), it) }

    val meta = "GET\u0000https://jni-parallel.test/item\u0000".encodeToByteArray()
    val typeSec = sec(1, vec(listOf(ft(2), ft(3), ft(1))))
    val importSec = sec(
        2,
        vec(
            listOf(
                imp("ktor_wasi", "request_create", 0),
                imp("ktor_wasi", "request_metadata_copy", 1),
                imp("ktor_wasi", "request_start", 2),
                imp("ktor_wasi", "request_poll_any", 2),
                imp("ktor_wasi", "request_close", 2),
            ),
        ),
    )
    val funcSec = sec(3, vec(List(11) { uleb(0) }))
    val memSec = sec(5, vec(listOf(byteArrayOf(0x00, 0x01))))
    val globalSec = sec(6, vec(listOf(concat(byteArrayOf(0x7f, 0x01), i32(0), byteArrayOf(0x0b)))))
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
    val exportSec = sec(7, vec(listOf(exp("memory", 2, 0)) + names.mapIndexed { i, n -> exp(n, 0, 5 + i) }))
    val fnZero = fn(byteArrayOf(0x00), i32(0))
    val fnWin = fn(byteArrayOf(0x00), i32(1024))
    val fnStart = fn(
        byteArrayOf(0x01, 0x02, 0x7f),
        i32(0), byteArrayOf(0x24, 0x00),
        i32(0), byteArrayOf(0x21, 0x02),
        byteArrayOf(0x03, 0x40),
        i32(meta.size), i32(0), byteArrayOf(0x10, 0x00, 0x21, 0x03),
        byteArrayOf(0x20, 0x03), i32(0), i32(meta.size), byteArrayOf(0x10, 0x01, 0x1a),
        byteArrayOf(0x20, 0x03, 0x10, 0x02, 0x1a),
        byteArrayOf(0x20, 0x02), i32(1), byteArrayOf(0x6a, 0x22, 0x02),
        i32(count), byteArrayOf(0x48, 0x0d, 0x00, 0x0b),
        i32(0),
    )
    val fnPoll = fn(
        byteArrayOf(0x01, 0x01, 0x7f),
        byteArrayOf(0x02, 0x40, 0x03, 0x40),
        i32(256), byteArrayOf(0x10, 0x03, 0x22, 0x02),
        i32(0), byteArrayOf(0x4c, 0x0d, 0x01),
        byteArrayOf(0x20, 0x02, 0x10, 0x04, 0x1a),
        byteArrayOf(0x23, 0x00), i32(1), byteArrayOf(0x6a, 0x24, 0x00),
        byteArrayOf(0x0c, 0x00, 0x0b, 0x0b),
        byteArrayOf(0x23, 0x00), i32(count), byteArrayOf(0x4e),
        byteArrayOf(0x04, 0x40),
        i32(512), i32('0'.code), byteArrayOf(0x23, 0x00, 0x6a, 0x3a, 0x00, 0x00),
        i32(1), byteArrayOf(0x0f, 0x0b),
        i32(0),
    )
    val fnWake = fn(byteArrayOf(0x00), i32(-1))
    val fnResLen = fn(byteArrayOf(0x00), i32(1))
    val fnResWin = fn(byteArrayOf(0x00), i32(512))
    val codeSec = sec(10, vec(listOf(fnZero, fnWin, fnZero, fnStart, fnPoll, fnWake, fnZero, fnResLen, fnResWin, fnZero, fnZero)))
    val dataSec = sec(11, vec(listOf(concat(byteArrayOf(0x00), i32(0), byteArrayOf(0x0b), uleb(meta.size), meta))))
    return concat(byteArrayOf(0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00), typeSec, importSec, funcSec, memSec, globalSec, exportSec, codeSec, dataSec)
}
