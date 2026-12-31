package dev.brahmkshatriya.nanowasm.worker

import dev.brahmkshatriya.nanowasm.NanoWasmExtensionException
import dev.brahmkshatriya.nanowasm.NanoWasmExtensionTransport
import dev.brahmkshatriya.nanowasm.NanoWasmHostServices
import dev.brahmkshatriya.nanowasm.NanoWasmHttpHandler
import dev.brahmkshatriya.nanowasm.NanoWasmHttpResponse
import dev.brahmkshatriya.nanowasm.NanoWasmLimits
import dev.brahmkshatriya.nanowasm.NanoWasmLoadedExtension
import dev.brahmkshatriya.nanowasm.NanoWasmRuntime
import dev.brahmkshatriya.nanowasm.NanoWasmRuntimeModule
import dev.brahmkshatriya.nanowasm.NanoWasmTimeoutException
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue
import kotlin.time.Duration.Companion.milliseconds
import kotlin.time.TimeSource
import kotlinx.coroutines.delay
import kotlinx.coroutines.runBlocking

private class RawTestProxy(
    val transport: NanoWasmExtensionTransport,
)

class NanoWasmProcessWorkerTest {
    @Test
    fun standaloneWorkerHandlesEchoHttpParallelHttpAndStructuredErrors() = runBlocking {
        val seenUrls = mutableListOf<String>()
        val pool = NanoWasmProcessWorkerPool(
            NanoWasmWorkerConfig(
                processNamePrefix = "test-ext-",
                useZygote = false,
                fallbackInProcess = false,
            ),
        )
        assertTrue(pool.isProcessIsolationSupported)
        try {
            val loaded = pool.loadExtension(
                wasm = buildExtensionProtocolWasm(useHelperImport = false),
                extensionId = "demo.standalone",
                extensionName = "Standalone Demo",
                services = NanoWasmHostServices(
                    http = NanoWasmHttpHandler { request ->
                        seenUrls += "${request.method} ${request.url}"
                        if (request.url.contains("parallel")) delay(150.milliseconds)
                        NanoWasmHttpResponse(statusCode = 200, body = "pong-from-host".encodeToByteArray())
                    },
                ),
                limits = NanoWasmLimits(maxExecutionMillis = 10_000L, fuel = 0L),
                proxyFactory = ::RawTestProxy,
            )
            try {
                val payload = "hello isolated worker".encodeToByteArray()
                val echoed = loaded.api.transport.invoke(methodId = 1, arguments = payload)
                assertContentEquals(payload, echoed)

                val httpResult = loaded.api.transport.invoke(methodId = 2)
                assertEquals("pong-from-host", httpResult.decodeToString())
                assertEquals(listOf("GET https://worker.test/ping"), seenUrls)

                val mark = TimeSource.Monotonic.markNow()
                val parallelResult = loaded.api.transport.invoke(methodId = 4)
                val elapsedMs = mark.elapsedNow().inWholeMilliseconds
                assertEquals("4", parallelResult.decodeToString())
                assertTrue(
                    elapsedMs < 450L,
                    "Expected 4 x 150ms parallel worker HTTP calls in <450ms, took ${elapsedMs}ms",
                )

                val err = assertFailsWith<NanoWasmExtensionException> {
                    loaded.api.transport.invoke(methodId = 3)
                }
                assertEquals("TestGuestError", err.remoteType)
                assertEquals("boom from worker", err.message)
            } finally {
                loaded.shutdown()
            }
        } finally {
            pool.close()
        }
    }

    @Test
    fun runtimeWithZygoteSpawnsMultipleIsolatedWorkers() = runBlocking {
        val helperRuntime = NanoWasmRuntime(
            modules = listOf(NanoWasmRuntimeModule(name = "helper", wasm = buildHelperRuntimeWasm())),
        )
        val extWasm = buildExtensionProtocolWasm(useHelperImport = true, includeHttpImports = false)
        val pool = NanoWasmProcessWorkerPool(
            NanoWasmWorkerConfig(
                processNamePrefix = "zyg-",
                zygoteProcessName = "zyg-master",
                useZygote = true,
                fallbackInProcess = false,
            ),
        )
        try {
            val first = pool.loadExtension(
                wasm = extWasm,
                extensionId = "demo.one",
                extensionName = "First",
                runtime = helperRuntime,
                limits = NanoWasmLimits(maxExecutionMillis = 10_000L, fuel = 0L),
                proxyFactory = ::RawTestProxy,
            )
            val second = pool.loadExtension(
                wasm = extWasm,
                extensionId = "demo.two",
                extensionName = "Second",
                runtime = helperRuntime,
                limits = NanoWasmLimits(maxExecutionMillis = 10_000L, fuel = 0L),
                proxyFactory = ::RawTestProxy,
            )
            try {
                val r1 = first.api.transport.invoke(methodId = 1, arguments = byteArrayOf(21, 9))
                val r2 = second.api.transport.invoke(methodId = 1, arguments = byteArrayOf(15, 7))
                assertContentEquals(byteArrayOf(42, 9), r1)
                assertContentEquals(byteArrayOf(30, 7), r2)
            } finally {
                first.shutdown()
                second.shutdown()
            }
        } finally {
            pool.close()
        }
    }

    @Test
    fun executionDeadlinePauseWorksAcrossWorkerIpc() = runBlocking {
        val pool = NanoWasmProcessWorkerPool(
            NanoWasmWorkerConfig(useZygote = false, fallbackInProcess = false),
        )
        var loadedRef: NanoWasmLoadedExtension<RawTestProxy>? = null
        var shouldPause = true
        val http = NanoWasmHttpHandler {
            delayWithOptionalPause(
                pause = shouldPause,
                pauseAction = { loadedRef?.pauseExecutionDeadline() },
            )
            NanoWasmHttpResponse(statusCode = 200, body = "ok".encodeToByteArray())
        }
        try {
            val loaded = pool.loadExtension(
                wasm = buildExtensionProtocolWasm(useHelperImport = false),
                extensionId = "demo.deadline",
                extensionName = "Deadline",
                services = NanoWasmHostServices(http = http),
                limits = NanoWasmLimits(maxExecutionMillis = 200L, fuel = 0L),
                proxyFactory = ::RawTestProxy,
            )
            loadedRef = loaded
            try {
                val ok = loaded.api.transport.invoke(methodId = 2)
                assertEquals("ok", ok.decodeToString())

                shouldPause = false
                val failure = assertFailsWith<Throwable> {
                    loaded.api.transport.invoke(methodId = 2)
                }
                assertDeadlineFailure(failure)
            } finally {
                loaded.shutdown()
            }
        } finally {
            pool.close()
        }
    }

    @Test
    fun missingConfiguredRuntimeDirectoryFallsBackToRuntimeLoader() = runBlocking {
        val helperRuntime = NanoWasmRuntime(
            modules = listOf(NanoWasmRuntimeModule(name = "helper", wasm = buildHelperRuntimeWasm())),
        )
        val extWasm = buildExtensionProtocolWasm(useHelperImport = true, includeHttpImports = false)
        var loaderCalls = 0
        val pool = NanoWasmProcessWorkerPool(
            NanoWasmWorkerConfig(
                processNamePrefix = "fallback-rt-",
                useZygote = false,
                runtimeDirectory = "/nonexistent/nanowasm-runtime-dir",
                fallbackInProcess = false,
            ),
        )
        try {
            val loaded = pool.loadExtension(
                wasm = extWasm,
                extensionId = "demo.fallback-rt",
                extensionName = "Fallback Runtime",
                runtimeLoader = {
                    loaderCalls += 1
                    helperRuntime
                },
                limits = NanoWasmLimits(maxExecutionMillis = 10_000L, fuel = 0L),
                proxyFactory = ::RawTestProxy,
            )
            try {
                val res = loaded.api.transport.invoke(methodId = 1, arguments = byteArrayOf(21, 9))
                assertContentEquals(byteArrayOf(42, 9), res)
                assertEquals(1, loaderCalls)
            } finally {
                loaded.shutdown()
            }
        } finally {
            pool.close()
        }
    }

    @Test
    fun missingConfiguredRuntimeDirectoryWithoutFallbackFailsExplicitly() = runBlocking {
        val extWasm = buildExtensionProtocolWasm(useHelperImport = true, includeHttpImports = false)
        val missingDir = "/nonexistent/nanowasm-runtime-dir"
        val pool = NanoWasmProcessWorkerPool(
            NanoWasmWorkerConfig(
                processNamePrefix = "missing-rt-",
                useZygote = false,
                runtimeDirectory = missingDir,
                fallbackInProcess = true,
            ),
        )
        try {
            val err = assertFailsWith<IllegalStateException> {
                pool.loadExtension(
                    wasm = extWasm,
                    extensionId = "demo.missing-rt",
                    extensionName = "Missing Runtime",
                    limits = NanoWasmLimits(maxExecutionMillis = 10_000L, fuel = 0L),
                    proxyFactory = ::RawTestProxy,
                )
            }
            assertTrue(
                err.message?.contains("runtime directory is unavailable", ignoreCase = true) == true &&
                    err.message?.contains(missingDir) == true,
                "Expected explicit missing runtimeDirectory error, got: ${err.message}",
            )
        } finally {
            pool.close()
        }
    }

    private suspend fun delayWithOptionalPause(
        pause: Boolean,
        pauseAction: () -> AutoCloseable?,
    ) {
        if (!pause) {
            delay(450.milliseconds)
            return
        }
        val handle = pauseAction()
        try {
            delay(450.milliseconds)
        } finally {
            handle?.close()
        }
    }

    private fun assertDeadlineFailure(failure: Throwable) {
        assertTrue(
            failure is NanoWasmTimeoutException ||
                failure.message?.contains("deadline", ignoreCase = true) == true ||
                failure.message?.contains("timed out", ignoreCase = true) == true,
            "Expected timeout/deadline error, got: $failure",
        )
    }
}

private fun uleb(value: Int): ByteArray {
    val out = mutableListOf<Byte>()
    var cur = value
    do {
        var b = cur and 0x7f
        cur = cur ushr 7
        if (cur != 0) b = b or 0x80
        out += b.toByte()
    } while (cur != 0)
    return out.toByteArray()
}

private fun sleb(value: Int): ByteArray {
    val out = mutableListOf<Byte>()
    var cur = value
    while (true) {
        val b = cur and 0x7f
        val next = cur shr 7
        val signBit = (b and 0x40) != 0
        val done = (next == 0 && !signBit) || (next == -1 && signBit)
        out += (if (done) b else b or 0x80).toByte()
        cur = next
        if (done) return out.toByteArray()
    }
}

private fun concat(vararg parts: ByteArray): ByteArray {
    val out = ByteArray(parts.sumOf { it.size })
    var off = 0
    for (p in parts) { p.copyInto(out, off); off += p.size }
    return out
}

private fun vec(items: List<ByteArray>): ByteArray = concat(uleb(items.size), *items.toTypedArray())
private fun wasmName(text: String): ByteArray = text.encodeToByteArray().let { concat(uleb(it.size), it) }
private fun section(id: Int, payload: ByteArray): ByteArray = concat(byteArrayOf(id.toByte()), uleb(payload.size), payload)
private fun funcType(params: Int): ByteArray = concat(byteArrayOf(0x60), vec(List(params) { byteArrayOf(0x7f) }), vec(listOf(byteArrayOf(0x7f))))
private fun importFunc(mod: String, field: String, typeIdx: Int): ByteArray = concat(wasmName(mod), wasmName(field), byteArrayOf(0x00), uleb(typeIdx))
private fun exportItem(field: String, kind: Int, idx: Int): ByteArray = concat(wasmName(field), byteArrayOf(kind.toByte()), uleb(idx))
private fun i32Const(v: Int): ByteArray = concat(byteArrayOf(0x41), sleb(v))
private fun body(vararg instructions: ByteArray): ByteArray = concat(*instructions, byteArrayOf(0x0b)).let { concat(uleb(it.size), it) }
private fun mutI32Global(initial: Int): ByteArray = concat(byteArrayOf(0x7f, 0x01), i32Const(initial), byteArrayOf(0x0b))

private fun buildHelperRuntimeWasm(): ByteArray {
    val typeSec = section(1, vec(listOf(funcType(1))))
    val funcSec = section(3, vec(listOf(uleb(0))))
    val exportSec = section(7, vec(listOf(exportItem("double_byte", 0, 0))))
    val code = body(byteArrayOf(0x00, 0x20, 0x00, 0x20, 0x00, 0x6a))
    val codeSec = section(10, vec(listOf(code)))
    return concat(byteArrayOf(0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00), typeSec, funcSec, exportSec, codeSec)
}

private fun buildNwxErrorBytes(remoteType: String, message: String): ByteArray {
    val t = remoteType.encodeToByteArray()
    val m = message.encodeToByteArray()
    fun u32le(v: Int) = byteArrayOf(
        (v and 0xFF).toByte(),
        ((v ushr 8) and 0xFF).toByte(),
        ((v ushr 16) and 0xFF).toByte(),
        ((v ushr 24) and 0xFF).toByte(),
    )
    return concat(byteArrayOf('N'.code.toByte(), 'W'.code.toByte(), 'X'.code.toByte(), 1), u32le(t.size), t, u32le(m.size), m, u32le(0))
}

private fun buildExtensionProtocolWasm(
    useHelperImport: Boolean,
    includeHttpImports: Boolean = true,
): ByteArray {
    val httpMeta = "GET\u0000https://worker.test/ping\u0000".encodeToByteArray()
    val parMeta = "GET\u0000https://worker.test/parallel\u0000".encodeToByteArray()
    val nwxErr = buildNwxErrorBytes("TestGuestError", "boom from worker")

    val typeSec = section(1, vec(listOf(funcType(2), funcType(3), funcType(1))))
    val imports = buildList {
        if (includeHttpImports) {
            add(importFunc("ktor_wasi", "request_create", 0))      // 0
            add(importFunc("ktor_wasi", "request_metadata_copy", 1)) // 1
            add(importFunc("ktor_wasi", "request_execute", 2))     // 2
            add(importFunc("ktor_wasi", "response_body_length", 2)) // 3
            add(importFunc("ktor_wasi", "response_body_copy", 1))  // 4
            add(importFunc("ktor_wasi", "request_close", 2))       // 5
            add(importFunc("ktor_wasi", "request_start", 2))       // 6
            add(importFunc("ktor_wasi", "request_poll_any", 2))    // 7
        }
        if (useHelperImport) add(importFunc("helper", "double_byte", 2))
    }
    val importSec = section(2, vec(imports))
    val helperFuncIdx = if (includeHttpImports) 8 else 0
    val baseIdx = imports.size

    val funcSec = section(3, vec(List(11) { uleb(0) }))
    val memSec = section(5, vec(listOf(byteArrayOf(0x00, 0x01))))
    // Globals: 0=arg_len, 1=res_ptr, 2=res_len, 3=err_ptr, 4=err_len, 5=par_done
    val globalSec = section(6, vec(List(6) { mutI32Global(0) }))

    val exportNames = listOf(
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
    val exports = listOf(exportItem("memory", 2, 0)) + exportNames.mapIndexed { i, n -> exportItem(n, 0, baseIdx + i) }
    val exportSec = section(7, vec(exports))

    val fnArgPrepare = body(byteArrayOf(0x00, 0x20, 0x00, 0x24, 0x00), i32Const(0))
    val fnArgWindow = body(byteArrayOf(0x00), i32Const(1024))
    val fnArgCommit = body(byteArrayOf(0x00), i32Const(0))

    val helperTransform = if (useHelperImport) {
        concat(
            byteArrayOf(0x23, 0x00), i32Const(0), byteArrayOf(0x4a, 0x04, 0x40),
            i32Const(1024), i32Const(1024), byteArrayOf(0x2d, 0x00, 0x00, 0x10), uleb(helperFuncIdx),
            byteArrayOf(0x3a, 0x00, 0x00, 0x0b),
        )
    } else {
        ByteArray(0)
    }

    val httpMethodBranches = if (includeHttpImports) {
        concat(
            // methodId == 2: blocking HTTP
            byteArrayOf(0x20, 0x00), i32Const(2), byteArrayOf(0x46, 0x04, 0x40),
            i32Const(httpMeta.size), i32Const(0), byteArrayOf(0x10, 0x00, 0x21, 0x02),
            byteArrayOf(0x20, 0x02), i32Const(0), i32Const(httpMeta.size), byteArrayOf(0x10, 0x01, 0x1a),
            byteArrayOf(0x20, 0x02, 0x10, 0x02, 0x1a),
            byteArrayOf(0x20, 0x02, 0x10, 0x03, 0x21, 0x03),
            byteArrayOf(0x20, 0x02), i32Const(2048), byteArrayOf(0x20, 0x03, 0x10, 0x04, 0x1a),
            byteArrayOf(0x20, 0x02, 0x10, 0x05, 0x1a),
            i32Const(2048), byteArrayOf(0x24, 0x01),
            byteArrayOf(0x20, 0x03, 0x24, 0x02),
            i32Const(1), byteArrayOf(0x0f, 0x0b),
            // methodId == 4: 4 parallel request_start calls, return PENDING(0)
            byteArrayOf(0x20, 0x00), i32Const(4), byteArrayOf(0x46, 0x04, 0x40),
            i32Const(0), byteArrayOf(0x24, 0x05),
            i32Const(0), byteArrayOf(0x21, 0x03),
            byteArrayOf(0x03, 0x40),
            i32Const(parMeta.size), i32Const(0), byteArrayOf(0x10, 0x00, 0x21, 0x02),
            byteArrayOf(0x20, 0x02), i32Const(128), i32Const(parMeta.size), byteArrayOf(0x10, 0x01, 0x1a),
            byteArrayOf(0x20, 0x02, 0x10, 0x06, 0x1a),
            byteArrayOf(0x20, 0x03), i32Const(1), byteArrayOf(0x6a, 0x22, 0x03),
            i32Const(4), byteArrayOf(0x48, 0x0d, 0x00, 0x0b),
            i32Const(0), byteArrayOf(0x0f, 0x0b),
        )
    } else {
        ByteArray(0)
    }

    val fnStart = body(
        byteArrayOf(0x01, 0x02, 0x7f),
        byteArrayOf(0x20, 0x00), i32Const(1), byteArrayOf(0x46, 0x04, 0x40),
        helperTransform,
        i32Const(1024), byteArrayOf(0x24, 0x01),
        byteArrayOf(0x23, 0x00, 0x24, 0x02),
        i32Const(1), byteArrayOf(0x0f, 0x0b),
        httpMethodBranches,
        byteArrayOf(0x20, 0x00), i32Const(3), byteArrayOf(0x46, 0x04, 0x40),
        i32Const(512), byteArrayOf(0x24, 0x03),
        i32Const(nwxErr.size), byteArrayOf(0x24, 0x04),
        i32Const(2), byteArrayOf(0x0f, 0x0b),
        i32Const(0), byteArrayOf(0x24, 0x02),
        i32Const(1),
    )

    val fnPoll = if (includeHttpImports) {
        body(
            byteArrayOf(0x01, 0x01, 0x7f),
            byteArrayOf(0x02, 0x40, 0x03, 0x40),
            i32Const(256), byteArrayOf(0x10, 0x07, 0x22, 0x02),
            i32Const(0), byteArrayOf(0x4c, 0x0d, 0x01),
            byteArrayOf(0x20, 0x02, 0x10, 0x05, 0x1a),
            byteArrayOf(0x23, 0x05), i32Const(1), byteArrayOf(0x6a, 0x24, 0x05),
            byteArrayOf(0x0c, 0x00, 0x0b, 0x0b),
            byteArrayOf(0x23, 0x05), i32Const(4), byteArrayOf(0x4e, 0x04, 0x40),
            i32Const(2048), i32Const('0'.code), byteArrayOf(0x23, 0x05, 0x6a, 0x3a, 0x00, 0x00),
            i32Const(2048), byteArrayOf(0x24, 0x01),
            i32Const(1), byteArrayOf(0x24, 0x02),
            i32Const(1), byteArrayOf(0x0f, 0x0b),
            i32Const(0),
        )
    } else {
        body(byteArrayOf(0x00), i32Const(1))
    }

    val fnNextWake = body(byteArrayOf(0x00), i32Const(-1))
    val fnCancel = body(byteArrayOf(0x00), i32Const(0))
    val fnResLen = body(byteArrayOf(0x00, 0x23, 0x02))
    val fnResWin = body(byteArrayOf(0x00, 0x23, 0x01, 0x20, 0x00, 0x6a))
    val fnErrLen = body(byteArrayOf(0x00, 0x23, 0x04))
    val fnErrWin = body(byteArrayOf(0x00, 0x23, 0x03, 0x20, 0x00, 0x6a))

    val codeSec = section(
        10,
        vec(listOf(fnArgPrepare, fnArgWindow, fnArgCommit, fnStart, fnPoll, fnNextWake, fnCancel, fnResLen, fnResWin, fnErrLen, fnErrWin)),
    )
    val dataSec = section(
        11,
        vec(
            listOf(
                concat(byteArrayOf(0x00), i32Const(0), byteArrayOf(0x0b), uleb(httpMeta.size), httpMeta),
                concat(byteArrayOf(0x00), i32Const(128), byteArrayOf(0x0b), uleb(parMeta.size), parMeta),
                concat(byteArrayOf(0x00), i32Const(512), byteArrayOf(0x0b), uleb(nwxErr.size), nwxErr),
            ),
        ),
    )
    return concat(byteArrayOf(0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00), typeSec, importSec, funcSec, memSec, globalSec, exportSec, codeSec, dataSec)
}
