@file:OptIn(
    ExperimentalWasmInterop::class,
    UnsafeWasmMemoryApi::class,
)

package dev.brahmkshatriya.nanowasm.extension

import kotlinx.coroutines.CancellableContinuation
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlinx.io.files.Path
import kotlinx.io.files.SystemFileSystem
import kotlin.wasm.ExperimentalWasmInterop
import kotlin.wasm.WasmImport
import kotlin.wasm.unsafe.UnsafeWasmMemoryApi
import kotlin.wasm.unsafe.withScopedMemoryAllocator

/** Optional lifecycle implemented by extension entry objects. */
interface NanoWasmExtensionLifecycle {
    suspend fun onLoad(): Unit = Unit
    suspend fun onUnload(): Unit = Unit
}

/** Standard guest-visible storage namespace. Hosts may mount any or all of these directories. */
object ExtensionStorage {
    const val ROOT: String = "/extension"
    const val PERSISTENT: String = "/extension/persistent"
    const val CACHE: String = "/extension/cache"
    const val TEMPORARY: String = "/extension/temporary"

    fun prepare() {
        SystemFileSystem.createDirectories(Path(PERSISTENT), mustCreate = false)
        SystemFileSystem.createDirectories(Path(CACHE), mustCreate = false)
        SystemFileSystem.createDirectories(Path(TEMPORARY), mustCreate = false)
    }

    fun persistentPath(relative: String): Path = scopedPath(PERSISTENT, relative)
    fun cachePath(relative: String): Path = scopedPath(CACHE, relative)
    fun temporaryPath(relative: String): Path = scopedPath(TEMPORARY, relative)

    private fun scopedPath(root: String, relative: String): Path {
        require(relative.isNotBlank()) { "storage path must not be blank" }
        require(!relative.startsWith('/')) { "storage path must be relative" }
        require(relative.split('/').none { it == ".." }) { "storage path must not escape its namespace" }
        return Path("$root/$relative")
    }
}

/** Guest logger routed to the host's `NanoWasmExtensionLogger` capability. */
object ExtensionLog {
    suspend fun debug(message: String): Unit = write("Debug", message)
    suspend fun info(message: String): Unit = write("Info", message)
    suspend fun warn(message: String): Unit = write("Warning", message)
    suspend fun error(message: String): Unit = write("Error", message)

    private suspend fun write(level: String, message: String) {
        val response = ExtensionHttp.request(
            ExtensionHttpRequest(
                method = LOG_WRITE,
                url = LOG_SERVICE_URL,
                headers = listOf(ExtensionHttpHeader(LOG_LEVEL_HEADER, level)),
                body = message.encodeToByteArray(),
            ),
        )
        check(response.statusCode == 204) {
            "Host log write failed with HTTP ${response.statusCode}"
        }
    }
}

data class ExtensionHttpHeader(
    val name: String,
    val value: String,
)

data class ExtensionHttpRequest(
    val method: String,
    val url: String,
    val headers: List<ExtensionHttpHeader> = emptyList(),
    val body: ByteArray = ByteArray(0),
) {
    fun withCredential(name: String): ExtensionHttpRequest = copy(
        headers = headers + ExtensionHttpHeader(CREDENTIAL_HEADER, name),
    )

    override fun equals(other: Any?): Boolean =
        this === other || (
            other is ExtensionHttpRequest &&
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

    companion object {
        const val CREDENTIAL_HEADER: String = "X-NanoWasm-Credential"
    }
}

data class ExtensionHttpResponse(
    val statusCode: Int,
    val headers: List<ExtensionHttpHeader>,
    val body: ByteArray,
) {
    fun bodyAsText(): String = body.decodeToString()

    override fun equals(other: Any?): Boolean =
        this === other || (
            other is ExtensionHttpResponse &&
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

/** Coordinates concurrent non-blocking guest HTTP/host-resource requests per Wasm instance. */
internal object ParallelHttpWakeups {
    private const val MAX_IN_FLIGHT_SLOTS: Int = 56
    private val pending = mutableMapOf<Int, CancellableContinuation<Int>>()
    private val slotWaiters = ArrayDeque<CancellableContinuation<Unit>>()
    private var inFlightSlots: Int = 0

    suspend fun acquireSlot() {
        if (inFlightSlots < MAX_IN_FLIGHT_SLOTS) {
            inFlightSlots++
            return
        }
        suspendCancellableCoroutine<Unit> { continuation ->
            slotWaiters.addLast(continuation)
            continuation.invokeOnCancellation {
                slotWaiters.remove(continuation)
            }
        }
    }

    fun releaseSlot() {
        while (slotWaiters.isNotEmpty()) {
            val next = slotWaiters.removeFirst()
            if (next.isActive) {
                next.resume(Unit) { _, _, _ -> }
                return
            }
        }
        if (inFlightSlots > 0) inFlightSlots--
    }

    fun register(handle: Int, continuation: CancellableContinuation<Int>) {
        pending[handle] = continuation
    }

    fun unregister(handle: Int) {
        pending.remove(handle)
    }

    fun drainCompleted(): Boolean {
        if (pending.isEmpty()) return false
        var resumedAny = false
        withScopedMemoryAllocator { allocator ->
            val statusPtr = allocator.allocate(4)
            val statusAddr = statusPtr.address.toInt()
            while (pending.isNotEmpty()) {
                val handle = hostRequestPollAny(statusAddr)
                if (handle <= 0) break
                val status = statusPtr.loadInt()
                val continuation = pending.remove(handle) ?: continue
                if (continuation.isActive) {
                    continuation.resume(status) { _, _, _ -> }
                    resumedAny = true
                }
            }
        }
        return resumedAny
    }

    fun cancelAll() {
        val cause = CancellationException("extension call cancelled")
        if (slotWaiters.isNotEmpty()) {
            val waiters = slotWaiters.toList()
            slotWaiters.clear()
            for (waiter in waiters) {
                if (waiter.isActive) waiter.cancel(cause)
            }
        }
        inFlightSlots = 0
        if (pending.isEmpty()) return
        val snapshot = pending.entries.toList()
        pending.clear()
        for (entry in snapshot) {
            if (entry.value.isActive) entry.value.cancel(cause)
            hostRequestClose(entry.key)
        }
    }
}

/**
 * First-class HTTP client backed by the host's `ktor_wasi` capability imports.
 *
 * Uses non-blocking `request_start` + `request_poll_any` so multiple `async { ... }` coroutines
 * execute HTTP requests in parallel on the host, falling back to `request_execute` only when the
 * host does not support async dispatch.
 */
object ExtensionHttp {
    suspend fun get(
        url: String,
        headers: List<ExtensionHttpHeader> = emptyList(),
        credential: String? = null,
    ): ExtensionHttpResponse = request(
        ExtensionHttpRequest("GET", url, headers).let { req ->
            if (credential == null) req else req.withCredential(credential)
        },
    )

    suspend fun request(request: ExtensionHttpRequest): ExtensionHttpResponse {
        require(request.method.isNotBlank()) { "HTTP method must not be blank" }
        require(request.url.isNotBlank()) { "HTTP URL must not be blank" }
        val metadata = encodeMetadata(
            buildList {
                add(request.method)
                add(request.url)
                request.headers.forEach { header ->
                    add(header.name)
                    add(header.value)
                }
            },
        )
        ParallelHttpWakeups.acquireSlot()
        val handle = try {
            hostRequestCreate(metadata.size, request.body.size).also { created ->
                check(created >= 0) { "Host rejected HTTP request creation" }
            }
        } catch (t: Throwable) {
            ParallelHttpWakeups.releaseSlot()
            throw t
        }
        try {
            copyBytesToHost(metadata) { pointer, length ->
                hostRequestMetadataCopy(handle, pointer, length)
            }
            copyBytesToHost(request.body) { pointer, length ->
                hostRequestBodyCopy(handle, pointer, length)
            }
            executeOrAwait(handle)
            return readHttpResponse(handle)
        } finally {
            ParallelHttpWakeups.unregister(handle)
            hostRequestClose(handle)
            ParallelHttpWakeups.releaseSlot()
        }
    }

    private suspend fun executeOrAwait(handle: Int) {
        if (hostRequestStart(handle) == 0) {
            val status = suspendCancellableCoroutine<Int> { continuation ->
                ParallelHttpWakeups.register(handle, continuation)
                continuation.invokeOnCancellation {
                    ParallelHttpWakeups.unregister(handle)
                }
            }
            check(status == 1) { "Host HTTP request failed" }
            return
        }
        check(hostRequestExecute(handle) == 0) { "Host HTTP request failed" }
    }

    private fun readHttpResponse(handle: Int): ExtensionHttpResponse {
        val metadataLength = hostResponseMetadataLength(handle)
        require(metadataLength >= 1) { "Host returned invalid HTTP response metadata length" }
        val responseMetadata = copyBytesFromHost(metadataLength) { pointer, length ->
            hostResponseMetadataCopy(handle, pointer, length)
        }
        val fields = decodeMetadata(responseMetadata)
        require(fields.isNotEmpty() && (fields.size - 1) % 2 == 0) {
            "Host returned malformed HTTP response metadata"
        }
        val status = fields.first().toInt()
        require(status in 100..599) { "Host returned invalid HTTP status $status" }
        val responseHeaders = fields.drop(1).chunked(2).map { pair ->
            ExtensionHttpHeader(pair[0], pair[1])
        }
        val bodyLength = hostResponseBodyLength(handle)
        require(bodyLength >= 0) { "Host returned invalid HTTP response body length" }
        val body = copyBytesFromHost(bodyLength) { pointer, length ->
            hostResponseBodyCopy(handle, pointer, length)
        }
        return ExtensionHttpResponse(status, responseHeaders, body)
    }
}

/** Pull-based stream opened from a host-provided named resource. */
class ExtensionResourceStream internal constructor(
    private val handle: Int,
) {
    private var closed: Boolean = false

    suspend fun read(maxBytes: Int = 64 * 1024): ByteArray? {
        check(!closed) { "resource stream is closed" }
        require(maxBytes > 0) { "maxBytes must be positive" }
        val response = ExtensionHttp.request(
            ExtensionHttpRequest(
                method = RESOURCE_READ,
                url = RESOURCE_SERVICE_URL,
                headers = listOf(
                    ExtensionHttpHeader(RESOURCE_HANDLE_HEADER, handle.toString()),
                    ExtensionHttpHeader(RESOURCE_MAX_BYTES_HEADER, maxBytes.toString()),
                ),
            ),
        )
        return when (response.statusCode) {
            204 -> null
            206 -> response.body
            else -> error("Host resource read failed with HTTP ${response.statusCode}")
        }
    }

    suspend fun close() {
        if (closed) return
        closed = true
        val response = ExtensionHttp.request(
            ExtensionHttpRequest(
                method = RESOURCE_CLOSE,
                url = RESOURCE_SERVICE_URL,
                headers = listOf(ExtensionHttpHeader(RESOURCE_HANDLE_HEADER, handle.toString())),
            ),
        )
        check(response.statusCode == 204 || response.statusCode == 404) {
            "Host resource close failed with HTTP ${response.statusCode}"
        }
    }
}

/** First-class access to host-provided named byte streams. */
object ExtensionResources {
    suspend fun open(name: String): ExtensionResourceStream {
        require(name.isNotBlank()) { "resource name must not be blank" }
        val response = ExtensionHttp.request(
            ExtensionHttpRequest(
                method = RESOURCE_OPEN,
                url = RESOURCE_SERVICE_URL,
                headers = listOf(ExtensionHttpHeader(RESOURCE_NAME_HEADER, name)),
            ),
        )
        check(response.statusCode == 200) {
            "Host resource open failed with HTTP ${response.statusCode}"
        }
        val handle = response.bodyAsText().toIntOrNull()
            ?: error("Host returned an invalid resource handle")
        return ExtensionResourceStream(handle)
    }
}

private const val RESOURCE_SERVICE_URL: String = "nanowasm://resource"
private const val RESOURCE_OPEN: String = "RESOURCE_OPEN"
private const val RESOURCE_READ: String = "RESOURCE_READ"
private const val RESOURCE_CLOSE: String = "RESOURCE_CLOSE"
private const val RESOURCE_NAME_HEADER: String = "X-NanoWasm-Resource-Name"
private const val RESOURCE_HANDLE_HEADER: String = "X-NanoWasm-Resource-Handle"
private const val RESOURCE_MAX_BYTES_HEADER: String = "X-NanoWasm-Resource-Max-Bytes"
private const val LOG_SERVICE_URL: String = "nanowasm://log"
private const val LOG_WRITE: String = "LOG"
private const val LOG_LEVEL_HEADER: String = "X-NanoWasm-Log-Level"

private fun encodeMetadata(fields: List<String>): ByteArray {
    val encoded = fields.map { field ->
        require('\u0000' !in field) { "HTTP metadata must not contain NUL" }
        field.encodeToByteArray()
    }
    return ByteArray(encoded.sumOf { it.size + 1 }).also { output ->
        var offset = 0
        encoded.forEach { field ->
            field.copyInto(output, offset)
            offset += field.size
            output[offset++] = 0
        }
    }
}

private fun decodeMetadata(bytes: ByteArray): List<String> {
    val output = mutableListOf<String>()
    var start = 0
    bytes.forEachIndexed { index, byte ->
        if (byte.toInt() == 0) {
            output += bytes.copyOfRange(start, index).decodeToString()
            start = index + 1
        }
    }
    require(start == bytes.size) { "unterminated HTTP metadata" }
    return output
}

private const val HTTP_COPY_CHUNK_BYTES: Int = 256 * 1024

private inline fun copyBytesToHost(bytes: ByteArray, copy: (pointer: Int, length: Int) -> Int) {
    if (bytes.isEmpty()) {
        check(copy(0, 0) == 0) { "Host rejected empty byte buffer" }
        return
    }
    if (bytes.size <= HTTP_COPY_CHUNK_BYTES) {
        copySingleToHost(bytes, copy)
        return
    }
    if (!copyChunkedToHost(bytes, copy)) {
        copySingleToHost(bytes, copy)
    }
}

private inline fun copySingleToHost(bytes: ByteArray, copy: (pointer: Int, length: Int) -> Int) {
    withScopedMemoryAllocator { allocator ->
        val pointer = allocator.allocate(bytes.size)
        copyBytesToPointer(bytes, 0, pointer, bytes.size)
        check(copy(pointer.address.toInt(), bytes.size) == 0) { "Host rejected byte buffer" }
    }
}

private inline fun copyChunkedToHost(bytes: ByteArray, copy: (pointer: Int, length: Int) -> Int): Boolean =
    withScopedMemoryAllocator { allocator ->
        val windowSize = minOf(HTTP_COPY_CHUNK_BYTES, bytes.size)
        val pointer = allocator.allocate(windowSize)
        val address = pointer.address.toInt()
        var offset = 0
        while (offset < bytes.size) {
            val chunk = minOf(windowSize, bytes.size - offset)
            copyBytesToPointer(bytes, offset, pointer, chunk)
            if (copy(address, chunk) != 0) {
                check(offset == 0) { "Host rejected byte buffer chunk at offset $offset" }
                return@withScopedMemoryAllocator false
            }
            offset += chunk
        }
        true
    }

private inline fun copyBytesFromHost(length: Int, copy: (pointer: Int, length: Int) -> Int): ByteArray {
    if (length == 0) return ByteArray(0)
    if (length <= HTTP_COPY_CHUNK_BYTES) {
        return copySingleFromHost(length, copy)
    }
    return copyChunkedFromHost(length, copy) ?: copySingleFromHost(length, copy)
}

private inline fun copySingleFromHost(length: Int, copy: (pointer: Int, length: Int) -> Int): ByteArray =
    withScopedMemoryAllocator { allocator ->
        val pointer = allocator.allocate(length)
        check(copy(pointer.address.toInt(), length) == 0) { "Host failed to copy byte buffer" }
        ByteArray(length).also { output -> copyPointerToBytes(pointer, output, 0, length) }
    }

private inline fun copyChunkedFromHost(length: Int, copy: (pointer: Int, length: Int) -> Int): ByteArray? =
    withScopedMemoryAllocator { allocator ->
        val windowSize = minOf(HTTP_COPY_CHUNK_BYTES, length)
        val pointer = allocator.allocate(windowSize)
        val address = pointer.address.toInt()
        val output = ByteArray(length)
        var offset = 0
        while (offset < length) {
            val chunk = minOf(windowSize, length - offset)
            if (copy(address, chunk) != 0) {
                check(offset == 0) { "Host failed to copy byte buffer chunk at offset $offset" }
                return@withScopedMemoryAllocator null
            }
            copyPointerToBytes(pointer, output, offset, chunk)
            offset += chunk
        }
        output
    }

@WasmImport("ktor_wasi", "request_create")
private external fun hostRequestCreate(metadataLength: Int, bodyLength: Int): Int

@WasmImport("ktor_wasi", "request_metadata_copy")
private external fun hostRequestMetadataCopy(request: Int, pointer: Int, length: Int): Int

@WasmImport("ktor_wasi", "request_body_copy")
private external fun hostRequestBodyCopy(request: Int, pointer: Int, length: Int): Int

@WasmImport("ktor_wasi", "request_execute")
private external fun hostRequestExecute(request: Int): Int

@WasmImport("ktor_wasi", "request_start")
private external fun hostRequestStart(request: Int): Int

@WasmImport("ktor_wasi", "request_poll_any")
private external fun hostRequestPollAny(statusPtr: Int): Int

@WasmImport("ktor_wasi", "response_metadata_length")
private external fun hostResponseMetadataLength(request: Int): Int

@WasmImport("ktor_wasi", "response_metadata_copy")
private external fun hostResponseMetadataCopy(request: Int, pointer: Int, length: Int): Int

@WasmImport("ktor_wasi", "response_body_length")
private external fun hostResponseBodyLength(request: Int): Int

@WasmImport("ktor_wasi", "response_body_copy")
private external fun hostResponseBodyCopy(request: Int, pointer: Int, length: Int): Int

@WasmImport("ktor_wasi", "request_close")
private external fun hostRequestClose(request: Int): Int
