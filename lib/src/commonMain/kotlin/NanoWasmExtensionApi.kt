package dev.brahmkshatriya.nanowasm

import kotlin.concurrent.atomics.AtomicInt
import kotlin.concurrent.atomics.ExperimentalAtomicApi
import kotlin.coroutines.coroutineContext
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext

const val NANOWASM_EXTENSION_API_VERSION: Int = 2

enum class NanoWasmExtensionCapability {
    Http,
    WebSockets,
    Tcp,
    Udp,
    PersistentStorage,
    CacheStorage,
    TemporaryStorage,
    Credentials,
    Logging,
    Streaming,
    HostResources,
}

data class NanoWasmExtensionManifest(
    val id: String,
    val name: String,
    val version: String,
    val apiVersion: Int,
    val contract: String,
    val capabilities: Set<NanoWasmExtensionCapability> = emptySet(),
) {
    init {
        require(id.isNotBlank()) { "extension id must not be blank" }
        require(name.isNotBlank()) { "extension name must not be blank" }
        require(version.isNotBlank()) { "extension version must not be blank" }
        require(apiVersion > 0) { "extension apiVersion must be positive" }
        require(contract.isNotBlank()) { "extension contract must not be blank" }
    }
}

fun parseNanoWasmExtensionManifest(text: String): NanoWasmExtensionManifest {
    val values = text.lineSequence()
        .map(String::trim)
        .filter { it.isNotEmpty() && !it.startsWith('#') }
        .associate { line ->
            val separator = line.indexOf('=')
            require(separator > 0) { "invalid extension manifest line: $line" }
            line.substring(0, separator).trim() to line.substring(separator + 1).trim()
        }
    val capabilities = values["capabilities"].orEmpty()
        .split(',')
        .map(String::trim)
        .filter(String::isNotEmpty)
        .map { raw ->
            NanoWasmExtensionCapability.entries.firstOrNull { it.name.equals(raw, ignoreCase = true) }
                ?: error("unknown extension capability: $raw")
        }
        .toSet()
    return NanoWasmExtensionManifest(
        id = values.getValue("id"),
        name = values.getValue("name"),
        version = values.getValue("version"),
        apiVersion = values.getValue("apiVersion").toInt(),
        contract = values.getValue("contract"),
        capabilities = capabilities,
    )
}

fun interface NanoWasmExtensionLogger {
    fun log(event: NanoWasmExtensionLogEvent)
}

data class NanoWasmExtensionLogEvent(
    val extensionId: String?,
    val level: Level,
    val message: String,
    val throwable: Throwable? = null,
) {
    enum class Level { Debug, Info, Warning, Error }
}

fun interface NanoWasmCredentialProvider {
    suspend fun headers(name: String, request: NanoWasmHttpRequest): List<NanoWasmHttpHeader>
}

fun interface NanoWasmResourceProvider {
    suspend fun open(name: String): NanoWasmByteStream?
}

fun interface NanoWasmHostResourceHandler {
    suspend fun invoke(operation: Int, payload: ByteArray): ByteArray
}

private data class NanoWasmHostResourceEntry(
    val handler: NanoWasmHostResourceHandler,
    val close: suspend () -> Unit,
)

class NanoWasmHostResourceRegistry(
    private val maxResources: Int = 4_096,
) {
    private val lock = Mutex()
    private val resources = mutableMapOf<Long, NanoWasmHostResourceEntry>()
    private var nextHandle: Long = 1L

    init {
        require(maxResources > 0) { "maxResources must be positive" }
    }

    suspend fun register(
        handler: NanoWasmHostResourceHandler,
        close: suspend () -> Unit = {},
    ): Long = lock.withLock {
        require(resources.size < maxResources) { "host resource limit exceeded: $maxResources" }
        check(nextHandle > 0L) { "host resource handle space exhausted" }
        val handle = nextHandle++
        resources[handle] = NanoWasmHostResourceEntry(handler, close)
        handle
    }

    suspend fun registerCallback(callback: suspend (ByteArray) -> ByteArray): Long =
        register(
            handler = { operation, payload ->
                require(operation == NanoWasmRemoteResourceOperation.CALL) {
                    "unsupported host callback operation: $operation"
                }
                callback(payload)
            },
        )

    suspend fun registerStream(
        next: suspend () -> ByteArray?,
        close: suspend () -> Unit = {},
    ): Long = register(
        handler = { operation, _ ->
            require(operation == NanoWasmRemoteResourceOperation.NEXT) {
                "unsupported host stream operation: $operation"
            }
            val item = next()
            if (item == null) byteArrayOf(0) else byteArrayOf(1) + item
        },
        close = close,
    )

    suspend fun registerFlow(scope: CoroutineScope, flow: Flow<ByteArray>): Long {
        val channel = Channel<ByteArray>(capacity = 0)
        val job = scope.launch {
            var failure: Throwable? = null
            try {
                flow.collect { channel.send(it) }
            } catch (cancelled: CancellationException) {
                throw cancelled
            } catch (cause: Throwable) {
                failure = cause
            } finally {
                channel.close(failure)
            }
        }
        return try {
            registerStream(
                next = {
                    val result = channel.receiveCatching()
                    result.exceptionOrNull()?.let { throw it }
                    result.getOrNull()
                },
                close = {
                    job.cancel()
                    channel.cancel()
                },
            )
        } catch (error: Throwable) {
            job.cancel()
            channel.cancel()
            throw error
        }
    }

    suspend fun release(handle: Long): Boolean = withContext(NonCancellable) {
        val entry = lock.withLock { resources.remove(handle) } ?: return@withContext false
        try {
            entry.close()
        } catch (_: Throwable) {
        }
        true
    }

    suspend fun clear(): Unit = withContext(NonCancellable) {
        val entries = lock.withLock {
            resources.values.toList().also { resources.clear() }
        }
        entries.forEach { entry ->
            try {
                entry.close()
            } catch (_: Throwable) {
            }
        }
    }

    internal suspend fun invokeOrNull(handle: Long, operation: Int, payload: ByteArray): ByteArray? {
        if (operation == NanoWasmRemoteResourceOperation.RELEASE) {
            return if (release(handle)) ByteArray(0) else null
        }
        val entry = lock.withLock { resources[handle] } ?: return null
        return entry.handler.invoke(operation, payload)
    }
}

class NanoWasmHttpService(
    private val delegate: NanoWasmHttpHandler,
    private val credentials: NanoWasmCredentialProvider? = null,
) : NanoWasmHttpHandler {
    override suspend fun execute(request: NanoWasmHttpRequest): NanoWasmHttpResponse {
        val credentialNames = request.headers
            .filter { it.name.equals(CREDENTIAL_HEADER, ignoreCase = true) }
            .map(NanoWasmHttpHeader::value)
        val clean = request.copy(
            headers = request.headers.filterNot { it.name.equals(CREDENTIAL_HEADER, ignoreCase = true) },
        )
        val injected = if (credentialNames.isEmpty()) emptyList() else {
            val provider = requireNotNull(credentials) {
                "extension requested a credential but no credential provider is configured"
            }
            credentialNames.flatMap { provider.headers(it, clean) }
        }
        return delegate.execute(clean.copy(headers = clean.headers + injected))
    }

    companion object {
        const val CREDENTIAL_HEADER: String = "X-NanoWasm-Credential"
    }
}

data class NanoWasmHostServices(
    val http: NanoWasmHttpHandler? = null,
    val storage: NanoWasmExtensionStorage? = null,
    val credentials: NanoWasmCredentialProvider? = null,
    val resources: NanoWasmResourceProvider? = null,
    val remoteResources: NanoWasmHostResourceRegistry? = null,
    val logger: NanoWasmExtensionLogger? = null,
    val webSocket: NanoWasmWebSocketHandler? = null,
    val sockets: NanoWasmSocketHandler? = null,
) {
    internal fun createServiceRouter(
        extensionId: String? = null,
        maxHostCallBytes: Int = NanoWasmLimits().maxHostCallBytes,
    ): NanoWasmHostServiceRouter? {
        val network = http?.let { NanoWasmHttpService(it, credentials) }
        val hasAny = network != null || webSocket != null || sockets != null ||
            resources != null || remoteResources != null || logger != null
        if (!hasAny) return null
        return NanoWasmHostServiceRouter(
            network = network,
            credentials = credentials,
            webSocket = webSocket,
            sockets = sockets,
            resources = resources,
            remoteResources = remoteResources,
            logger = logger,
            extensionId = extensionId,
            maxHostCallBytes = maxHostCallBytes,
        )
    }

    internal fun effectiveStorage(): NanoWasmStorage? = storage?.toMount()

    fun createServiceDispatcher(extensionId: String? = null): NanoWasmHostServiceDispatcher =
        createServiceDispatcher(extensionId, NanoWasmLimits().maxHostCallBytes)

    fun createServiceDispatcher(
        extensionId: String?,
        maxHostCallBytes: Int,
    ): NanoWasmHostServiceDispatcher =
        NanoWasmHostServiceDispatcher(createServiceRouter(extensionId, maxHostCallBytes))
}

class NanoWasmHostServiceDispatcher internal constructor(
    private val router: NanoWasmHostServiceRouter?,
) : NanoWasmHttpHandler, AutoCloseable {
    override suspend fun execute(request: NanoWasmHttpRequest): NanoWasmHttpResponse {
        val activeRouter = router ?: return NanoWasmHttpResponse(501)
        return activeRouter.execute(request)
    }

    suspend fun closeAsync() {
        router?.closeAll()
    }

    override fun close() {
        router?.closeSync()
    }
}

@OptIn(ExperimentalAtomicApi::class)
internal class NanoWasmHostServiceRouter(
    private val network: NanoWasmHttpHandler?,
    private val credentials: NanoWasmCredentialProvider?,
    private val webSocket: NanoWasmWebSocketHandler?,
    private val sockets: NanoWasmSocketHandler?,
    private val resources: NanoWasmResourceProvider?,
    private val remoteResources: NanoWasmHostResourceRegistry?,
    private val logger: NanoWasmExtensionLogger?,
    private val extensionId: String?,
    maxHostCallBytes: Int = NanoWasmLimits().maxHostCallBytes,
) : NanoWasmHttpHandler {
    private val effectiveMaxReadBytes: Int =
        if (maxHostCallBytes > 0) maxHostCallBytes else DEFAULT_MAX_READ_BYTES
    private val stateLock = AtomicInt(0)
    private var closed: Boolean = false

    private val streams = mutableMapOf<Int, NanoWasmByteStream>()
    private var nextHandle: Int = 1

    private var nextNetHandle: Long = 1L
    private val openWebSockets = mutableMapOf<Long, NanoWasmWebSocketSession>()
    private val openTcpSockets = mutableMapOf<Long, NanoWasmTcpSocket>()
    private val openTcpServerSockets = mutableMapOf<Long, NanoWasmTcpServerSocket>()
    private val openUdpSockets = mutableMapOf<Long, NanoWasmUdpSocket>()

    private fun totalOpenSocketsLocked(): Int =
        openWebSockets.size + openTcpSockets.size + openTcpServerSockets.size + openUdpSockets.size

    private fun checkSocketCapacityError(): NanoWasmHttpResponse? = withStateLock {
        when {
            closed -> errorResponse(503, "Host services are closed")
            totalOpenSocketsLocked() >= MAX_OPEN_SOCKETS ->
                errorResponse(429, "Too many open host sockets (limit $MAX_OPEN_SOCKETS)")
            else -> null
        }
    }

    private inline fun <T> withStateLock(block: () -> T): T {
        while (!stateLock.compareAndSet(0, 1)) {
            // In-memory state only; never suspend under this lock.
        }
        try {
            return block()
        } finally {
            stateLock.store(0)
        }
    }

    private class SocketRegistration(
        val handle: Long?,
        val rejection: NanoWasmHttpResponse?,
    )

    private suspend inline fun <T> registerSocketOrClose(
        resource: T,
        crossinline register: () -> Long,
        crossinline closeAsync: suspend (T) -> Unit,
        crossinline closeSyncFallback: (T) -> Unit,
    ): SocketRegistration = try {
        coroutineContext.ensureActive()
        val reg = withStateLock {
            when {
                closed -> SocketRegistration(null, errorResponse(503, "Host services are closed"))
                totalOpenSocketsLocked() >= MAX_OPEN_SOCKETS ->
                    SocketRegistration(null, errorResponse(429, "Too many open host sockets (limit $MAX_OPEN_SOCKETS)"))
                else -> SocketRegistration(register(), null)
            }
        }
        if (reg.handle == null) closeSafely(resource, closeAsync, closeSyncFallback)
        reg
    } catch (failure: Throwable) {
        closeSafely(resource, closeAsync, closeSyncFallback)
        throw failure
    }

    private suspend inline fun <T> closeSafely(
        resource: T,
        crossinline closeAsync: suspend (T) -> Unit,
        crossinline closeSyncFallback: (T) -> Unit,
    ) {
        withContext(NonCancellable) {
            try {
                closeAsync(resource)
            } catch (_: Throwable) {
                try {
                    closeSyncFallback(resource)
                } catch (_: Throwable) {
                }
            }
        }
    }

    override suspend fun execute(request: NanoWasmHttpRequest): NanoWasmHttpResponse {
        if (request.url == LOG_SERVICE_URL) return log(request)
        if (request.url == HOST_RESOURCE_SERVICE_URL) return remoteResource(request)
        if (request.url == KTOR_WASI_WEBSOCKET_URL) return handleWebSocket(request)
        if (request.url == KTOR_WASI_SOCKET_URL) return handleSocket(request)
        if (request.url != RESOURCE_SERVICE_URL) {
            return requireNotNull(network) { "HTTP capability is not available" }.execute(request)
        }
        return when (request.method) {
            RESOURCE_OPEN -> openResource(request)
            RESOURCE_READ -> readResource(request)
            RESOURCE_CLOSE -> closeResource(request)
            else -> NanoWasmHttpResponse(405)
        }
    }

    private suspend fun handleWebSocket(request: NanoWasmHttpRequest): NanoWasmHttpResponse =
        mapServiceError {
            when (request.method) {
                "WS_CONNECT" -> handleWsConnect(request)
                "WS_SEND" -> handleWsSend(request)
                "WS_RECEIVE" -> handleWsReceive(request)
                "WS_CLOSE" -> handleWsClose(request)
                else -> NanoWasmHttpResponse(405)
            }
        }

    private suspend fun handleWsConnect(request: NanoWasmHttpRequest): NanoWasmHttpResponse {
        val handler = webSocket ?: return errorResponse(501, "WebSocket capability is not granted")
        val url = request.header(KTOR_WASI_HEADER_URL)
            ?: return errorResponse(400, "Missing $KTOR_WASI_HEADER_URL")
        val proxyUrl = request.header(KTOR_WASI_HEADER_PROXY)?.trim()?.takeIf(String::isNotEmpty)
        val credentialNames = request.headers
            .filter { it.name.equals(NanoWasmHttpService.CREDENTIAL_HEADER, ignoreCase = true) }
            .map(NanoWasmHttpHeader::value)
        val cleanHeaders = request.headers.filterNot {
            it.name.startsWith("X-Ktor-Wasi-", ignoreCase = true) ||
                it.name.equals(NanoWasmHttpService.CREDENTIAL_HEADER, ignoreCase = true)
        }
        val injected = resolveWsCredentialHeaders(url, cleanHeaders, credentialNames)
        checkSocketCapacityError()?.let { return it }
        val connectResp = handler.connect(
            NanoWasmWebSocketConnectRequest(
                url = url,
                headers = cleanHeaders + injected,
                proxyUrl = proxyUrl,
            ),
        )
        val reg = registerSocketOrClose(
            resource = connectResp.session,
            register = {
                val id = nextNetHandle++
                openWebSockets[id] = connectResp.session
                id
            },
            closeAsync = { it.close() },
            closeSyncFallback = { it.closeNow() },
        )
        val handle = reg.handle ?: return reg.rejection ?: errorResponse(503, "Host services are closed")
        return NanoWasmHttpResponse(
            statusCode = 101,
            headers = listOf(NanoWasmHttpHeader(KTOR_WASI_HEADER_HANDLE, handle.toString())) +
                connectResp.responseHeaders,
        )
    }

    private suspend fun resolveWsCredentialHeaders(
        url: String,
        cleanHeaders: List<NanoWasmHttpHeader>,
        credentialNames: List<String>,
    ): List<NanoWasmHttpHeader> {
        if (credentialNames.isEmpty()) return emptyList()
        val provider = credentials
            ?: throw NanoWasmPermissionDeniedException(
                "Extension requested a credential but no credential provider is configured",
            )
        val pseudoReq = NanoWasmHttpRequest(method = "GET", url = url, headers = cleanHeaders)
        return credentialNames.flatMap { provider.headers(it, pseudoReq) }
    }

    private suspend fun handleWsSend(request: NanoWasmHttpRequest): NanoWasmHttpResponse {
        val handle = request.header(KTOR_WASI_HEADER_HANDLE)?.toLongOrNull()
            ?: return errorResponse(400, "Missing $KTOR_WASI_HEADER_HANDLE")
        val session = withStateLock { if (closed) null else openWebSockets[handle] }
            ?: return errorResponse(404, "WebSocket handle $handle not found")
        val type = when (request.header(KTOR_WASI_HEADER_FRAME_TYPE)?.uppercase()) {
            "TEXT" -> NanoWasmWebSocketFrameType.Text
            "BINARY" -> NanoWasmWebSocketFrameType.Binary
            "CLOSE" -> NanoWasmWebSocketFrameType.Close
            "PING" -> NanoWasmWebSocketFrameType.Ping
            "PONG" -> NanoWasmWebSocketFrameType.Pong
            else -> return errorResponse(400, "Invalid frame type")
        }
        val fin = request.header(KTOR_WASI_HEADER_FIN) != "0"
        session.send(NanoWasmWebSocketFrame(type = type, data = request.body, fin = fin))
        return NanoWasmHttpResponse(204)
    }

    private suspend fun handleWsReceive(request: NanoWasmHttpRequest): NanoWasmHttpResponse {
        val handle = request.header(KTOR_WASI_HEADER_HANDLE)?.toLongOrNull()
            ?: return errorResponse(400, "Missing $KTOR_WASI_HEADER_HANDLE")
        val timeoutMs = (request.header(KTOR_WASI_HEADER_TIMEOUT_MS)?.toLongOrNull() ?: 25L)
            .coerceIn(0L, MAX_NETWORK_TIMEOUT_MS)
        val session = withStateLock { if (closed) null else openWebSockets[handle] }
            ?: return NanoWasmHttpResponse(204)
        return when (val result = session.receive(timeoutMs)) {
            is NanoWasmReceiveResult.Value -> encodeWsFrameResponse(result.value)
            NanoWasmReceiveResult.Closed -> NanoWasmHttpResponse(204)
            NanoWasmReceiveResult.Timeout -> NanoWasmHttpResponse(408)
        }
    }

    private fun encodeWsFrameResponse(frame: NanoWasmWebSocketFrame): NanoWasmHttpResponse {
        val typeName = when (frame.type) {
            NanoWasmWebSocketFrameType.Text -> "TEXT"
            NanoWasmWebSocketFrameType.Binary -> "BINARY"
            NanoWasmWebSocketFrameType.Close -> "CLOSE"
            NanoWasmWebSocketFrameType.Ping -> "PING"
            NanoWasmWebSocketFrameType.Pong -> "PONG"
        }
        return NanoWasmHttpResponse(
            statusCode = 200,
            headers = listOf(
                NanoWasmHttpHeader(KTOR_WASI_HEADER_FRAME_TYPE, typeName),
                NanoWasmHttpHeader(KTOR_WASI_HEADER_FIN, if (frame.fin) "1" else "0"),
            ),
            body = frame.data,
        )
    }

    private suspend fun handleWsClose(request: NanoWasmHttpRequest): NanoWasmHttpResponse {
        val handle = request.header(KTOR_WASI_HEADER_HANDLE)?.toLongOrNull()
            ?: return errorResponse(400, "Missing $KTOR_WASI_HEADER_HANDLE")
        val code = request.header(KTOR_WASI_HEADER_CLOSE_CODE)?.toShortOrNull() ?: 1000.toShort()
        val reason = request.body.decodeToString()
        val session = withStateLock { openWebSockets.remove(handle) }
        if (session != null) closeSafely(session, { it.close(code, reason) }, { it.closeNow() })
        return NanoWasmHttpResponse(204)
    }

    private suspend fun handleSocket(request: NanoWasmHttpRequest): NanoWasmHttpResponse =
        mapServiceError {
            when (request.method) {
                "TCP_CONNECT" -> handleTcpConnect(request)
                "TCP_READ" -> handleTcpRead(request)
                "TCP_WRITE" -> handleTcpWrite(request)
                "TCP_BIND" -> handleTcpBind(request)
                "TCP_ACCEPT" -> handleTcpAccept(request)
                "TCP_CLOSE" -> handleTcpClose(request)
                "UDP_BIND" -> handleUdpBind(request)
                "UDP_CONNECT" -> handleUdpConnect(request)
                "UDP_SEND" -> handleUdpSend(request)
                "UDP_RECEIVE" -> handleUdpReceive(request)
                "UDP_CLOSE" -> handleUdpClose(request)
                else -> NanoWasmHttpResponse(405)
            }
        }

    private suspend fun handleTcpConnect(request: NanoWasmHttpRequest): NanoWasmHttpResponse {
        val handler = sockets ?: return errorResponse(501, "TCP socket capability is not granted")
        val host = request.header(KTOR_WASI_HEADER_HOST) ?: return errorResponse(400, "Missing $KTOR_WASI_HEADER_HOST")
        val port = request.header(KTOR_WASI_HEADER_PORT)?.toIntOrNull()
            ?: return errorResponse(400, "Missing $KTOR_WASI_HEADER_PORT")
        val timeoutMs = request.header(KTOR_WASI_HEADER_TIMEOUT_MS)?.toLongOrNull()?.coerceIn(0L, MAX_NETWORK_TIMEOUT_MS)
        val noDelay = request.header(KTOR_WASI_HEADER_NO_DELAY) != "0"
        val keepAlive = request.header(KTOR_WASI_HEADER_KEEP_ALIVE)?.let { it != "0" }
        checkSocketCapacityError()?.let { return it }
        val socket = handler.connectTcp(host, port, timeoutMs, noDelay, keepAlive)
        val reg = registerSocketOrClose(
            resource = socket,
            register = { val id = nextNetHandle++; openTcpSockets[id] = socket; id },
            closeAsync = { it.close() },
            closeSyncFallback = { it.closeNow() },
        )
        val handle = reg.handle ?: return reg.rejection ?: errorResponse(503, "Host services are closed")
        return tcpSocketResponse(handle, socket)
    }

    private suspend fun handleTcpRead(request: NanoWasmHttpRequest): NanoWasmHttpResponse {
        val handle = request.header(KTOR_WASI_HEADER_HANDLE)?.toLongOrNull()
            ?: return errorResponse(400, "Missing $KTOR_WASI_HEADER_HANDLE")
        val maxBytes = (request.header(KTOR_WASI_HEADER_MAX_BYTES)?.toIntOrNull() ?: 16_384)
            .coerceIn(1, effectiveMaxReadBytes)
        val timeoutMs = (request.header(KTOR_WASI_HEADER_TIMEOUT_MS)?.toLongOrNull() ?: 25L)
            .coerceIn(0L, MAX_NETWORK_TIMEOUT_MS)
        val socket = withStateLock { if (closed) null else openTcpSockets[handle] }
            ?: return NanoWasmHttpResponse(204)
        return when (val result = socket.read(maxBytes, timeoutMs)) {
            is NanoWasmReceiveResult.Value -> NanoWasmHttpResponse(206, body = result.value)
            NanoWasmReceiveResult.Closed -> NanoWasmHttpResponse(204)
            NanoWasmReceiveResult.Timeout -> NanoWasmHttpResponse(408)
        }
    }

    private suspend fun handleTcpWrite(request: NanoWasmHttpRequest): NanoWasmHttpResponse {
        val handle = request.header(KTOR_WASI_HEADER_HANDLE)?.toLongOrNull()
            ?: return errorResponse(400, "Missing $KTOR_WASI_HEADER_HANDLE")
        val socket = withStateLock { if (closed) null else openTcpSockets[handle] }
            ?: return errorResponse(404, "TCP socket handle $handle not found")
        socket.write(request.body)
        return NanoWasmHttpResponse(204)
    }

    private suspend fun handleTcpBind(request: NanoWasmHttpRequest): NanoWasmHttpResponse {
        val handler = sockets ?: return errorResponse(501, "TCP socket capability is not granted")
        val localHost = request.header(KTOR_WASI_HEADER_LOCAL_HOST) ?: "0.0.0.0"
        val localPort = request.header(KTOR_WASI_HEADER_LOCAL_PORT)?.toIntOrNull() ?: 0
        val backlog = (request.header(KTOR_WASI_HEADER_BACKLOG)?.toIntOrNull() ?: 511).coerceIn(1, 1024)
        val reuseAddress = request.header(KTOR_WASI_HEADER_REUSE_ADDRESS) == "1"
        checkSocketCapacityError()?.let { return it }
        val server = handler.bindTcp(localHost, localPort, backlog, reuseAddress)
        val reg = registerSocketOrClose(
            resource = server,
            register = { val id = nextNetHandle++; openTcpServerSockets[id] = server; id },
            closeAsync = { it.close() },
            closeSyncFallback = { it.closeNow() },
        )
        val handle = reg.handle ?: return reg.rejection ?: errorResponse(503, "Host services are closed")
        return NanoWasmHttpResponse(
            statusCode = 200,
            headers = listOf(
                NanoWasmHttpHeader(KTOR_WASI_HEADER_HANDLE, handle.toString()),
                NanoWasmHttpHeader(KTOR_WASI_HEADER_LOCAL_HOST, server.localAddress.host),
                NanoWasmHttpHeader(KTOR_WASI_HEADER_LOCAL_PORT, server.localAddress.port.toString()),
            ),
        )
    }

    private suspend fun handleTcpAccept(request: NanoWasmHttpRequest): NanoWasmHttpResponse {
        val handle = request.header(KTOR_WASI_HEADER_HANDLE)?.toLongOrNull()
            ?: return errorResponse(400, "Missing $KTOR_WASI_HEADER_HANDLE")
        val timeoutMs = (request.header(KTOR_WASI_HEADER_TIMEOUT_MS)?.toLongOrNull() ?: 25L)
            .coerceIn(0L, MAX_NETWORK_TIMEOUT_MS)
        val server = withStateLock { if (closed) null else openTcpServerSockets[handle] }
            ?: return NanoWasmHttpResponse(204)
        return when (val result = server.accept(timeoutMs)) {
            is NanoWasmReceiveResult.Value -> registerAcceptedTcpSocket(result.value)
            NanoWasmReceiveResult.Closed -> NanoWasmHttpResponse(204)
            NanoWasmReceiveResult.Timeout -> NanoWasmHttpResponse(408)
        }
    }

    private suspend fun registerAcceptedTcpSocket(child: NanoWasmTcpSocket): NanoWasmHttpResponse {
        val reg = registerSocketOrClose(
            resource = child,
            register = { val id = nextNetHandle++; openTcpSockets[id] = child; id },
            closeAsync = { it.close() },
            closeSyncFallback = { it.closeNow() },
        )
        val childHandle = reg.handle ?: return reg.rejection ?: errorResponse(503, "Host services are closed")
        return tcpSocketResponse(childHandle, child)
    }

    private fun tcpSocketResponse(handle: Long, socket: NanoWasmTcpSocket): NanoWasmHttpResponse =
        NanoWasmHttpResponse(
            statusCode = 200,
            headers = listOf(
                NanoWasmHttpHeader(KTOR_WASI_HEADER_HANDLE, handle.toString()),
                NanoWasmHttpHeader(KTOR_WASI_HEADER_LOCAL_HOST, socket.localAddress.host),
                NanoWasmHttpHeader(KTOR_WASI_HEADER_LOCAL_PORT, socket.localAddress.port.toString()),
                NanoWasmHttpHeader(KTOR_WASI_HEADER_REMOTE_HOST, socket.remoteAddress.host),
                NanoWasmHttpHeader(KTOR_WASI_HEADER_REMOTE_PORT, socket.remoteAddress.port.toString()),
            ),
        )

    private suspend fun handleTcpClose(request: NanoWasmHttpRequest): NanoWasmHttpResponse {
        val handle = request.header(KTOR_WASI_HEADER_HANDLE)?.toLongOrNull()
            ?: return errorResponse(400, "Missing $KTOR_WASI_HEADER_HANDLE")
        val removed = withStateLock { openTcpSockets.remove(handle) to openTcpServerSockets.remove(handle) }
        removed.first?.let { closeSafely(it, { s -> s.close() }, { s -> s.closeNow() }) }
        removed.second?.let { closeSafely(it, { s -> s.close() }, { s -> s.closeNow() }) }
        return NanoWasmHttpResponse(204)
    }

    private suspend fun handleUdpBind(request: NanoWasmHttpRequest): NanoWasmHttpResponse {
        val handler = sockets ?: return errorResponse(501, "UDP socket capability is not granted")
        val localHost = request.header(KTOR_WASI_HEADER_LOCAL_HOST) ?: "0.0.0.0"
        val localPort = request.header(KTOR_WASI_HEADER_LOCAL_PORT)?.toIntOrNull() ?: 0
        val broadcast = request.header(KTOR_WASI_HEADER_BROADCAST) == "1"
        val reuseAddress = request.header(KTOR_WASI_HEADER_REUSE_ADDRESS) == "1"
        checkSocketCapacityError()?.let { return it }
        val udp = handler.bindUdp(localHost, localPort, broadcast, reuseAddress)
        val reg = registerSocketOrClose(
            resource = udp,
            register = { val id = nextNetHandle++; openUdpSockets[id] = udp; id },
            closeAsync = { it.close() },
            closeSyncFallback = { it.closeNow() },
        )
        val handle = reg.handle ?: return reg.rejection ?: errorResponse(503, "Host services are closed")
        return NanoWasmHttpResponse(
            statusCode = 200,
            headers = listOf(
                NanoWasmHttpHeader(KTOR_WASI_HEADER_HANDLE, handle.toString()),
                NanoWasmHttpHeader(KTOR_WASI_HEADER_LOCAL_HOST, udp.localAddress.host),
                NanoWasmHttpHeader(KTOR_WASI_HEADER_LOCAL_PORT, udp.localAddress.port.toString()),
            ),
        )
    }

    private suspend fun handleUdpConnect(request: NanoWasmHttpRequest): NanoWasmHttpResponse {
        val handler = sockets ?: return errorResponse(501, "UDP socket capability is not granted")
        val host = request.header(KTOR_WASI_HEADER_HOST) ?: return errorResponse(400, "Missing $KTOR_WASI_HEADER_HOST")
        val port = request.header(KTOR_WASI_HEADER_PORT)?.toIntOrNull()
            ?: return errorResponse(400, "Missing $KTOR_WASI_HEADER_PORT")
        val localHost = request.header(KTOR_WASI_HEADER_LOCAL_HOST)
        val localPort = request.header(KTOR_WASI_HEADER_LOCAL_PORT)?.toIntOrNull() ?: 0
        val broadcast = request.header(KTOR_WASI_HEADER_BROADCAST) == "1"
        val reuseAddress = request.header(KTOR_WASI_HEADER_REUSE_ADDRESS) == "1"
        checkSocketCapacityError()?.let { return it }
        val udp = handler.connectUdp(host, port, localHost, localPort, broadcast, reuseAddress)
        val reg = registerSocketOrClose(
            resource = udp,
            register = { val id = nextNetHandle++; openUdpSockets[id] = udp; id },
            closeAsync = { it.close() },
            closeSyncFallback = { it.closeNow() },
        )
        val handle = reg.handle ?: return reg.rejection ?: errorResponse(503, "Host services are closed")
        return NanoWasmHttpResponse(
            statusCode = 200,
            headers = buildList {
                add(NanoWasmHttpHeader(KTOR_WASI_HEADER_HANDLE, handle.toString()))
                add(NanoWasmHttpHeader(KTOR_WASI_HEADER_LOCAL_HOST, udp.localAddress.host))
                add(NanoWasmHttpHeader(KTOR_WASI_HEADER_LOCAL_PORT, udp.localAddress.port.toString()))
                udp.remoteAddress?.let { remote ->
                    add(NanoWasmHttpHeader(KTOR_WASI_HEADER_REMOTE_HOST, remote.host))
                    add(NanoWasmHttpHeader(KTOR_WASI_HEADER_REMOTE_PORT, remote.port.toString()))
                }
            },
        )
    }

    private suspend fun handleUdpSend(request: NanoWasmHttpRequest): NanoWasmHttpResponse {
        val handle = request.header(KTOR_WASI_HEADER_HANDLE)?.toLongOrNull()
            ?: return errorResponse(400, "Missing $KTOR_WASI_HEADER_HANDLE")
        val host = request.header(KTOR_WASI_HEADER_HOST) ?: return errorResponse(400, "Missing $KTOR_WASI_HEADER_HOST")
        val port = request.header(KTOR_WASI_HEADER_PORT)?.toIntOrNull()
            ?: return errorResponse(400, "Missing $KTOR_WASI_HEADER_PORT")
        val udp = withStateLock { if (closed) null else openUdpSockets[handle] }
            ?: return errorResponse(404, "UDP socket handle $handle not found")
        udp.send(host, port, request.body)
        return NanoWasmHttpResponse(204)
    }

    private suspend fun handleUdpReceive(request: NanoWasmHttpRequest): NanoWasmHttpResponse {
        val handle = request.header(KTOR_WASI_HEADER_HANDLE)?.toLongOrNull()
            ?: return errorResponse(400, "Missing $KTOR_WASI_HEADER_HANDLE")
        val timeoutMs = (request.header(KTOR_WASI_HEADER_TIMEOUT_MS)?.toLongOrNull() ?: 25L)
            .coerceIn(0L, MAX_NETWORK_TIMEOUT_MS)
        val udp = withStateLock { if (closed) null else openUdpSockets[handle] }
            ?: return NanoWasmHttpResponse(204)
        return when (val result = udp.receive(timeoutMs)) {
            is NanoWasmReceiveResult.Value -> NanoWasmHttpResponse(
                statusCode = 200,
                headers = listOf(
                    NanoWasmHttpHeader(KTOR_WASI_HEADER_HOST, result.value.host),
                    NanoWasmHttpHeader(KTOR_WASI_HEADER_PORT, result.value.port.toString()),
                ),
                body = result.value.data,
            )
            NanoWasmReceiveResult.Closed -> NanoWasmHttpResponse(204)
            NanoWasmReceiveResult.Timeout -> NanoWasmHttpResponse(408)
        }
    }

    private suspend fun handleUdpClose(request: NanoWasmHttpRequest): NanoWasmHttpResponse {
        val handle = request.header(KTOR_WASI_HEADER_HANDLE)?.toLongOrNull()
            ?: return errorResponse(400, "Missing $KTOR_WASI_HEADER_HANDLE")
        val udp = withStateLock { openUdpSockets.remove(handle) }
        if (udp != null) closeSafely(udp, { it.close() }, { it.closeNow() })
        return NanoWasmHttpResponse(204)
    }

    internal suspend fun closeAll() {
        withContext(NonCancellable) {
            val snapshot = takeCloseSnapshot()
            snapshot.streams.forEach { try { it.close() } catch (_: Throwable) {} }
            snapshot.ws.forEach { closeSafely(it, { s -> s.close() }, { s -> s.closeNow() }) }
            snapshot.tcp.forEach { closeSafely(it, { s -> s.close() }, { s -> s.closeNow() }) }
            snapshot.srv.forEach { closeSafely(it, { s -> s.close() }, { s -> s.closeNow() }) }
            snapshot.udp.forEach { closeSafely(it, { s -> s.close() }, { s -> s.closeNow() }) }
        }
    }

    internal fun closeSync() {
        val snapshot = takeCloseSnapshot()
        snapshot.ws.forEach { try { it.closeNow() } catch (_: Throwable) {} }
        snapshot.tcp.forEach { try { it.closeNow() } catch (_: Throwable) {} }
        snapshot.srv.forEach { try { it.closeNow() } catch (_: Throwable) {} }
        snapshot.udp.forEach { try { it.closeNow() } catch (_: Throwable) {} }
        snapshot.streams.forEach { try { it.close() } catch (_: Throwable) {} }
    }

    private fun takeCloseSnapshot(): CloseSnapshot = withStateLock {
        closed = true
        CloseSnapshot(
            ws = openWebSockets.values.toList().also { openWebSockets.clear() },
            tcp = openTcpSockets.values.toList().also { openTcpSockets.clear() },
            srv = openTcpServerSockets.values.toList().also { openTcpServerSockets.clear() },
            udp = openUdpSockets.values.toList().also { openUdpSockets.clear() },
            streams = streams.values.toList().also { streams.clear() },
        )
    }

    private class CloseSnapshot(
        val ws: List<NanoWasmWebSocketSession>,
        val tcp: List<NanoWasmTcpSocket>,
        val srv: List<NanoWasmTcpServerSocket>,
        val udp: List<NanoWasmUdpSocket>,
        val streams: List<NanoWasmByteStream>,
    )

    private inline fun mapServiceError(block: () -> NanoWasmHttpResponse): NanoWasmHttpResponse = try {
        block()
    } catch (c: CancellationException) {
        throw c
    } catch (e: UnsupportedOperationException) {
        errorResponse(501, e.message ?: "Operation not supported")
    } catch (e: NanoWasmPermissionDeniedException) {
        errorResponse(403, e.message ?: "Permission denied")
    } catch (e: NanoWasmTimeoutException) {
        errorResponse(408, e.message ?: "Operation timed out")
    } catch (t: Throwable) {
        errorResponse(502, t.message ?: t::class.simpleName ?: "Host network error")
    }

    private fun errorResponse(statusCode: Int, message: String): NanoWasmHttpResponse =
        NanoWasmHttpResponse(statusCode = statusCode, body = message.encodeToByteArray())

    private suspend fun remoteResource(request: NanoWasmHttpRequest): NanoWasmHttpResponse {
        val registry = remoteResources ?: return NanoWasmHttpResponse(403)
        if (request.method != HOST_RESOURCE_INVOKE) return NanoWasmHttpResponse(405)
        val handle = request.header(HOST_RESOURCE_HANDLE_HEADER)?.toLongOrNull()
            ?: return NanoWasmHttpResponse(400)
        val operation = request.header(HOST_RESOURCE_OPERATION_HEADER)?.toIntOrNull()
            ?: return NanoWasmHttpResponse(400)
        val result = registry.invokeOrNull(handle, operation, request.body)
            ?: return NanoWasmHttpResponse(404)
        return if (operation == NanoWasmRemoteResourceOperation.RELEASE) {
            NanoWasmHttpResponse(204)
        } else {
            NanoWasmHttpResponse(200, body = result)
        }
    }

    private fun log(request: NanoWasmHttpRequest): NanoWasmHttpResponse {
        val sink = logger ?: return NanoWasmHttpResponse(403)
        if (request.method != LOG_WRITE) return NanoWasmHttpResponse(405)
        val rawLevel = request.header(LOG_LEVEL_HEADER) ?: return NanoWasmHttpResponse(400)
        val level = NanoWasmExtensionLogEvent.Level.entries.firstOrNull {
            it.name.equals(rawLevel, ignoreCase = true)
        } ?: return NanoWasmHttpResponse(400)
        sink.log(
            NanoWasmExtensionLogEvent(
                extensionId = extensionId,
                level = level,
                message = request.body.decodeToString(),
            ),
        )
        return NanoWasmHttpResponse(204)
    }

    private suspend fun openResource(request: NanoWasmHttpRequest): NanoWasmHttpResponse {
        val provider = resources ?: return NanoWasmHttpResponse(403)
        val name = request.header(RESOURCE_NAME_HEADER) ?: return NanoWasmHttpResponse(400)
        val preStatus = withStateLock {
            when {
                closed -> 503
                streams.size >= MAX_OPEN_STREAMS -> 429
                else -> 0
            }
        }
        if (preStatus != 0) return NanoWasmHttpResponse(preStatus)
        val stream = provider.open(name) ?: return NanoWasmHttpResponse(404)
        val registration = registerResourceStreamOrClose(stream)
        val handle = registration.first ?: return NanoWasmHttpResponse(registration.second)
        return NanoWasmHttpResponse(200, body = handle.toString().encodeToByteArray())
    }

    private suspend fun registerResourceStreamOrClose(stream: NanoWasmByteStream): Pair<Int?, Int> {
        val result = try {
            coroutineContext.ensureActive()
            withStateLock {
                when {
                    closed -> null to 503
                    streams.size >= MAX_OPEN_STREAMS -> null to 429
                    else -> {
                        val value = nextHandle++
                        streams[value] = stream
                        value to 0
                    }
                }
            }
        } catch (failure: Throwable) {
            withContext(NonCancellable) { try { stream.close() } catch (_: Throwable) {} }
            throw failure
        }
        if (result.first == null) {
            withContext(NonCancellable) { try { stream.close() } catch (_: Throwable) {} }
        }
        return result
    }

    private suspend fun readResource(request: NanoWasmHttpRequest): NanoWasmHttpResponse {
        val handle = request.header(RESOURCE_HANDLE_HEADER)?.toIntOrNull() ?: return NanoWasmHttpResponse(400)
        val rawMaxBytes = request.header(RESOURCE_MAX_BYTES_HEADER)?.toIntOrNull() ?: return NanoWasmHttpResponse(400)
        if (rawMaxBytes <= 0) return NanoWasmHttpResponse(400)
        val maxBytes = rawMaxBytes.coerceAtMost(effectiveMaxReadBytes)
        val stream = withStateLock { if (closed) null else streams[handle] }
            ?: return NanoWasmHttpResponse(404)
        val chunk = stream.read(maxBytes)
        return if (chunk == null) NanoWasmHttpResponse(204) else NanoWasmHttpResponse(206, body = chunk)
    }

    private suspend fun closeResource(request: NanoWasmHttpRequest): NanoWasmHttpResponse {
        val handle = request.header(RESOURCE_HANDLE_HEADER)?.toIntOrNull() ?: return NanoWasmHttpResponse(400)
        val stream = withStateLock { streams.remove(handle) } ?: return NanoWasmHttpResponse(404)
        withContext(NonCancellable) {
            try { stream.close() } catch (_: Throwable) {}
        }
        return NanoWasmHttpResponse(204)
    }

    private fun NanoWasmHttpRequest.header(name: String): String? =
        headers.firstOrNull { it.name.equals(name, ignoreCase = true) }?.value

    private companion object {
        const val MAX_OPEN_SOCKETS: Int = 64
        const val MAX_OPEN_STREAMS: Int = 64
        const val MAX_NETWORK_TIMEOUT_MS: Long = 30_000L
        const val DEFAULT_MAX_READ_BYTES: Int = 1 * 1024 * 1024
    }
}

internal const val RESOURCE_SERVICE_URL: String = "nanowasm://resource"
internal const val RESOURCE_OPEN: String = "RESOURCE_OPEN"
internal const val RESOURCE_READ: String = "RESOURCE_READ"
internal const val RESOURCE_CLOSE: String = "RESOURCE_CLOSE"
internal const val RESOURCE_NAME_HEADER: String = "X-NanoWasm-Resource-Name"
internal const val RESOURCE_HANDLE_HEADER: String = "X-NanoWasm-Resource-Handle"
internal const val RESOURCE_MAX_BYTES_HEADER: String = "X-NanoWasm-Resource-Max-Bytes"
internal const val LOG_SERVICE_URL: String = "nanowasm://log"
internal const val LOG_WRITE: String = "LOG"
internal const val LOG_LEVEL_HEADER: String = "X-NanoWasm-Log-Level"
internal const val HOST_RESOURCE_SERVICE_URL: String = "nanowasm://host-resource"
internal const val HOST_RESOURCE_INVOKE: String = "RESOURCE_INVOKE"
internal const val HOST_RESOURCE_HANDLE_HEADER: String = "X-NanoWasm-Host-Resource-Handle"
internal const val HOST_RESOURCE_OPERATION_HEADER: String = "X-NanoWasm-Host-Resource-Operation"
internal const val KTOR_WASI_WEBSOCKET_URL: String = "ktor-wasi://websocket"
internal const val KTOR_WASI_SOCKET_URL: String = "ktor-wasi://socket"
internal const val KTOR_WASI_HEADER_URL: String = "X-Ktor-Wasi-Url"
const val KTOR_WASI_HEADER_PROXY: String = "X-Ktor-Wasi-Proxy"
internal const val KTOR_WASI_HEADER_HANDLE: String = "X-Ktor-Wasi-Handle"
internal const val KTOR_WASI_HEADER_FRAME_TYPE: String = "X-Ktor-Wasi-Frame-Type"
internal const val KTOR_WASI_HEADER_FIN: String = "X-Ktor-Wasi-Fin"
internal const val KTOR_WASI_HEADER_TIMEOUT_MS: String = "X-Ktor-Wasi-Timeout-Ms"
internal const val KTOR_WASI_HEADER_CLOSE_CODE: String = "X-Ktor-Wasi-Close-Code"
internal const val KTOR_WASI_HEADER_HOST: String = "X-Ktor-Wasi-Host"
internal const val KTOR_WASI_HEADER_PORT: String = "X-Ktor-Wasi-Port"
internal const val KTOR_WASI_HEADER_LOCAL_HOST: String = "X-Ktor-Wasi-Local-Host"
internal const val KTOR_WASI_HEADER_LOCAL_PORT: String = "X-Ktor-Wasi-Local-Port"
internal const val KTOR_WASI_HEADER_REMOTE_HOST: String = "X-Ktor-Wasi-Remote-Host"
internal const val KTOR_WASI_HEADER_REMOTE_PORT: String = "X-Ktor-Wasi-Remote-Port"
internal const val KTOR_WASI_HEADER_MAX_BYTES: String = "X-Ktor-Wasi-Max-Bytes"
internal const val KTOR_WASI_HEADER_NO_DELAY: String = "X-Ktor-Wasi-No-Delay"
internal const val KTOR_WASI_HEADER_KEEP_ALIVE: String = "X-Ktor-Wasi-Keep-Alive"
internal const val KTOR_WASI_HEADER_BACKLOG: String = "X-Ktor-Wasi-Backlog"
internal const val KTOR_WASI_HEADER_BROADCAST: String = "X-Ktor-Wasi-Broadcast"
internal const val KTOR_WASI_HEADER_REUSE_ADDRESS: String = "X-Ktor-Wasi-Reuse-Address"

data class NanoWasmExtensionStorage(
    val backingPath: String,
    val readOnly: Boolean = false,
    val maxBytes: Long = 64L * 1024L * 1024L,
    val maxEntries: Int = 4_096,
    val maxFileBytes: Long = 16L * 1024L * 1024L,
) {
    init {
        require(backingPath.isNotBlank()) { "backingPath must not be blank" }
    }

    internal fun toMount(): NanoWasmStorage = NanoWasmStorage(
        backingPath = backingPath,
        guestPath = "/extension",
        readOnly = readOnly,
        maxBytes = maxBytes,
        maxEntries = maxEntries,
        maxFileBytes = maxFileBytes,
    )
}

data class NanoWasmBundledExtension(
    val id: String,
    val name: String,
    val version: String,
    val apiVersion: Int,
    val contract: String,
    val wasmResourcePath: String,
    val manifestResourcePath: String,
)

suspend fun loadNanoWasmBundledRuntime(
    manifestResourcePath: String,
    readResource: suspend (path: String) -> ByteArray,
): NanoWasmRuntime {
    val prefix = manifestResourcePath.substringBeforeLast('/', missingDelimiterValue = "")
    val manifest = readResource(manifestResourcePath).decodeToString()
    return loadNanoWasmRuntime(manifest) { fileName ->
        readResource(if (prefix.isEmpty()) fileName else "$prefix/$fileName")
    }
}

suspend fun <T> NanoWasmBundledExtension.load(
    readResource: suspend (path: String) -> ByteArray,
    runtime: NanoWasmRuntime? = null,
    services: NanoWasmHostServices = NanoWasmHostServices(),
    limits: NanoWasmLimits = NanoWasmLimits(),
    expectedContract: String = contract,
    proxyFactory: (NanoWasmExtensionTransport) -> T,
): NanoWasmLoadedExtension<T> {
    val manifest = parseNanoWasmExtensionManifest(readResource(manifestResourcePath).decodeToString())
    require(manifest.id == id) { "extension manifest id mismatch: ${manifest.id} != $id" }
    require(manifest.name == name) { "extension manifest name mismatch: ${manifest.name} != $name" }
    require(manifest.version == version) { "extension manifest version mismatch: ${manifest.version} != $version" }
    require(manifest.apiVersion == apiVersion) {
        "extension manifest API version mismatch: ${manifest.apiVersion} != $apiVersion"
    }
    require(manifest.apiVersion == NANOWASM_EXTENSION_API_VERSION) {
        "unsupported NanoWasm extension API version ${manifest.apiVersion}; host supports $NANOWASM_EXTENSION_API_VERSION"
    }
    require(manifest.contract == expectedContract) {
        "extension contract mismatch: ${manifest.contract} != $expectedContract"
    }
    return loadNanoWasmExtension(
        wasm = readResource(wasmResourcePath),
        runtime = runtime,
        manifest = manifest,
        services = services,
        limits = limits,
        proxyFactory = proxyFactory,
    )
}

data class NanoWasmStorageNamespace(
    val guestRoot: String = "/extension",
) {
    val persistent: String get() = "$guestRoot/persistent"
    val cache: String get() = "$guestRoot/cache"
    val temporary: String get() = "$guestRoot/temporary"

    init {
        require(guestRoot.startsWith('/') && guestRoot != "/") { "guestRoot must be an absolute non-root path" }
    }
}

private const val EXTENSION_ON_LOAD_METHOD: Int = Int.MIN_VALUE
private const val EXTENSION_ON_UNLOAD_METHOD: Int = Int.MIN_VALUE + 1

@OptIn(ExperimentalAtomicApi::class)
class NanoWasmLoadedExtension<T> internal constructor(
    val api: T,
    val manifest: NanoWasmExtensionManifest?,
    private val transport: NanoWasmExtensionTransport,
    private val logger: NanoWasmExtensionLogger?,
) : AutoCloseable {
    private val shuttingDown = AtomicInt(0)
    private val closed = AtomicInt(0)

    val supportsPersistentResources: Boolean
        get() = transport.supportsPersistentResources

    fun remoteResource(handle: Long): NanoWasmRemoteResource = NanoWasmRemoteResource(transport, handle)
    val supportsConcurrentInvocations: Boolean
        get() = transport.supportsConcurrentInvocations

    fun remoteCallback(handle: Long): NanoWasmRemoteCallback = NanoWasmRemoteCallback(transport, handle)
    fun remoteStream(handle: Long): NanoWasmRemoteStream = NanoWasmRemoteStream(transport, handle)
    fun pauseExecutionDeadline(): AutoCloseable? = transport.pauseExecutionDeadline()

    suspend fun shutdown() {
        if (closed.load() != 0 || !shuttingDown.compareAndSet(0, 1)) return
        try {
            transport.invoke(EXTENSION_ON_UNLOAD_METHOD)
        } catch (cancelled: CancellationException) {
            throw cancelled
        } catch (failure: Throwable) {
            logger?.log(
                NanoWasmExtensionLogEvent(
                    manifest?.id,
                    NanoWasmExtensionLogEvent.Level.Warning,
                    "Extension onUnload failed",
                    failure,
                ),
            )
        } finally {
            withContext(NonCancellable) {
                if (transport is NanoWasmServiceAwareTransport) {
                    try { transport.closeHostServices() } catch (_: Throwable) {}
                }
                close()
            }
        }
    }

    override fun close() {
        shuttingDown.store(1)
        if (!closed.compareAndSet(0, 1)) return
        transport.close()
        logger?.log(
            NanoWasmExtensionLogEvent(
                manifest?.id,
                NanoWasmExtensionLogEvent.Level.Info,
                "Extension closed",
            ),
        )
    }
}

private fun validateNanoWasmExtensionCapabilities(
    manifest: NanoWasmExtensionManifest,
    services: NanoWasmHostServices,
) {
    val missing = manifest.capabilities.filterNot { capability ->
        when (capability) {
            NanoWasmExtensionCapability.Http -> services.http != null
            NanoWasmExtensionCapability.WebSockets -> services.webSocket != null
            NanoWasmExtensionCapability.Tcp,
            NanoWasmExtensionCapability.Udp -> services.sockets != null
            NanoWasmExtensionCapability.PersistentStorage,
            NanoWasmExtensionCapability.CacheStorage,
            NanoWasmExtensionCapability.TemporaryStorage -> services.storage != null
            NanoWasmExtensionCapability.Credentials ->
                (services.http != null || services.webSocket != null) && services.credentials != null
            NanoWasmExtensionCapability.Logging -> services.logger != null
            NanoWasmExtensionCapability.Streaming -> services.resources != null
            NanoWasmExtensionCapability.HostResources -> services.remoteResources != null
        }
    }
    require(missing.isEmpty()) {
        "extension ${manifest.id} requires host capabilities that were not granted: ${missing.joinToString()}"
    }
}

suspend fun <T> loadNanoWasmExtension(
    wasm: ByteArray,
    runtime: NanoWasmRuntime? = null,
    manifest: NanoWasmExtensionManifest? = null,
    services: NanoWasmHostServices = NanoWasmHostServices(),
    limits: NanoWasmLimits = NanoWasmLimits(),
    maxArgumentBytes: Int = limits.maxHostCallBytes,
    maxResultBytes: Int = 16 * 1024 * 1024,
    proxyFactory: (NanoWasmExtensionTransport) -> T,
): NanoWasmLoadedExtension<T> {
    manifest?.let {
        require(it.apiVersion == NANOWASM_EXTENSION_API_VERSION) {
            "unsupported NanoWasm extension API version ${it.apiVersion}; host supports $NANOWASM_EXTENSION_API_VERSION"
        }
        validateNanoWasmExtensionCapabilities(it, services)
    }
    services.logger?.log(
        NanoWasmExtensionLogEvent(
            manifest?.id,
            NanoWasmExtensionLogEvent.Level.Info,
            "Loading extension${manifest?.let { " ${it.name} ${it.version}" }.orEmpty()}",
        ),
    )
    val transport = createNanoWasmExtensionTransport(
        wasm = wasm,
        limits = limits,
        services = services,
        runtime = runtime,
        manifest = manifest,
        maxArgumentBytes = maxArgumentBytes,
        maxResultBytes = maxResultBytes,
    )
    return loadNanoWasmExtensionWithTransport(
        transport = transport,
        manifest = manifest,
        logger = services.logger,
        proxyFactory = proxyFactory,
    )
}

suspend fun <T> loadNanoWasmExtensionWithTransport(
    transport: NanoWasmExtensionTransport,
    manifest: NanoWasmExtensionManifest? = null,
    logger: NanoWasmExtensionLogger? = null,
    closeHostServices: (suspend () -> Unit)? = null,
    proxyFactory: (NanoWasmExtensionTransport) -> T,
): NanoWasmLoadedExtension<T> {
    val effectiveTransport = if (closeHostServices != null && transport !is NanoWasmServiceAwareTransport) {
        object : NanoWasmServiceAwareTransport, NanoWasmExtensionTransport by transport {
            override suspend fun closeHostServices() {
                closeHostServices.invoke()
            }
        }
    } else {
        transport
    }
    try {
        effectiveTransport.invoke(EXTENSION_ON_LOAD_METHOD)
    } catch (failure: Throwable) {
        effectiveTransport.close()
        logger?.log(
            NanoWasmExtensionLogEvent(
                manifest?.id,
                NanoWasmExtensionLogEvent.Level.Error,
                "Extension onLoad failed",
                failure,
            ),
        )
        throw failure
    }
    return NanoWasmLoadedExtension(proxyFactory(effectiveTransport), manifest, effectiveTransport, logger)
}

suspend fun <T, R> withNanoWasmExtension(
    wasm: ByteArray,
    runtime: NanoWasmRuntime? = null,
    manifest: NanoWasmExtensionManifest? = null,
    services: NanoWasmHostServices = NanoWasmHostServices(),
    limits: NanoWasmLimits = NanoWasmLimits(),
    proxyFactory: (NanoWasmExtensionTransport) -> T,
    block: suspend (T) -> R,
): R {
    val loaded = loadNanoWasmExtension(
        wasm = wasm,
        runtime = runtime,
        manifest = manifest,
        services = services,
        limits = limits,
        proxyFactory = proxyFactory,
    )
    return try {
        block(loaded.api)
    } finally {
        try {
            loaded.shutdown()
        } finally {
            loaded.close()
        }
    }
}

class NanoWasmByteStream internal constructor(
    private val readChunk: suspend (maxBytes: Int) -> ByteArray?,
    private val closeAction: () -> Unit = {},
) {
    suspend fun read(maxBytes: Int = 64 * 1024): ByteArray? {
        require(maxBytes > 0) { "maxBytes must be positive" }
        return readChunk(maxBytes)
    }

    fun close() {
        closeAction()
    }
}

fun nanowasmByteStream(
    readChunk: suspend (maxBytes: Int) -> ByteArray?,
    close: () -> Unit = {},
): NanoWasmByteStream = NanoWasmByteStream(readChunk, close)

fun ByteArray.asNanoWasmByteStream(): NanoWasmByteStream {
    var offset = 0
    return NanoWasmByteStream(
        readChunk = { maxBytes ->
            if (offset >= size) null else {
                val end = (offset + maxBytes).coerceAtMost(size)
                copyOfRange(offset, end).also { offset = end }
            }
        },
    )
}
