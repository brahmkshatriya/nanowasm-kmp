package dev.brahmkshatriya.nanowasm

import kotlinx.coroutines.CancellationException

class NanoWasmPermissionDeniedException(
    message: String,
    cause: Throwable? = null,
) : RuntimeException(message, cause)

class NanoWasmTimeoutException(
    message: String,
    cause: Throwable? = null,
) : RuntimeException(message, cause)

/**
 * Cooperative cancellation signal used when a lower-priority background extension call (such as
 * lazy artwork resolution) is preempted by a foreground user or playback call. Lets any tiny
 * active Wasm poll turn finish cleanly before cancelling the guest coroutine at the poll boundary.
 */
open class NanoWasmCooperativeCancelException(
    message: String = "NanoWasm call cooperatively preempted",
) : CancellationException(message)

sealed interface NanoWasmReceiveResult<out T> {
    data class Value<out T>(val value: T) : NanoWasmReceiveResult<T>
    data object Closed : NanoWasmReceiveResult<Nothing>
    data object Timeout : NanoWasmReceiveResult<Nothing>
}

enum class NanoWasmWebSocketFrameType {
    Text,
    Binary,
    Close,
    Ping,
    Pong,
}

data class NanoWasmWebSocketFrame(
    val type: NanoWasmWebSocketFrameType,
    val data: ByteArray = ByteArray(0),
    val fin: Boolean = true,
) {
    override fun equals(other: Any?): Boolean =
        this === other || (other is NanoWasmWebSocketFrame && type == other.type && fin == other.fin && data.contentEquals(other.data))

    override fun hashCode(): Int {
        var result = type.hashCode()
        result = 31 * result + fin.hashCode()
        result = 31 * result + data.contentHashCode()
        return result
    }
}

data class NanoWasmWebSocketConnectRequest(
    val url: String,
    val headers: List<NanoWasmHttpHeader> = emptyList(),
    val proxyUrl: String? = null,
)

data class NanoWasmWebSocketConnectResponse(
    val session: NanoWasmWebSocketSession,
    val responseHeaders: List<NanoWasmHttpHeader> = emptyList(),
)

interface NanoWasmWebSocketSession {
    suspend fun send(frame: NanoWasmWebSocketFrame)
    suspend fun receive(timeoutMs: Long): NanoWasmReceiveResult<NanoWasmWebSocketFrame>
    suspend fun close(code: Short = 1000, reason: String = "")
    fun closeNow() {}
}

fun interface NanoWasmWebSocketHandler {
    suspend fun connect(request: NanoWasmWebSocketConnectRequest): NanoWasmWebSocketConnectResponse
}

data class NanoWasmSocketAddress(
    val host: String,
    val port: Int,
)

data class NanoWasmUdpDatagram(
    val host: String,
    val port: Int,
    val data: ByteArray,
) {
    override fun equals(other: Any?): Boolean =
        this === other || (other is NanoWasmUdpDatagram && host == other.host && port == other.port && data.contentEquals(other.data))

    override fun hashCode(): Int {
        var result = host.hashCode()
        result = 31 * result + port
        result = 31 * result + data.contentHashCode()
        return result
    }
}

interface NanoWasmTcpSocket {
    val localAddress: NanoWasmSocketAddress
    val remoteAddress: NanoWasmSocketAddress
    suspend fun read(maxBytes: Int, timeoutMs: Long): NanoWasmReceiveResult<ByteArray>
    suspend fun write(bytes: ByteArray)
    suspend fun close()
    fun closeNow() {}
}

interface NanoWasmTcpServerSocket {
    val localAddress: NanoWasmSocketAddress
    suspend fun accept(timeoutMs: Long): NanoWasmReceiveResult<NanoWasmTcpSocket>
    suspend fun close()
    fun closeNow() {}
}

interface NanoWasmUdpSocket {
    val localAddress: NanoWasmSocketAddress
    val remoteAddress: NanoWasmSocketAddress?
    suspend fun send(host: String, port: Int, data: ByteArray)
    suspend fun receive(timeoutMs: Long): NanoWasmReceiveResult<NanoWasmUdpDatagram>
    suspend fun close()
    fun closeNow() {}
}

interface NanoWasmSocketHandler {
    suspend fun connectTcp(
        host: String,
        port: Int,
        timeoutMs: Long? = null,
        noDelay: Boolean = true,
        keepAlive: Boolean? = null,
    ): NanoWasmTcpSocket {
        throw UnsupportedOperationException("TCP sockets are not supported on this host")
    }

    suspend fun bindTcp(
        localHost: String,
        localPort: Int,
        backlog: Int = 511,
        reuseAddress: Boolean = false,
    ): NanoWasmTcpServerSocket {
        throw UnsupportedOperationException("TCP server bind is not supported on this host")
    }

    suspend fun bindUdp(
        localHost: String,
        localPort: Int,
        broadcast: Boolean = false,
        reuseAddress: Boolean = false,
    ): NanoWasmUdpSocket {
        throw UnsupportedOperationException("UDP sockets are not supported on this host")
    }

    suspend fun connectUdp(
        host: String,
        port: Int,
        localHost: String? = null,
        localPort: Int = 0,
        broadcast: Boolean = false,
        reuseAddress: Boolean = false,
    ): NanoWasmUdpSocket {
        throw UnsupportedOperationException("UDP sockets are not supported on this host")
    }
}
