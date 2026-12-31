package dev.brahmkshatriya.nanowasm.worker

import dev.brahmkshatriya.nanowasm.NanoWasmExtensionStorage
import dev.brahmkshatriya.nanowasm.NanoWasmHttpHeader
import dev.brahmkshatriya.nanowasm.NanoWasmHttpRequest
import dev.brahmkshatriya.nanowasm.NanoWasmHttpResponse
import dev.brahmkshatriya.nanowasm.NanoWasmLimits

internal const val WORKER_FRAME_AUTH: Byte = 1
internal const val WORKER_FRAME_INIT: Byte = 2
internal const val WORKER_FRAME_INIT_OK: Byte = 3
internal const val WORKER_FRAME_INIT_ERROR: Byte = 4
internal const val WORKER_FRAME_GUEST_INVOKE: Byte = 5
internal const val WORKER_FRAME_GUEST_INVOKE_OK: Byte = 6
internal const val WORKER_FRAME_GUEST_INVOKE_ERROR: Byte = 7
internal const val WORKER_FRAME_HOST_HTTP: Byte = 8
internal const val WORKER_FRAME_HOST_HTTP_OK: Byte = 9
internal const val WORKER_FRAME_HOST_HTTP_ERROR: Byte = 10
internal const val WORKER_FRAME_SHUTDOWN: Byte = 11
internal const val WORKER_FRAME_SHUTDOWN_OK: Byte = 12
internal const val WORKER_FRAME_ZYGOTE_SPAWN: Byte = 13
internal const val WORKER_FRAME_ZYGOTE_SPAWN_OK: Byte = 14
internal const val WORKER_FRAME_ZYGOTE_SPAWN_ERROR: Byte = 15
internal const val WORKER_FRAME_DEADLINE_PAUSE: Byte = 16
internal const val WORKER_FRAME_DEADLINE_RESUME: Byte = 17
internal const val WORKER_FRAME_CANCEL: Byte = 18
internal const val WORKER_FRAME_ZYGOTE_KILL: Byte = 19
internal const val WORKER_FRAME_GUEST_INVOKE_UNBOUNDED: Byte = 20

internal const val WORKER_MAX_FRAME_PAYLOAD_BYTES: Int = 64 * 1024 * 1024
internal const val WORKER_MAX_ERROR_MESSAGE_CHARS: Int = 16 * 1024

internal const val HOST_ERROR_GENERIC: Byte = 0
internal const val HOST_ERROR_PERMISSION_DENIED: Byte = 1
internal const val HOST_ERROR_TIMEOUT: Byte = 2

internal class WorkerFrame(
    val type: Byte,
    val requestId: Int,
    val payload: ByteArray,
)

internal data class GuestInvokeErrorPayload(
    val remoteType: String,
    val message: String,
    val stackTrace: String?,
)

internal fun encodeWorkerInit(
    limits: NanoWasmLimits,
    maxResultBytes: Int,
    hasHttpServices: Boolean,
    storage: NanoWasmExtensionStorage?,
    wasmBytes: ByteArray,
): ByteArray {
    val backingBytes = storage?.backingPath?.encodeToByteArray()
    val guestBytes = if (storage != null) "/extension".encodeToByteArray() else null
    val storageSize = if (backingBytes != null && guestBytes != null) {
        4 + backingBytes.size + 4 + guestBytes.size + 1 + 8 + 4 + 8
    } else {
        0
    }
    val fixedHeader = 8 + 8 + 8 + 8 + 4 + 8 + 4 + 8 + 4 + 4 + 1 + 1
    val out = ByteArray(fixedHeader + storageSize + 4 + wasmBytes.size)
    var pos = 0
    putLongBE(out, pos, limits.maxMemoryBytes); pos += 8
    putLongBE(out, pos, limits.fuel); pos += 8
    putLongBE(out, pos, limits.maxExecutionMillis); pos += 8
    putLongBE(out, pos, limits.maxTableElements); pos += 8
    putIntBE(out, pos, limits.maxHostCallBytes); pos += 4
    putLongBE(out, pos, limits.maxOutputBytes); pos += 8
    putIntBE(out, pos, limits.maxHttpResponseBytes); pos += 4
    putLongBE(out, pos, limits.maxWasiPollMillis); pos += 8
    putIntBE(out, pos, limits.maxModuleBytes); pos += 4
    putIntBE(out, pos, maxResultBytes); pos += 4
    out[pos++] = if (hasHttpServices) 1 else 0
    out[pos++] = if (storage != null) 1 else 0
    if (storage != null && backingBytes != null && guestBytes != null) {
        pos = writeBytesField(out, pos, backingBytes)
        pos = writeBytesField(out, pos, guestBytes)
        out[pos++] = if (storage.readOnly) 1 else 0
        putLongBE(out, pos, storage.maxBytes); pos += 8
        putIntBE(out, pos, storage.maxEntries); pos += 4
        putLongBE(out, pos, storage.maxFileBytes); pos += 8
    }
    writeBytesField(out, pos, wasmBytes)
    return out
}

internal fun encodeGuestInvoke(methodId: Int, arguments: ByteArray): ByteArray {
    val out = ByteArray(8 + arguments.size)
    putIntBE(out, 0, methodId)
    putIntBE(out, 4, arguments.size)
    arguments.copyInto(out, destinationOffset = 8)
    return out
}

internal fun decodeGuestInvokeError(bytes: ByteArray): GuestInvokeErrorPayload {
    val reader = WorkerBinaryReader(bytes)
    val remoteType = reader.readString()
    val message = reader.readString()
    val hasStack = reader.readByte() != 0.toByte()
    val stack = if (hasStack) reader.readString() else null
    return GuestInvokeErrorPayload(remoteType = remoteType, message = message, stackTrace = stack)
}

internal fun decodeHostHttpRequest(bytes: ByteArray): NanoWasmHttpRequest {
    val reader = WorkerBinaryReader(bytes)
    val method = reader.readString()
    val url = reader.readString()
    val headerCount = reader.readInt()
    val headers = ArrayList<NanoWasmHttpHeader>(headerCount.coerceAtLeast(0))
    repeat(headerCount) {
        headers += NanoWasmHttpHeader(reader.readString(), reader.readString())
    }
    val body = reader.readBytes()
    return NanoWasmHttpRequest(method = method, url = url, headers = headers, body = body)
}

internal fun encodeHostHttpResponse(response: NanoWasmHttpResponse): ByteArray {
    val headerNames = response.headers.map { it.name.encodeToByteArray() }
    val headerValues = response.headers.map { it.value.encodeToByteArray() }
    var headersSize = 0
    for (i in headerNames.indices) {
        headersSize += 4 + headerNames[i].size + 4 + headerValues[i].size
    }
    val out = ByteArray(4 + 4 + headersSize + 4 + response.body.size)
    var pos = 0
    putIntBE(out, pos, response.statusCode); pos += 4
    putIntBE(out, pos, headerNames.size); pos += 4
    for (i in headerNames.indices) {
        pos = writeBytesField(out, pos, headerNames[i])
        pos = writeBytesField(out, pos, headerValues[i])
    }
    writeBytesField(out, pos, response.body)
    return out
}

internal fun encodeHostHttpError(kind: Byte, message: String): ByteArray {
    val bounded = if (message.length > WORKER_MAX_ERROR_MESSAGE_CHARS) {
        message.substring(0, WORKER_MAX_ERROR_MESSAGE_CHARS)
    } else {
        message
    }
    val msgBytes = bounded.encodeToByteArray()
    val out = ByteArray(1 + 4 + msgBytes.size)
    out[0] = kind
    writeBytesField(out, 1, msgBytes)
    return out
}

internal fun encodeZygoteKill(pid: Long, force: Boolean): ByteArray {
    val out = ByteArray(9)
    putLongBE(out, 0, pid)
    out[8] = if (force) 1 else 0
    return out
}

internal fun encodeZygoteSpawn(
    workerPort: Int,
    workerToken: String,
    extensionName: String,
    extensionId: String,
): ByteArray {
    val tokBytes = workerToken.encodeToByteArray()
    val nameBytes = extensionName.encodeToByteArray()
    val idBytes = extensionId.encodeToByteArray()
    val out = ByteArray(4 + 4 + tokBytes.size + 4 + nameBytes.size + 4 + idBytes.size)
    var pos = 0
    putIntBE(out, pos, workerPort); pos += 4
    pos = writeBytesField(out, pos, tokBytes)
    pos = writeBytesField(out, pos, nameBytes)
    writeBytesField(out, pos, idBytes)
    return out
}

internal fun decodeZygoteSpawnOk(bytes: ByteArray): Long = WorkerBinaryReader(bytes).readLong()

private class WorkerBinaryReader(private val data: ByteArray) {
    private var pos: Int = 0

    fun readByte(): Byte {
        check(pos + 1 <= data.size) { "Unexpected EOF in worker frame" }
        return data[pos++]
    }

    fun readInt(): Int {
        check(pos + 4 <= data.size) { "Unexpected EOF reading Int in worker frame" }
        val value = getIntBE(data, pos)
        pos += 4
        return value
    }

    fun readLong(): Long {
        check(pos + 8 <= data.size) { "Unexpected EOF reading Long in worker frame" }
        val value = getLongBE(data, pos)
        pos += 8
        return value
    }

    fun readBytes(): ByteArray {
        val len = readInt()
        check(len >= 0 && pos + len <= data.size) { "Invalid field length $len in worker frame" }
        val slice = data.copyOfRange(pos, pos + len)
        pos += len
        return slice
    }

    fun readString(): String = readBytes().decodeToString()

    private fun getIntBE(buf: ByteArray, offset: Int): Int =
        ((buf[offset].toInt() and 0xFF) shl 24) or
            ((buf[offset + 1].toInt() and 0xFF) shl 16) or
            ((buf[offset + 2].toInt() and 0xFF) shl 8) or
            (buf[offset + 3].toInt() and 0xFF)

    private fun getLongBE(buf: ByteArray, offset: Int): Long =
        (getIntBE(buf, offset).toLong() shl 32) or (getIntBE(buf, offset + 4).toLong() and 0xFFFF_FFFFL)
}

private fun writeBytesField(out: ByteArray, offset: Int, bytes: ByteArray): Int {
    putIntBE(out, offset, bytes.size)
    bytes.copyInto(out, destinationOffset = offset + 4)
    return offset + 4 + bytes.size
}

private fun putIntBE(buf: ByteArray, offset: Int, value: Int) {
    buf[offset] = (value ushr 24).toByte()
    buf[offset + 1] = (value ushr 16).toByte()
    buf[offset + 2] = (value ushr 8).toByte()
    buf[offset + 3] = value.toByte()
}

private fun putLongBE(buf: ByteArray, offset: Int, value: Long) {
    putIntBE(buf, offset, (value ushr 32).toInt())
    putIntBE(buf, offset + 4, value.toInt())
}
