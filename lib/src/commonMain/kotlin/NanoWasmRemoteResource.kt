package dev.brahmkshatriya.nanowasm

import kotlin.concurrent.atomics.AtomicBoolean
import kotlin.concurrent.atomics.ExperimentalAtomicApi
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.withContext

internal const val EXTENSION_RESOURCE_METHOD_ID: Int = Int.MIN_VALUE + 2

object NanoWasmRemoteResourceOperation {
    const val RELEASE: Int = -1
    const val CALL: Int = 1
    const val NEXT: Int = 2
}

@OptIn(ExperimentalAtomicApi::class)
class NanoWasmRemoteResource(
    private val transport: NanoWasmExtensionTransport,
    val handle: Long,
) {
    init {
        require(transport.supportsPersistentResources) {
            "this NanoWasm transport does not preserve guest resources across invocations"
        }
    }

    private val released = AtomicBoolean(false)

    suspend fun invoke(operation: Int, payload: ByteArray = ByteArray(0)): ByteArray {
        check(!released.load()) { "remote resource has been released" }
        return transport.invoke(EXTENSION_RESOURCE_METHOD_ID, encodeRequest(operation, payload))
    }

    fun invokeSync(operation: Int, payload: ByteArray = ByteArray(0)): ByteArray {
        check(!released.load()) { "remote resource has been released" }
        return transport.invokeSync(EXTENSION_RESOURCE_METHOD_ID, encodeRequest(operation, payload))
    }

    suspend fun release() {
        if (!released.compareAndSet(expectedValue = false, newValue = true)) return
        withContext(NonCancellable) {
            transport.invoke(
                EXTENSION_RESOURCE_METHOD_ID,
                encodeRequest(NanoWasmRemoteResourceOperation.RELEASE, ByteArray(0)),
            )
        }
    }

    private fun encodeRequest(operation: Int, payload: ByteArray): ByteArray = ByteArray(12 + payload.size).also { out ->
        repeat(8) { index -> out[index] = (handle ushr (index * 8)).toByte() }
        out[8] = operation.toByte()
        out[9] = (operation ushr 8).toByte()
        out[10] = (operation ushr 16).toByte()
        out[11] = (operation ushr 24).toByte()
        payload.copyInto(out, 12)
    }
}

class NanoWasmRemoteCallback(
    transport: NanoWasmExtensionTransport,
    handle: Long,
) {
    private val resource = NanoWasmRemoteResource(transport, handle)

    suspend fun invoke(payload: ByteArray = ByteArray(0)): ByteArray =
        resource.invoke(NanoWasmRemoteResourceOperation.CALL, payload)

    suspend fun release(): Unit = resource.release()
}

class NanoWasmRemoteStream(
    transport: NanoWasmExtensionTransport,
    handle: Long,
) {
    private val resource = NanoWasmRemoteResource(transport, handle)

    suspend fun next(): ByteArray? {
        val response = resource.invoke(NanoWasmRemoteResourceOperation.NEXT)
        require(response.isNotEmpty()) { "invalid remote stream response" }
        return when (response[0].toInt()) {
            0 -> {
                require(response.size == 1) { "trailing bytes after remote stream end marker" }
                null
            }
            1 -> response.copyOfRange(1, response.size)
            else -> error("invalid remote stream state: ${response[0].toInt()}")
        }
    }

    fun asFlow(): Flow<ByteArray> = flow {
        try {
            while (true) {
                val item = next() ?: break
                emit(item)
            }
        } finally {
            release()
        }
    }

    suspend fun release(): Unit = resource.release()
}
