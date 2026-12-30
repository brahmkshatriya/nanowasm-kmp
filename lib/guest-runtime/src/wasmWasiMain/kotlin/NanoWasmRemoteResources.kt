package dev.brahmkshatriya.nanowasm.extension

import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.withContext

/** Handler stored in the guest and addressed by an opaque host-visible handle. */
fun interface NanoWasmGuestResourceHandler {
    suspend fun invoke(operation: Int, payload: ByteArray): ByteArray
}

private data class GuestResourceEntry(
    val handler: NanoWasmGuestResourceHandler,
    val close: suspend () -> Unit,
)

/**
 * Registry for behavior that cannot be copied across the Wasm boundary.
 */
object ExtensionRemoteResources {
    private const val MAX_RESOURCES: Int = 4096
    private val resources = mutableMapOf<Long, GuestResourceEntry>()
    private var nextHandle: Long = 1L

    fun register(
        handler: NanoWasmGuestResourceHandler,
        close: suspend () -> Unit = {},
    ): Long {
        require(resources.size < MAX_RESOURCES) {
            "guest resource limit exceeded: $MAX_RESOURCES"
        }
        check(nextHandle > 0L) { "guest resource handle space exhausted" }
        val handle = nextHandle++
        resources[handle] = GuestResourceEntry(handler, close)
        return handle
    }

    fun registerCallback(callback: suspend (ByteArray) -> ByteArray): Long =
        register(
            handler = { operation, payload ->
                require(operation == NanoWasmRemoteResourceOperation.CALL) {
                    "unsupported callback resource operation: $operation"
                }
                callback(payload)
            },
        )

    fun registerStream(
        next: suspend () -> ByteArray?,
        close: suspend () -> Unit = {},
    ): Long = register(
        handler = { operation, _ ->
            require(operation == NanoWasmRemoteResourceOperation.NEXT) {
                "unsupported stream resource operation: $operation"
            }
            val item = next()
            if (item == null) byteArrayOf(0) else byteArrayOf(1) + item
        },
        close = close,
    )

    suspend fun dispatch(bytes: ByteArray): ByteArray {
        require(bytes.size >= 12) { "truncated guest resource request" }
        val handle = bytes.readLongLe(0)
        val operation = bytes.readIntLe(8)
        if (operation == NanoWasmRemoteResourceOperation.RELEASE) {
            resources.remove(handle)?.close?.invoke()
            return ByteArray(0)
        }
        val entry = resources[handle] ?: error("unknown guest resource handle: $handle")
        return entry.handler.invoke(operation, bytes.copyOfRange(12, bytes.size))
    }

    suspend fun clear() {
        val entries = resources.values.toList()
        resources.clear()
        withContext(NonCancellable) {
            entries.forEach { entry ->
                try {
                    entry.close()
                } catch (_: Throwable) {
                }
            }
        }
    }
}

/** Standard operations understood by the generic guest resource helpers. */
object NanoWasmRemoteResourceOperation {
    const val RELEASE: Int = -1
    const val CALL: Int = 1
    const val NEXT: Int = 2
}

private fun ByteArray.readIntLe(offset: Int): Int =
    (this[offset].toInt() and 0xff) or
        ((this[offset + 1].toInt() and 0xff) shl 8) or
        ((this[offset + 2].toInt() and 0xff) shl 16) or
        ((this[offset + 3].toInt() and 0xff) shl 24)

private fun ByteArray.readLongLe(offset: Int): Long {
    var result = 0L
    repeat(8) { index -> result = result or ((this[offset + index].toLong() and 0xffL) shl (index * 8)) }
    return result
}
