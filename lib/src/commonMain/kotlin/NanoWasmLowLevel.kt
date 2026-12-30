package dev.brahmkshatriya.nanowasm

import kotlin.concurrent.atomics.AtomicInt
import kotlin.concurrent.atomics.ExperimentalAtomicApi

enum class WasmValueType {
    I32,
    I64,
    F32,
    F64,
}

sealed interface WasmValue {
    val type: WasmValueType

    data class I32(val value: Int) : WasmValue {
        override val type: WasmValueType = WasmValueType.I32
    }

    data class I64(val value: Long) : WasmValue {
        override val type: WasmValueType = WasmValueType.I64
    }

    data class F32(val value: Float) : WasmValue {
        override val type: WasmValueType = WasmValueType.F32
    }

    data class F64(val value: Double) : WasmValue {
        override val type: WasmValueType = WasmValueType.F64
    }
}

data class NanoWasmFunctionType(
    val parameters: List<WasmValueType> = emptyList(),
    val results: List<WasmValueType> = emptyList(),
)

class NanoWasmCallerMemory internal constructor(
    private val readBlock: (String, Int, Int) -> ByteArray,
    private val writeBlock: (String, Int, ByteArray) -> Unit,
    private val sizeBlock: (String) -> Int,
) {
    fun size(exportName: String = "memory"): Int = sizeBlock(exportName)

    fun read(offset: Int, length: Int, exportName: String = "memory"): ByteArray {
        require(offset >= 0) { "offset must be >= 0" }
        require(length >= 0) { "length must be >= 0" }
        return readBlock(exportName, offset, length)
    }

    fun write(offset: Int, bytes: ByteArray, exportName: String = "memory") {
        require(offset >= 0) { "offset must be >= 0" }
        writeBlock(exportName, offset, bytes)
    }
}

class NanoWasmHostCall internal constructor(
    val arguments: List<WasmValue>,
    val memory: NanoWasmCallerMemory,
)

fun interface NanoWasmHostCallback {
    fun invoke(call: NanoWasmHostCall): List<WasmValue>
}

data class NanoWasmHostFunction(
    val module: String,
    val name: String,
    val type: NanoWasmFunctionType,
    val callback: NanoWasmHostCallback,
) {
    init {
        require(module.isNotBlank()) { "host import module must not be blank" }
        require(name.isNotBlank()) { "host import name must not be blank" }
        require('\u0000' !in module) { "host import module must not contain NUL" }
        require('\u0000' !in name) { "host import name must not contain NUL" }
    }
}

data class NanoWasmImports(
    val functions: List<NanoWasmHostFunction>,
) {
    init {
        val names = functions.map { it.module to it.name }
        require(names.distinct().size == names.size) { "host import names must be unique" }
    }

    companion object {
        val Empty: NanoWasmImports = NanoWasmImports(emptyList())
    }
}

class NanoWasmImportsBuilder {
    private val functions = mutableListOf<NanoWasmHostFunction>()

    fun function(
        module: String,
        name: String,
        parameters: List<WasmValueType> = emptyList(),
        results: List<WasmValueType> = emptyList(),
        callback: NanoWasmHostCallback,
    ) {
        functions += NanoWasmHostFunction(
            module = module,
            name = name,
            type = NanoWasmFunctionType(parameters, results),
            callback = callback,
        )
    }

    internal fun build(): NanoWasmImports = NanoWasmImports(functions.toList())
}

fun nanowasmImports(block: NanoWasmImportsBuilder.() -> Unit): NanoWasmImports =
    NanoWasmImportsBuilder().apply(block).build()

internal fun validateWasmValues(
    values: List<WasmValue>,
    expected: List<WasmValueType>,
    label: String,
) {
    require(values.size == expected.size) {
        "$label count mismatch: expected ${expected.size}, got ${values.size}"
    }
    values.forEachIndexed { index, value ->
        require(value.type == expected[index]) {
            "$label[$index] type mismatch: expected ${expected[index]}, got ${value.type}"
        }
    }
}

@OptIn(ExperimentalAtomicApi::class)
class NanoWasmFunction internal constructor(
    val type: NanoWasmFunctionType,
    private val platform: PlatformNanoWasmFunction,
    private val ownerBeginUse: () -> Unit,
    private val ownerEndUse: () -> Unit,
) {
    private val activeUses = AtomicInt(0)
    private val closing = AtomicInt(0)
    private val platformClosed = AtomicInt(0)

    fun call(arguments: List<WasmValue> = emptyList()): List<WasmValue> {
        validateWasmValues(arguments, type.parameters, "argument")
        beginUse()
        try {
            val results = platform.call(arguments)
            validateWasmValues(results, type.results, "result")
            return results
        } finally {
            endUse()
        }
    }

    operator fun invoke(vararg arguments: WasmValue): List<WasmValue> =
        call(arguments.toList())

    internal fun closeInternal() {
        if (!closing.compareAndSet(0, 1)) return
        if (activeUses.load() == 0) closePlatformOnce()
    }

    private fun beginUse() {
        check(closing.load() == 0) { "NanoWasm function is closed" }
        check(activeUses.addAndFetch(1) > 0) { "NanoWasm function lifecycle overflow" }
        if (closing.load() != 0) {
            finishFunctionUse()
            error("NanoWasm function is closed")
        }
        try {
            ownerBeginUse()
        } catch (throwable: Throwable) {
            finishFunctionUse()
            throw throwable
        }
    }

    private fun endUse() {
        finishFunctionUse()
        ownerEndUse()
    }

    private fun finishFunctionUse() {
        val remaining = activeUses.addAndFetch(-1)
        check(remaining >= 0) { "NanoWasm function lifecycle underflow" }
        if (remaining == 0 && closing.load() != 0) closePlatformOnce()
    }

    private fun closePlatformOnce() {
        if (platformClosed.compareAndSet(0, 1)) platform.close()
    }
}

class NanoWasmMemory internal constructor(
    private val platform: PlatformNanoWasmMemory,
    private val ownerBeginUse: () -> Unit,
    private val ownerEndUse: () -> Unit,
) {
    val size: Int
        get() = use { platform.size() }

    fun read(offset: Int, length: Int): ByteArray {
        require(offset >= 0) { "offset must be >= 0" }
        require(length >= 0) { "length must be >= 0" }
        return use { platform.read(offset, length) }
    }

    fun readInto(
        offset: Int,
        destination: ByteArray,
        destinationOffset: Int = 0,
        length: Int = destination.size - destinationOffset,
    ) {
        require(offset >= 0) { "offset must be >= 0" }
        require(destinationOffset >= 0 && length >= 0 && destinationOffset <= destination.size - length) {
            "destination range is out of bounds: offset=$destinationOffset, length=$length, size=${destination.size}"
        }
        use { platform.readInto(offset, destination, destinationOffset, length) }
    }

    fun write(offset: Int, bytes: ByteArray) {
        require(offset >= 0) { "offset must be >= 0" }
        use { platform.write(offset, bytes) }
    }

    fun writeFrom(
        offset: Int,
        source: ByteArray,
        sourceOffset: Int = 0,
        length: Int = source.size - sourceOffset,
    ) {
        require(offset >= 0) { "offset must be >= 0" }
        require(sourceOffset >= 0 && length >= 0 && sourceOffset <= source.size - length) {
            "source range is out of bounds: offset=$sourceOffset, length=$length, size=${source.size}"
        }
        use { platform.writeFrom(offset, source, sourceOffset, length) }
    }

    fun readUtf8(offset: Int, length: Int): String = read(offset, length).decodeToString()

    fun writeUtf8(offset: Int, value: String): Int {
        val bytes = value.encodeToByteArray()
        write(offset, bytes)
        return bytes.size
    }

    private inline fun <T> use(block: () -> T): T {
        ownerBeginUse()
        try {
            return block()
        } finally {
            ownerEndUse()
        }
    }
}

internal interface PlatformNanoWasmFunction {
    fun call(arguments: List<WasmValue>): List<WasmValue>
    fun close()
}

internal interface PlatformNanoWasmMemory {
    fun size(): Int
    fun read(offset: Int, length: Int): ByteArray
    fun readInto(offset: Int, destination: ByteArray, destinationOffset: Int, length: Int)
    fun write(offset: Int, bytes: ByteArray)
    fun writeFrom(offset: Int, source: ByteArray, sourceOffset: Int, length: Int)
}
