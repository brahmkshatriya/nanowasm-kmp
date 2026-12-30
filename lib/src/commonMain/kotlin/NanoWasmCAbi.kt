package dev.brahmkshatriya.nanowasm

data class NanoWasmPointerLength(
    val pointer: Int,
    val length: Int,
) {
    init {
        require(pointer >= 0) { "pointer must be >= 0" }
        require(length >= 0) { "length must be >= 0" }
    }

    fun arguments(): List<WasmValue> =
        listOf(WasmValue.I32(pointer), WasmValue.I32(length))
}

class NanoWasmCAllocation internal constructor(
    val pointer: Int,
    val length: Int,
    val allocatedBytes: Int,
) {
    val region: NanoWasmPointerLength
        get() = NanoWasmPointerLength(pointer, length)

    fun arguments(): List<WasmValue> = region.arguments()
}

sealed interface NanoWasmCDeallocator {
    data object None : NanoWasmCDeallocator
    data class Pointer(val exportName: String = "free") : NanoWasmCDeallocator
    data class PointerLength(val exportName: String = "free") : NanoWasmCDeallocator
}

enum class NanoWasmPointerLengthPacking {
    PointerHighLengthLow,
    LengthHighPointerLow,
}

data class NanoWasmCAbiConfig(
    val memoryExport: String = "memory",
    val allocatorExport: String? = "alloc",
    val deallocator: NanoWasmCDeallocator = NanoWasmCDeallocator.None,
    val maxCStringBytes: Int = 1024 * 1024,
) {
    init {
        require(memoryExport.isNotBlank()) { "memoryExport must not be blank" }
        allocatorExport?.let { require(it.isNotBlank()) { "allocatorExport must not be blank" } }
        require(maxCStringBytes > 0) { "maxCStringBytes must be > 0" }
    }
}

class NanoWasmCAbi internal constructor(
    private val instance: NanoWasmInstance,
    val config: NanoWasmCAbiConfig,
) {
    val memory: NanoWasmMemory
        get() = instance.memory(config.memoryExport)

    fun allocate(length: Int): NanoWasmCAllocation {
        require(length >= 0) { "length must be >= 0" }
        return allocateExact(logicalLength = length, allocatedBytes = maxOf(1, length))
    }

    fun writeBytes(bytes: ByteArray): NanoWasmCAllocation =
        allocate(bytes.size).also { allocation ->
            if (bytes.isNotEmpty()) memory.write(allocation.pointer, bytes)
        }

    fun writeUtf8(value: String): NanoWasmCAllocation = writeBytes(value.encodeToByteArray())

    fun writeCString(value: String): NanoWasmCAllocation {
        require('\u0000' !in value) { "C strings must not contain embedded NUL characters" }
        val bytes = value.encodeToByteArray()
        val allocation = allocateExact(logicalLength = bytes.size, allocatedBytes = bytes.size + 1)
        if (bytes.isNotEmpty()) memory.write(allocation.pointer, bytes)
        memory.write(allocation.pointer + bytes.size, byteArrayOf(0))
        return allocation
    }

    fun readBytes(region: NanoWasmPointerLength): ByteArray = memory.read(region.pointer, region.length)
    fun readBytes(pointer: Int, length: Int): ByteArray = readBytes(NanoWasmPointerLength(pointer, length))
    fun readUtf8(region: NanoWasmPointerLength): String = memory.readUtf8(region.pointer, region.length)
    fun readUtf8(pointer: Int, length: Int): String = readUtf8(NanoWasmPointerLength(pointer, length))

    fun readCString(pointer: Int, maxBytes: Int = config.maxCStringBytes): String =
        readCStringBytes(pointer, maxBytes, memory.size, memory::read).decodeToString()

    fun readNullableCString(pointer: Int, maxBytes: Int = config.maxCStringBytes): String? =
        if (pointer == 0) null else readCString(pointer, maxBytes)

    fun release(allocation: NanoWasmCAllocation) {
        when (val deallocator = config.deallocator) {
            NanoWasmCDeallocator.None -> Unit
            is NanoWasmCDeallocator.Pointer -> instance.call(
                exportName = deallocator.exportName,
                type = FREE_POINTER_TYPE,
                arguments = listOf(WasmValue.I32(allocation.pointer)),
            )
            is NanoWasmCDeallocator.PointerLength -> instance.call(
                exportName = deallocator.exportName,
                type = FREE_POINTER_LENGTH_TYPE,
                arguments = listOf(
                    WasmValue.I32(allocation.pointer),
                    WasmValue.I32(allocation.allocatedBytes),
                ),
            )
        }
    }

    fun <T> withBytes(bytes: ByteArray, block: (NanoWasmCAllocation) -> T): T =
        withAllocation(writeBytes(bytes), block)

    fun <T> withUtf8(value: String, block: (NanoWasmCAllocation) -> T): T =
        withAllocation(writeUtf8(value), block)

    fun <T> withCString(value: String, block: (NanoWasmCAllocation) -> T): T =
        withAllocation(writeCString(value), block)

    fun nullableRegion(allocation: NanoWasmCAllocation?): NanoWasmPointerLength =
        allocation?.region ?: NanoWasmPointerLength(0, 0)

    fun pack(
        region: NanoWasmPointerLength,
        packing: NanoWasmPointerLengthPacking = NanoWasmPointerLengthPacking.PointerHighLengthLow,
    ): Long {
        val pointer = region.pointer.toUInt().toULong()
        val length = region.length.toUInt().toULong()
        val bits = when (packing) {
            NanoWasmPointerLengthPacking.PointerHighLengthLow -> (pointer shl 32) or length
            NanoWasmPointerLengthPacking.LengthHighPointerLow -> (length shl 32) or pointer
        }
        return bits.toLong()
    }

    fun pack(
        allocation: NanoWasmCAllocation,
        packing: NanoWasmPointerLengthPacking = NanoWasmPointerLengthPacking.PointerHighLengthLow,
    ): Long = pack(allocation.region, packing)

    fun unpack(
        packed: Long,
        packing: NanoWasmPointerLengthPacking = NanoWasmPointerLengthPacking.PointerHighLengthLow,
    ): NanoWasmPointerLength {
        val bits = packed.toULong()
        val high = (bits shr 32).toUInt()
        val low = bits.toUInt()
        val pair = when (packing) {
            NanoWasmPointerLengthPacking.PointerHighLengthLow -> high to low
            NanoWasmPointerLengthPacking.LengthHighPointerLow -> low to high
        }
        val pointer = pair.first
        val length = pair.second
        require(pointer <= Int.MAX_VALUE.toUInt()) {
            "Packed pointer does not fit the host Int memory API: $pointer"
        }
        require(length <= Int.MAX_VALUE.toUInt()) {
            "Packed length does not fit the host Int memory API: $length"
        }
        return NanoWasmPointerLength(pointer.toInt(), length.toInt())
    }

    fun unpack(
        value: WasmValue.I64,
        packing: NanoWasmPointerLengthPacking = NanoWasmPointerLengthPacking.PointerHighLengthLow,
    ): NanoWasmPointerLength = unpack(value.value, packing)

    fun readPackedBytes(
        packed: Long,
        packing: NanoWasmPointerLengthPacking = NanoWasmPointerLengthPacking.PointerHighLengthLow,
    ): ByteArray = readBytes(unpack(packed, packing))

    fun readPackedUtf8(
        packed: Long,
        packing: NanoWasmPointerLengthPacking = NanoWasmPointerLengthPacking.PointerHighLengthLow,
    ): String = readUtf8(unpack(packed, packing))

    fun readNullablePackedUtf8(
        packed: Long,
        packing: NanoWasmPointerLengthPacking = NanoWasmPointerLengthPacking.PointerHighLengthLow,
    ): String? = if (packed == 0L) null else readPackedUtf8(packed, packing)

    fun writeIntArray(values: IntArray): NanoWasmCAllocation = writeBytes(values.toLittleEndianBytes())
    fun readIntArray(pointer: Int, count: Int): IntArray =
        readBytes(pointer, checkedByteSize(count, 4)).toIntArrayLittleEndian()

    fun writeLongArray(values: LongArray): NanoWasmCAllocation = writeBytes(values.toLittleEndianBytes())
    fun readLongArray(pointer: Int, count: Int): LongArray =
        readBytes(pointer, checkedByteSize(count, 8)).toLongArrayLittleEndian()

    fun writeFloatArray(values: FloatArray): NanoWasmCAllocation =
        writeIntArray(IntArray(values.size) { values[it].toBits() })

    fun readFloatArray(pointer: Int, count: Int): FloatArray {
        val bits = readIntArray(pointer, count)
        return FloatArray(bits.size) { Float.fromBits(bits[it]) }
    }

    fun writeDoubleArray(values: DoubleArray): NanoWasmCAllocation =
        writeLongArray(LongArray(values.size) { values[it].toBits() })

    fun readDoubleArray(pointer: Int, count: Int): DoubleArray {
        val bits = readLongArray(pointer, count)
        return DoubleArray(bits.size) { Double.fromBits(bits[it]) }
    }

    private fun allocateExact(logicalLength: Int, allocatedBytes: Int): NanoWasmCAllocation {
        require(logicalLength >= 0)
        require(allocatedBytes > 0)
        val allocator = requireNotNull(config.allocatorExport) { "No allocator export is configured" }
        val pointer = (
            instance.call(
                exportName = allocator,
                type = ALLOCATOR_TYPE,
                arguments = listOf(WasmValue.I32(allocatedBytes)),
            ).single() as WasmValue.I32
        ).value
        require(pointer >= 0) {
            "Allocator returned a pointer that does not fit the host Int memory API: $pointer"
        }
        val memorySize = memory.size
        require(pointer.toLong() + allocatedBytes.toLong() <= memorySize.toLong()) {
            "Allocator returned an out-of-bounds range: pointer=$pointer length=$allocatedBytes memory=$memorySize"
        }
        return NanoWasmCAllocation(pointer, logicalLength, allocatedBytes)
    }

    private fun <T> withAllocation(allocation: NanoWasmCAllocation, block: (NanoWasmCAllocation) -> T): T {
        try {
            return block(allocation)
        } finally {
            release(allocation)
        }
    }
}

fun NanoWasmInstance.cAbi(config: NanoWasmCAbiConfig = NanoWasmCAbiConfig()): NanoWasmCAbi =
    NanoWasmCAbi(this, config)

fun NanoWasmCallerMemory.readUtf8(pointer: Int, length: Int, exportName: String = "memory"): String =
    read(pointer, length, exportName).decodeToString()

fun NanoWasmCallerMemory.writeUtf8(pointer: Int, value: String, exportName: String = "memory"): Int {
    val bytes = value.encodeToByteArray()
    write(pointer, bytes, exportName)
    return bytes.size
}

fun NanoWasmCallerMemory.readCString(
    pointer: Int,
    maxBytes: Int = 1024 * 1024,
    exportName: String = "memory",
): String = readCStringBytes(pointer, maxBytes, size(exportName)) { off, len ->
    read(off, len, exportName)
}.decodeToString()

fun NanoWasmMemory.readCString(pointer: Int, maxBytes: Int = 1024 * 1024): String =
    readCStringBytes(pointer, maxBytes, size, ::read).decodeToString()

internal fun readCStringBytes(
    pointer: Int,
    maxBytes: Int,
    memorySize: Int,
    read: (Int, Int) -> ByteArray,
): ByteArray {
    require(pointer >= 0) { "pointer must be >= 0" }
    require(maxBytes > 0) { "maxBytes must be > 0" }
    require(pointer < memorySize) { "pointer is outside Wasm memory" }
    val available = minOf(maxBytes, memorySize - pointer)
    val output = ByteArray(available)
    var written = 0
    while (written < available) {
        val chunk = read(pointer + written, minOf(4096, available - written))
        for (index in chunk.indices) {
            if (chunk[index] == 0.toByte()) return output.copyOf(written + index)
            output[written + index] = chunk[index]
        }
        written += chunk.size
    }
    error("C string is not NUL-terminated within $maxBytes bytes")
}

internal fun checkedByteSize(count: Int, elementBytes: Int): Int {
    require(count >= 0) { "count must be >= 0" }
    val bytes = count.toLong() * elementBytes.toLong()
    require(bytes <= Int.MAX_VALUE) { "array byte size is too large" }
    return bytes.toInt()
}

internal fun IntArray.toLittleEndianBytes(): ByteArray =
    ByteArray(checkedByteSize(size, 4)).also { output ->
        forEachIndexed { index, value ->
            val offset = index * 4
            output[offset] = value.toByte()
            output[offset + 1] = (value ushr 8).toByte()
            output[offset + 2] = (value ushr 16).toByte()
            output[offset + 3] = (value ushr 24).toByte()
        }
    }

internal fun ByteArray.toIntArrayLittleEndian(): IntArray {
    require(size % 4 == 0) { "byte array size must be divisible by 4" }
    return IntArray(size / 4) { index ->
        val offset = index * 4
        (this[offset].toInt() and 0xff) or
            ((this[offset + 1].toInt() and 0xff) shl 8) or
            ((this[offset + 2].toInt() and 0xff) shl 16) or
            ((this[offset + 3].toInt() and 0xff) shl 24)
    }
}

internal fun LongArray.toLittleEndianBytes(): ByteArray =
    ByteArray(checkedByteSize(size, 8)).also { output ->
        forEachIndexed { index, value ->
            val offset = index * 8
            repeat(8) { byteIndex -> output[offset + byteIndex] = (value ushr (byteIndex * 8)).toByte() }
        }
    }

internal fun ByteArray.toLongArrayLittleEndian(): LongArray {
    require(size % 8 == 0) { "byte array size must be divisible by 8" }
    return LongArray(size / 8) { index ->
        val offset = index * 8
        var value = 0L
        repeat(8) { byteIndex ->
            value = value or ((this[offset + byteIndex].toLong() and 0xffL) shl (byteIndex * 8))
        }
        value
    }
}

private val ALLOCATOR_TYPE = NanoWasmFunctionType(
    parameters = listOf(WasmValueType.I32),
    results = listOf(WasmValueType.I32),
)
private val FREE_POINTER_TYPE = NanoWasmFunctionType(parameters = listOf(WasmValueType.I32))
private val FREE_POINTER_LENGTH_TYPE = NanoWasmFunctionType(
    parameters = listOf(WasmValueType.I32, WasmValueType.I32),
)
