package dev.brahmkshatriya.nanowasm.gradle

import java.io.ByteArrayOutputStream
import java.io.File
import javax.inject.Inject
import org.gradle.api.DefaultTask
import org.gradle.api.GradleException
import org.gradle.api.file.ConfigurableFileCollection
import org.gradle.api.file.DirectoryProperty
import org.gradle.api.provider.Property
import org.gradle.api.tasks.Classpath
import org.gradle.api.tasks.Input
import org.gradle.api.tasks.Optional
import org.gradle.api.tasks.OutputDirectory
import org.gradle.api.tasks.TaskAction
import org.gradle.process.ExecOperations
import org.gradle.work.DisableCachingByDefault

private const val EXTENSION_REMOTE_RESOURCE_METHOD = -2147483646

private fun isFastBinaryType(type: String): Boolean =
    type == "kotlin.ByteArray" ||
        type == "kotlin.Int" ||
        type == "kotlin.Long" ||
        type == "kotlin.Boolean" ||
        type == "kotlin.Unit"

private fun encodeValueExpression(type: String, expr: String): String = when (type) {
    "kotlin.ByteArray" -> expr
    "kotlin.Int" -> "encodeNanoWasmInt($expr)"
    "kotlin.Long" -> "encodeNanoWasmLong($expr)"
    "kotlin.Boolean" -> "encodeNanoWasmBoolean($expr)"
    else -> "cbor.encodeToByteArray<$type>($expr)"
}

private fun decodeValueExpression(type: String, expr: String): String = when (type) {
    "kotlin.ByteArray" -> expr
    "kotlin.Int" -> "decodeNanoWasmInt($expr)"
    "kotlin.Long" -> "decodeNanoWasmLong($expr)"
    "kotlin.Boolean" -> "decodeNanoWasmBoolean($expr)"
    else -> "cbor.decodeFromByteArray<$type>($expr)"
}

private fun usesCbor(methods: List<ContractMethod>): Boolean =
    methods.any { method ->
        !isFastBinaryType(method.returnType) || method.parameterTypes.any { !isFastBinaryType(it) }
    }

private fun usesReturnType(methods: List<ContractMethod>, type: String): Boolean =
    methods.any { it.returnType == type }

private fun usesParamType(methods: List<ContractMethod>, type: String): Boolean =
    methods.any { type in it.parameterTypes }

private data class ContractMethod(
    val name: String,
    val returnType: String,
    val parameterTypes: List<String>,
    val methodId: Int,
    val isSuspend: Boolean,
    val kind: ContractMemberKind,
)

private enum class ContractMemberKind {
    FUNCTION,
    PROPERTY_GETTER,
    PROPERTY_SETTER,
}

@DisableCachingByDefault(because = "Invokes isolated KLIB ABI reader in an external JVM process")
abstract class GenerateNanoWasmExtensionAdapterTask @Inject constructor(
    private val execOperations: ExecOperations,
) : DefaultTask() {
    @get:Classpath
    abstract val apiKlibs: ConfigurableFileCollection

    @get:Classpath
    abstract val toolClasspath: ConfigurableFileCollection

    @get:Input
    @get:Optional
    abstract val implementationClass: Property<String>

    @get:Input
    @get:Optional
    abstract val contractInterface: Property<String>

    @get:OutputDirectory
    abstract val outputDirectory: DirectoryProperty

    @TaskAction
    fun generate() {
        val implementation = implementationClass.orNull?.takeIf(String::isNotBlank) ?: return clearOutput()
        val contract = contractInterface.orNull?.takeIf(String::isNotBlank) ?: return clearOutput()
        val methods = readContractIsolated(contract, apiKlibs.files, toolClasspath, execOperations)
        clearOutput()
        writeGuestAdapter(implementation, contract, methods)
    }

    private fun clearOutput() {
        outputDirectory.get().asFile.apply {
            deleteRecursively()
            mkdirs()
        }
    }

    private fun writeGuestAdapter(
        entryPoint: String,
        contract: String,
        methods: List<ContractMethod>,
    ) {
        val needsCbor = usesCbor(methods)
        val needsFrameDecoder = methods.any {
            it.parameterTypes.isNotEmpty() && !(it.parameterTypes.size == 1 && it.parameterTypes[0] == "kotlin.ByteArray")
        }
        val branches = methods.joinToString("\n", transform = ::renderGuestBranch)
        val cborHeader = if (needsCbor) "@file:OptIn(kotlinx.serialization.ExperimentalSerializationApi::class)\n\n" else ""
        val cborImports = if (needsCbor) {
            "import kotlinx.serialization.decodeFromByteArray\nimport kotlinx.serialization.encodeToByteArray\nimport kotlinx.serialization.cbor.Cbor\n"
        } else {
            ""
        }
        val cborField = if (needsCbor) "private val cbor = Cbor { ignoreUnknownKeys = true }\n" else ""
        val frameDecoder = if (needsFrameDecoder) renderFrameDecoder() else ""
        val scalarHelpers = buildScalarHelpers(
            encodeInt = usesReturnType(methods, "kotlin.Int"),
            decodeInt = usesParamType(methods, "kotlin.Int"),
            encodeLong = usesReturnType(methods, "kotlin.Long"),
            decodeLong = usesParamType(methods, "kotlin.Long"),
            encodeBoolean = usesReturnType(methods, "kotlin.Boolean"),
            decodeBoolean = usesParamType(methods, "kotlin.Boolean"),
        )
        val output = outputDirectory.file(
            "dev/brahmkshatriya/nanowasm/generated/NanoWasmGeneratedExtensionAdapter.kt",
        ).get().asFile
        output.parentFile.mkdirs()
        output.writeText(
            cborHeader + """
            package dev.brahmkshatriya.nanowasm.generated

            import dev.brahmkshatriya.nanowasm.extension.NanoWasmExtensionCall
            import dev.brahmkshatriya.nanowasm.extension.NanoWasmExtensionExecution
            import dev.brahmkshatriya.nanowasm.extension.NanoWasmExtensionLifecycle
            import dev.brahmkshatriya.nanowasm.extension.ExtensionRemoteResources
            import dev.brahmkshatriya.nanowasm.extension.registerNanoWasmExtensionCall
            import kotlinx.coroutines.CancellationException
            """.trimIndent() + "\n" + cborImports + """

            private val implementation: $contract = $entryPoint
            """.trimIndent() + "\n" + cborField + """
            private val call = NanoWasmExtensionCall { methodId, argumentBytes ->
                try {
                    val result = when (methodId) {
                    -2147483648 -> {
                        (implementation as? NanoWasmExtensionLifecycle)?.onLoad()
                        ByteArray(0)
                    }
                    -2147483647 -> {
                        try {
                            (implementation as? NanoWasmExtensionLifecycle)?.onUnload()
                        } finally {
                            ExtensionRemoteResources.clear()
                        }
                        ByteArray(0)
                    }
                    $EXTENSION_REMOTE_RESOURCE_METHOD -> ExtensionRemoteResources.dispatch(argumentBytes)
            $branches
                    else -> error("unknown extension method id: ${'$'}methodId")
                    }
                    NanoWasmExtensionExecution.success(result)
                } catch (cause: CancellationException) {
                    NanoWasmExtensionExecution.cancelled(
                        type = cause::class.simpleName ?: "CancellationException",
                        message = cause.message ?: "extension call cancelled",
                    )
                } catch (cause: Throwable) {
                    NanoWasmExtensionExecution.failure(
                        type = cause::class.simpleName ?: "Throwable",
                        message = cause.message ?: "extension call failed",
                    )
                }
            }

            """.trimIndent() + "\n\n" + frameDecoder + scalarHelpers + """
            fun main() {
                registerNanoWasmExtensionCall(call)
            }
            """.trimIndent() + "\n",
        )
    }

    private fun renderGuestBranch(method: ContractMethod): String {
        val singleRawBytes = method.parameterTypes.size == 1 && method.parameterTypes[0] == "kotlin.ByteArray"
        val arguments = if (singleRawBytes) {
            "argumentBytes"
        } else {
            method.parameterTypes.mapIndexed { index, type ->
                decodeValueExpression(type, "arguments[$index]")
            }.joinToString(", ")
        }
        val callExpression = when (method.kind) {
            ContractMemberKind.FUNCTION -> "implementation.${method.name}($arguments)"
            ContractMemberKind.PROPERTY_GETTER -> "implementation.${method.name}"
            ContractMemberKind.PROPERTY_SETTER -> {
                require(method.parameterTypes.size == 1) { "property setter must have one parameter" }
                "implementation.${method.name} = $arguments"
            }
        }
        val decodeArguments = when {
            method.parameterTypes.isEmpty() ->
                "require(argumentBytes.isEmpty()) { \"method ${method.name} does not accept arguments\" }"
            singleRawBytes -> ""
            else -> "val arguments = decodeNanoWasmArguments(argumentBytes, ${method.parameterTypes.size})"
        }
        val decodeLine = if (decodeArguments.isEmpty()) "" else "\n                    $decodeArguments"
        return if (method.returnType == "kotlin.Unit") {
            """                ${method.methodId} -> {$decodeLine
                    $callExpression
                    ByteArray(0)
                }"""
        } else {
            val encodedResult = encodeValueExpression(method.returnType, callExpression)
            """                ${method.methodId} -> {$decodeLine
                    $encodedResult
                }"""
        }
    }

    private fun renderFrameDecoder(): String = """
        private fun decodeNanoWasmArguments(bytes: ByteArray, expectedCount: Int): List<ByteArray> {
            require(bytes.size >= 4) { "truncated NanoWasm argument frame" }
            var offset = 0
            fun readInt(): Int {
                require(offset + 4 <= bytes.size) { "truncated NanoWasm argument frame" }
                return ((bytes[offset].toInt() and 0xff) or
                    ((bytes[offset + 1].toInt() and 0xff) shl 8) or
                    ((bytes[offset + 2].toInt() and 0xff) shl 16) or
                    ((bytes[offset + 3].toInt() and 0xff) shl 24)).also { offset += 4 }
            }
            val count = readInt()
            require(count == expectedCount) {
                "NanoWasm argument count mismatch: expected ${'$'}expectedCount, got ${'$'}count"
            }
            val result = ArrayList<ByteArray>(count)
            repeat(count) {
                val length = readInt()
                require(length >= 0 && offset + length <= bytes.size) {
                    "invalid NanoWasm argument length: ${'$'}length"
                }
                result += bytes.copyOfRange(offset, offset + length)
                offset += length
            }
            require(offset == bytes.size) { "trailing bytes in NanoWasm argument frame" }
            return result
        }
    """.trimIndent() + "\n\n"
}

@DisableCachingByDefault(because = "Invokes isolated KLIB ABI reader in an external JVM process")
abstract class GenerateNanoWasmHostProxyTask @Inject constructor(
    private val execOperations: ExecOperations,
) : DefaultTask() {
    @get:Classpath
    abstract val apiKlibs: ConfigurableFileCollection

    @get:Classpath
    abstract val toolClasspath: ConfigurableFileCollection

    @get:Input
    @get:Optional
    abstract val contractInterface: Property<String>

    @get:OutputDirectory
    abstract val outputDirectory: DirectoryProperty

    @TaskAction
    fun generate() {
        val contract = contractInterface.orNull ?: return clearOutput()
        val methods = readContractIsolated(contract, apiKlibs.files, toolClasspath, execOperations)
        clearOutput()
        writeHostProxy(contract, methods)
    }

    private fun clearOutput() {
        outputDirectory.get().asFile.deleteRecursively()
    }

    private fun writeHostProxy(contract: String, methods: List<ContractMethod>) {
        val simpleName = contract.substringAfterLast('.')
        val className = "${simpleName}NanoWasmProxy"
        val needsCbor = usesCbor(methods)
        val needsFrameEncoder = methods.any {
            it.parameterTypes.isNotEmpty() && !(it.parameterTypes.size == 1 && it.parameterTypes[0] == "kotlin.ByteArray")
        }
        val functionOverrides = methods
            .filter { it.kind == ContractMemberKind.FUNCTION }
            .joinToString("\n\n", transform = ::renderHostProxyFunction)
        val propertyOverrides = methods
            .filter { it.kind != ContractMemberKind.FUNCTION }
            .groupBy(ContractMethod::name)
            .values
            .joinToString("\n\n", transform = ::renderHostProxyProperty)
        val overrides = listOf(functionOverrides, propertyOverrides)
            .filter(String::isNotBlank)
            .joinToString("\n\n")
        val cborHeader = if (needsCbor) "@file:OptIn(kotlinx.serialization.ExperimentalSerializationApi::class)\n\n" else ""
        val cborImports = if (needsCbor) {
            "import kotlinx.serialization.decodeFromByteArray\nimport kotlinx.serialization.encodeToByteArray\nimport kotlinx.serialization.cbor.Cbor\n"
        } else {
            ""
        }
        val cborField = if (needsCbor) "    private val cbor: Cbor = Cbor { ignoreUnknownKeys = true }\n\n" else ""
        val frameEncoder = if (needsFrameEncoder) renderFrameEncoder() else ""
        val scalarHelpers = buildScalarHelpers(
            encodeInt = usesParamType(methods, "kotlin.Int"),
            decodeInt = usesReturnType(methods, "kotlin.Int"),
            encodeLong = usesParamType(methods, "kotlin.Long"),
            decodeLong = usesReturnType(methods, "kotlin.Long"),
            encodeBoolean = usesParamType(methods, "kotlin.Boolean"),
            decodeBoolean = usesReturnType(methods, "kotlin.Boolean"),
        )
        val output = outputDirectory.file(
            "dev/brahmkshatriya/nanowasm/generated/$className.kt",
        ).get().asFile
        output.parentFile.mkdirs()
        output.writeText(
            cborHeader + """
            package dev.brahmkshatriya.nanowasm.generated

            import dev.brahmkshatriya.nanowasm.NanoWasmExtensionTransport
            """.trimIndent() + "\n" + cborImports + """

            @Suppress("PARAMETER_NAME_CHANGED_ON_OVERRIDE")
            public class $className(
                private val transport: NanoWasmExtensionTransport,
            ) : $contract {
            """.trimIndent() + "\n" + cborField + overrides + "\n\n" + """
                public companion object {
                    public const val CONTRACT: String = "$contract"
                }
            }
            """.trimIndent() + "\n" + frameEncoder + scalarHelpers,
        )
    }

    private fun renderHostProxyProperty(members: List<ContractMethod>): String {
        val getter = members.singleOrNull { it.kind == ContractMemberKind.PROPERTY_GETTER }
            ?: throw GradleException("NanoWasm contract property is missing a getter: ${members.first().name}")
        val setter = members.singleOrNull { it.kind == ContractMemberKind.PROPERTY_SETTER }
        val type = getter.returnType
        val getterDecode = decodeValueExpression(type, "bytes")
        if (setter == null) {
            return """    override val ${getter.name}: $type
        get() {
            val bytes = transport.invokeSync(${getter.methodId}, ByteArray(0))
            return $getterDecode
        }"""
        }
        require(setter.parameterTypes.singleOrNull() == type) {
            "NanoWasm property setter type mismatch for ${getter.name}"
        }
        val setterArg = if (type == "kotlin.ByteArray") {
            "value"
        } else {
            "encodeNanoWasmArguments(${encodeValueExpression(type, "value")})"
        }
        return """    override var ${getter.name}: $type
        get() {
            val bytes = transport.invokeSync(${getter.methodId}, ByteArray(0))
            return $getterDecode
        }
        set(value) {
            val arguments = $setterArg
            transport.invokeSync(${setter.methodId}, arguments)
        }"""
    }

    private fun renderFrameEncoder(): String = "\n" + """
        private fun encodeNanoWasmArguments(vararg arguments: ByteArray): ByteArray {
            val size = 4 + arguments.sumOf { 4 + it.size }
            return ByteArray(size).also { output ->
                var offset = 0
                fun writeInt(value: Int) {
                    output[offset++] = value.toByte()
                    output[offset++] = (value ushr 8).toByte()
                    output[offset++] = (value ushr 16).toByte()
                    output[offset++] = (value ushr 24).toByte()
                }
                writeInt(arguments.size)
                arguments.forEach { argument ->
                    writeInt(argument.size)
                    argument.copyInto(output, offset)
                    offset += argument.size
                }
            }
        }
    """.trimIndent() + "\n"

    private fun renderHostProxyFunction(method: ContractMethod): String {
        val parameters = method.parameterTypes.mapIndexed { index, type -> "p$index: $type" }.joinToString(", ")
        val singleRawBytes = method.parameterTypes.size == 1 && method.parameterTypes[0] == "kotlin.ByteArray"
        val payload = when {
            method.parameterTypes.isEmpty() -> "ByteArray(0)"
            singleRawBytes -> "p0"
            else -> {
                val elements = method.parameterTypes.mapIndexed { index, type ->
                    encodeValueExpression(type, "p$index")
                }.joinToString(",\n            ")
                "encodeNanoWasmArguments(\n            $elements\n        )"
            }
        }
        val suspendModifier = if (method.isSuspend) "suspend " else ""
        val invoke = if (method.isSuspend) "transport.invoke" else "transport.invokeSync"
        return if (method.returnType == "kotlin.Unit") {
            """    override ${suspendModifier}fun ${method.name}($parameters): kotlin.Unit {
        val arguments = $payload
        $invoke(${method.methodId}, arguments)
    }"""
        } else {
            val decoded = decodeValueExpression(method.returnType, "bytes")
            """    override ${suspendModifier}fun ${method.name}($parameters): ${method.returnType} {
        val arguments = $payload
        val bytes = $invoke(${method.methodId}, arguments)
        return $decoded
    }"""
        }
    }
}

private fun buildScalarHelpers(
    encodeInt: Boolean,
    decodeInt: Boolean,
    encodeLong: Boolean,
    decodeLong: Boolean,
    encodeBoolean: Boolean,
    decodeBoolean: Boolean,
): String = buildString {
    if (encodeInt) {
        append(
            """
            private fun encodeNanoWasmInt(value: Int): ByteArray = byteArrayOf(
                value.toByte(),
                (value ushr 8).toByte(),
                (value ushr 16).toByte(),
                (value ushr 24).toByte(),
            )

            """.trimIndent(),
        )
    }
    if (decodeInt) {
        append(
            """
            private fun decodeNanoWasmInt(bytes: ByteArray): Int {
                require(bytes.size == 4) { "invalid NanoWasm Int payload size: ${'$'}{bytes.size}" }
                return (bytes[0].toInt() and 0xff) or
                    ((bytes[1].toInt() and 0xff) shl 8) or
                    ((bytes[2].toInt() and 0xff) shl 16) or
                    ((bytes[3].toInt() and 0xff) shl 24)
            }

            """.trimIndent(),
        )
    }
    if (encodeLong) {
        append(
            """
            private fun encodeNanoWasmLong(value: Long): ByteArray = byteArrayOf(
                value.toByte(),
                (value ushr 8).toByte(),
                (value ushr 16).toByte(),
                (value ushr 24).toByte(),
                (value ushr 32).toByte(),
                (value ushr 40).toByte(),
                (value ushr 48).toByte(),
                (value ushr 56).toByte(),
            )

            """.trimIndent(),
        )
    }
    if (decodeLong) {
        append(
            """
            private fun decodeNanoWasmLong(bytes: ByteArray): Long {
                require(bytes.size == 8) { "invalid NanoWasm Long payload size: ${'$'}{bytes.size}" }
                return (bytes[0].toLong() and 0xffL) or
                    ((bytes[1].toLong() and 0xffL) shl 8) or
                    ((bytes[2].toLong() and 0xffL) shl 16) or
                    ((bytes[3].toLong() and 0xffL) shl 24) or
                    ((bytes[4].toLong() and 0xffL) shl 32) or
                    ((bytes[5].toLong() and 0xffL) shl 40) or
                    ((bytes[6].toLong() and 0xffL) shl 48) or
                    ((bytes[7].toLong() and 0xffL) shl 56)
            }

            """.trimIndent(),
        )
    }
    if (encodeBoolean) {
        append(
            """
            private fun encodeNanoWasmBoolean(value: Boolean): ByteArray =
                byteArrayOf(if (value) 1 else 0)

            """.trimIndent(),
        )
    }
    if (decodeBoolean) {
        append(
            """
            private fun decodeNanoWasmBoolean(bytes: ByteArray): Boolean {
                require(bytes.size == 1) { "invalid NanoWasm Boolean payload size: ${'$'}{bytes.size}" }
                return bytes[0] != 0.toByte()
            }

            """.trimIndent(),
        )
    }
}

private fun readContractIsolated(
    contractFqName: String,
    files: Set<File>,
    toolClasspath: ConfigurableFileCollection,
    execOperations: ExecOperations,
): List<ContractMethod> {
    val stdout = ByteArrayOutputStream()
    val self = File(
        NanoWasmContractAbiToolMain::class.java.protectionDomain.codeSource.location.toURI(),
    )
    execOperations.javaexec {
        classpath(toolClasspath)
        classpath(self)
        mainClass.set(NanoWasmContractAbiToolMain::class.java.name)
        jvmArgs("--enable-native-access=ALL-UNNAMED")
        args(contractFqName)
        args(files.map(File::getAbsolutePath))
        standardOutput = stdout
        errorOutput = System.err
    }.assertNormalExitValue()
    return stdout.toString(Charsets.UTF_8.name())
        .lineSequence()
        .filter(String::isNotBlank)
        .map { line ->
            val parts = line.split('\t')
            if (parts.size < 5) throw GradleException("Invalid NanoWasm contract ABI tool output: $line")
            ContractMethod(
                name = parts[3],
                returnType = parts[4],
                parameterTypes = parts.drop(5),
                methodId = parts[0].toInt(),
                isSuspend = parts[1].toBooleanStrict(),
                kind = ContractMemberKind.valueOf(parts[2]),
            )
        }
        .toList()
}
