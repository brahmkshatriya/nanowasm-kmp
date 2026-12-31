package dev.brahmkshatriya.nanowasm.gradle

import com.sun.net.httpserver.HttpServer
import java.io.ByteArrayOutputStream
import java.io.File
import java.net.InetSocketAddress
import java.nio.file.Files
import java.util.zip.GZIPOutputStream
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNull
import kotlin.test.assertTrue

class NanoWasmBinaryenDownloadTest {
    @Test
    fun extractBinaryenRuntimeFilesExtractsWasmOptAndSharedLibsOnly() {
        val tempDir = Files.createTempDirectory("nanowasm-binaryen-tar-test").toFile()
        try {
            val archive = File(tempDir, "binaryen-test.tar.gz")
            writeTarGz(
                archive,
                listOf(
                    "binaryen-version_133/bin/wasm-opt" to "#!/bin/sh\necho ok\n".encodeToByteArray(),
                    "binaryen-version_133/bin/wasm2js" to "unused-tool".encodeToByteArray(),
                    "binaryen-version_133/include/binaryen-c.h" to "header".encodeToByteArray(),
                    "binaryen-version_133/lib/libbinaryen.dylib" to "dylib-bytes".encodeToByteArray(),
                    "binaryen-version_133/lib/libbinaryen.a" to "static-archive".encodeToByteArray(),
                    "binaryen-version_133/../escape.txt" to "bad".encodeToByteArray(),
                ),
            )

            val outDir = File(tempDir, "out").apply { mkdirs() }
            extractBinaryenRuntimeFiles(archive, outDir, "wasm-opt")

            val wasmOpt = File(outDir, "bin/wasm-opt")
            val dylib = File(outDir, "lib/libbinaryen.dylib")
            assertTrue(wasmOpt.isFile, "Expected bin/wasm-opt to be extracted")
            assertTrue(wasmOpt.canExecute(), "Expected bin/wasm-opt to be executable")
            assertEquals("#!/bin/sh\necho ok\n", wasmOpt.readText())
            assertTrue(dylib.isFile, "Expected lib/libbinaryen.dylib to be extracted")
            assertEquals("dylib-bytes", dylib.readText())
            assertFalse(File(outDir, "bin/wasm2js").exists(), "Non-wasm-opt tools should be skipped")
            assertFalse(File(outDir, "include/binaryen-c.h").exists(), "Headers should be skipped")
            assertFalse(File(outDir, "lib/libbinaryen.a").exists(), "Static archives should be skipped")
            assertFalse(File(tempDir, "escape.txt").exists(), "Traversal entries must be ignored")
        } finally {
            tempDir.deleteRecursively()
        }
    }

    @Test
    fun downloadPinnedBinaryenRejectsTamperedChecksumAndCleansUp() {
        val tempDir = Files.createTempDirectory("nanowasm-binaryen-sha-test").toFile()
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/") { exchange ->
            val body = "not-a-valid-binaryen-tarball".encodeToByteArray()
            exchange.sendResponseHeaders(200, body.size.toLong())
            exchange.responseBody.use { it.write(body) }
        }
        server.start()
        try {
            val baseUrl = "http://127.0.0.1:${server.address.port}"
            val result = downloadPinnedBinaryenWasmOpt(
                gradleUserHome = tempDir,
                logger = null,
                releaseBaseUrl = baseUrl,
            )
            assertNull(result, "Tampered download must be rejected by SHA-256 verification")
            val installDir = File(tempDir, "caches/nanowasm/binaryen/binaryen-version_$DEFAULT_BINARYEN_VERSION")
            assertFalse(installDir.exists(), "Failed download must not leave a partial install directory")
        } finally {
            server.stop(0)
            tempDir.deleteRecursively()
        }
    }

    private fun writeTarGz(target: File, entries: List<Pair<String, ByteArray>>) {
        val tarBytes = ByteArrayOutputStream()
        for (entry in entries) {
            val name = entry.first
            val content = entry.second
            val header = ByteArray(512)
            val nameBytes = name.encodeToByteArray()
            nameBytes.copyInto(header, 0, 0, minOf(nameBytes.size, 100))
            "0000755\u0000".encodeToByteArray().copyInto(header, 100)
            "0000000\u0000".encodeToByteArray().copyInto(header, 108)
            "0000000\u0000".encodeToByteArray().copyInto(header, 116)
            content.size.toString(8).padStart(11, '0').plus("\u0000").encodeToByteArray().copyInto(header, 124)
            "00000000000\u0000".encodeToByteArray().copyInto(header, 136)
            header[156] = '0'.code.toByte()
            "ustar\u000000".encodeToByteArray().copyInto(header, 257)
            for (i in 148 until 156) header[i] = ' '.code.toByte()
            val checksum = header.sumOf { it.toInt() and 0xff }
            checksum.toString(8).padStart(6, '0').plus("\u0000 ").encodeToByteArray().copyInto(header, 148)
            tarBytes.write(header)
            tarBytes.write(content)
            val rem = content.size % 512
            if (rem != 0) tarBytes.write(ByteArray(512 - rem))
        }
        tarBytes.write(ByteArray(1024))
        GZIPOutputStream(target.outputStream().buffered()).use { it.write(tarBytes.toByteArray()) }
    }
}
