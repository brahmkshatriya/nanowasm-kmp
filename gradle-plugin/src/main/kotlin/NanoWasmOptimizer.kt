package dev.brahmkshatriya.nanowasm.gradle

import org.gradle.api.GradleException
import org.gradle.api.logging.Logger
import java.io.BufferedInputStream
import java.io.ByteArrayOutputStream
import java.io.EOFException
import java.io.File
import java.io.InputStream
import java.io.RandomAccessFile
import java.net.URI
import java.net.http.HttpClient
import java.net.http.HttpRequest
import java.net.http.HttpResponse
import java.nio.file.Files
import java.nio.file.Path
import java.nio.file.StandardCopyOption
import java.security.DigestInputStream
import java.security.MessageDigest
import java.time.Duration
import java.util.zip.GZIPInputStream

private val WASM_MAGIC_HEADER = byteArrayOf(0, 97, 115, 109, 1, 0, 0, 0)
internal const val DEFAULT_BINARYEN_VERSION: String = "133"
private const val BINARYEN_RELEASE_BASE_URL: String =
    "https://github.com/WebAssembly/binaryen/releases/download/version_$DEFAULT_BINARYEN_VERSION"
private val BINARYEN_DOWNLOAD_LOCK = Any()

private data class BinaryenHostSpec(
    val platformTag: String,
    val sha256: String,
    val exeName: String,
)

private val BINARYEN_HOST_SPECS: Map<String, BinaryenHostSpec> = mapOf(
    "linux-x86_64" to BinaryenHostSpec(
        platformTag = "x86_64-linux",
        sha256 = "2dc9c7813f5375db93d96ead4b78222fcc3e2677bbb832297af4797782a37489",
        exeName = "wasm-opt",
    ),
    "linux-aarch64" to BinaryenHostSpec(
        platformTag = "aarch64-linux",
        sha256 = "89c07ea56faf38d0fbecf36ca8ec0721756716185f265b568e133d427f299bf8",
        exeName = "wasm-opt",
    ),
    "macos-aarch64" to BinaryenHostSpec(
        platformTag = "arm64-macos",
        sha256 = "ad66da82ac13f163e424b1643f16c6dfcccc98b5966296b43e52d3cab04f84a8",
        exeName = "wasm-opt",
    ),
    "macos-x86_64" to BinaryenHostSpec(
        platformTag = "x86_64-macos",
        sha256 = "13a9b90be775c6389ce3d1f879cb8627bea56708ba8c122983941d53a8199b95",
        exeName = "wasm-opt",
    ),
    "windows-x86_64" to BinaryenHostSpec(
        platformTag = "x86_64-windows",
        sha256 = "17a2cbeac6b5693c5fbafab3838d3c65fd9c1eb38b05f5baec6c657e8c84995b",
        exeName = "wasm-opt.exe",
    ),
    "windows-aarch64" to BinaryenHostSpec(
        platformTag = "arm64-windows",
        sha256 = "492a8e1847a0be1554bb9a7f384227981d60bc013aedc02d8ba1372c3943178c",
        exeName = "wasm-opt.exe",
    ),
)

/**
 * Safe open-world Binaryen `wasm-opt` flags matching the exact WasmGC/EH feature set emitted by
 * Kotlin/Wasm and executed by NanoWasm and browsers.
 *
 * Intentionally omits `--closed-world`, `--all-features`, `--traps-never-happen`, and
 * `--enable-tail-call` so cross-module WasmGC recursion groups and Kotlin trap semantics remain
 * 100% preserved.
 */
private val OPEN_WORLD_WASM_OPT_FLAGS = listOf(
    "-Oz",
    "--converge",
    "--reorder-functions",
    "--reorder-globals",
    "--reorder-locals",
    "--enable-gc",
    "--enable-exception-handling",
    "--enable-reference-types",
    "--enable-bulk-memory",
    "--enable-sign-ext",
    "--enable-nontrapping-float-to-int",
    "--enable-multivalue",
    "--enable-mutable-globals",
    "--strip-debug",
    "--strip-producers",
)

private val RUNTIME_WASM_OPT_FLAGS = listOf(
    "-Oz",
    "--enable-gc",
    "--enable-exception-handling",
    "--enable-reference-types",
    "--enable-bulk-memory",
    "--enable-sign-ext",
    "--enable-nontrapping-float-to-int",
    "--enable-multivalue",
    "--enable-mutable-globals",
    "--strip-debug",
    "--strip-producers",
)

internal fun findWasmOptExecutable(
    explicitPath: String?,
    gradleUserHome: File?,
    offlineMode: Boolean = false,
    autoDownload: Boolean = true,
    logger: Logger? = null,
): File? {
    explicitPath?.trim()?.takeIf(String::isNotEmpty)?.let { raw ->
        val file = File(raw)
        if (file.isFile && file.canExecute()) return file
    }

    val exeName = if (System.getProperty("os.name").orEmpty().lowercase().contains("win")) {
        "wasm-opt.exe"
    } else {
        "wasm-opt"
    }

    val binaryenRoots = collectBinaryenRoots(gradleUserHome)
    val pinnedDirName = "binaryen-version_$DEFAULT_BINARYEN_VERSION"
    for (root in binaryenRoots) {
        val pinned = File(root, "$pinnedDirName/bin/$exeName")
        if (pinned.isFile && pinned.canExecute()) return pinned
    }

    if (autoDownload && !offlineMode) {
        downloadPinnedBinaryenWasmOpt(gradleUserHome, logger)?.let { return it }
    }

    for (root in binaryenRoots) {
        findNewestBinaryenWasmOpt(root, exeName)?.let { return it }
    }

    val pathEnv = System.getenv("PATH").orEmpty()
    for (dir in pathEnv.split(File.pathSeparatorChar)) {
        if (dir.isBlank()) continue
        val candidate = File(dir, exeName)
        if (candidate.isFile && candidate.canExecute()) return candidate
    }
    return null
}

private fun collectBinaryenRoots(gradleUserHome: File?): List<File> = buildList {
    gradleUserHome?.let {
        add(File(it, "caches/nanowasm/binaryen"))
        add(File(it, "binaryen"))
    }
    System.getenv("GRADLE_USER_HOME")?.takeIf(String::isNotBlank)?.let { raw ->
        val dir = File(raw)
        add(File(dir, "caches/nanowasm/binaryen"))
        add(File(dir, "binaryen"))
    }
    System.getProperty("user.home")?.takeIf(String::isNotBlank)?.let { raw ->
        val gradleDir = File(raw, ".gradle")
        add(File(gradleDir, "caches/nanowasm/binaryen"))
        add(File(gradleDir, "binaryen"))
    }
}.distinctBy { it.absolutePath }

private fun currentBinaryenHostSpec(): BinaryenHostSpec? {
    val osName = System.getProperty("os.name").orEmpty().lowercase()
    val osArch = System.getProperty("os.arch").orEmpty().lowercase()
    val osKey = when {
        "win" in osName -> "windows"
        "mac" in osName || "darwin" in osName -> "macos"
        "linux" in osName -> "linux"
        else -> return null
    }
    val archKey = when (osArch) {
        "x86_64", "amd64" -> "x86_64"
        "aarch64", "arm64" -> "aarch64"
        else -> return null
    }
    return BINARYEN_HOST_SPECS["$osKey-$archKey"]
}

private fun resolveBinaryenDownloadRoot(gradleUserHome: File?): File? {
    val base = gradleUserHome
        ?: System.getenv("GRADLE_USER_HOME")?.takeIf(String::isNotBlank)?.let(::File)
        ?: System.getProperty("user.home")?.takeIf(String::isNotBlank)?.let { File(it, ".gradle") }
        ?: return null
    return File(base, "caches/nanowasm/binaryen")
}

internal fun downloadPinnedBinaryenWasmOpt(
    gradleUserHome: File?,
    logger: Logger? = null,
    releaseBaseUrl: String = BINARYEN_RELEASE_BASE_URL,
): File? {
    val spec = currentBinaryenHostSpec() ?: return null
    val cacheRoot = resolveBinaryenDownloadRoot(gradleUserHome) ?: return null
    val installDir = File(cacheRoot, "binaryen-version_$DEFAULT_BINARYEN_VERSION")
    val targetExe = File(installDir, "bin/${spec.exeName}")
    if (targetExe.isFile && targetExe.canExecute()) return targetExe

    return synchronized(BINARYEN_DOWNLOAD_LOCK) {
        if (targetExe.isFile && targetExe.canExecute()) return@synchronized targetExe
        try {
            cacheRoot.mkdirs()
            val lockFile = File(cacheRoot, ".binaryen-version_$DEFAULT_BINARYEN_VERSION.lock")
            RandomAccessFile(lockFile, "rw").use { raf ->
                raf.channel.lock().use {
                    if (targetExe.isFile && targetExe.canExecute()) return@use targetExe
                    fetchAndInstallBinaryen(cacheRoot, installDir, targetExe, spec, releaseBaseUrl, logger)
                }
            }
        } catch (t: Throwable) {
            logger?.warn(
                "Failed to auto-download Binaryen version_$DEFAULT_BINARYEN_VERSION (${spec.platformTag}): ${t.message}",
            )
            null
        }
    }
}

private fun fetchAndInstallBinaryen(
    cacheRoot: File,
    installDir: File,
    targetExe: File,
    spec: BinaryenHostSpec,
    releaseBaseUrl: String,
    logger: Logger?,
): File? {
    val archiveName = "binaryen-version_$DEFAULT_BINARYEN_VERSION-${spec.platformTag}.tar.gz"
    val url = "${releaseBaseUrl.trimEnd('/')}/$archiveName"
    val uniqueSuffix = "${ProcessHandle.current().pid()}-${System.nanoTime()}"
    val tempArchive = File(cacheRoot, "$archiveName.part-$uniqueSuffix")
    val stagingDir = File(cacheRoot, "binaryen-version_$DEFAULT_BINARYEN_VERSION.stage-$uniqueSuffix")
    try {
        logger?.lifecycle(
            "Downloading Binaryen version_$DEFAULT_BINARYEN_VERSION (${spec.platformTag}) for Wasm optimization...",
        )
        val actualSha = downloadWithSha256(url, tempArchive)
        if (!actualSha.equals(spec.sha256, ignoreCase = true)) {
            throw GradleException(
                "SHA-256 mismatch for $archiveName: expected ${spec.sha256}, got $actualSha",
            )
        }
        stagingDir.mkdirs()
        extractBinaryenRuntimeFiles(tempArchive, stagingDir, spec.exeName)
        val stagedExe = File(stagingDir, "bin/${spec.exeName}")
        if (!stagedExe.isFile) {
            throw GradleException("Binaryen archive $archiveName did not contain bin/${spec.exeName}")
        }
        stagedExe.setExecutable(true, false)
        if (installDir.exists()) {
            if (targetExe.isFile && targetExe.canExecute()) return targetExe
            installDir.deleteRecursively()
        }
        try {
            Files.move(stagingDir.toPath(), installDir.toPath(), StandardCopyOption.ATOMIC_MOVE)
        } catch (_: Throwable) {
            Files.move(stagingDir.toPath(), installDir.toPath(), StandardCopyOption.REPLACE_EXISTING)
        }
        targetExe.setExecutable(true, false)
        return targetExe.takeIf { it.isFile && it.canExecute() }
    } finally {
        tempArchive.delete()
        if (stagingDir.exists()) stagingDir.deleteRecursively()
    }
}

private fun downloadWithSha256(url: String, destFile: File): String {
    val client = HttpClient.newBuilder()
        .followRedirects(HttpClient.Redirect.NORMAL)
        .connectTimeout(Duration.ofSeconds(30))
        .build()
    var lastError: Throwable? = null
    for (attempt in 1..3) {
        try {
            val request = HttpRequest.newBuilder(URI.create(url))
                .GET()
                .timeout(Duration.ofMinutes(3))
                .header("User-Agent", "nanowasm-kmp-gradle-plugin")
                .build()
            val response = client.send(request, HttpResponse.BodyHandlers.ofInputStream())
            if (response.statusCode() !in 200..299) {
                response.body().close()
                throw GradleException("HTTP ${response.statusCode()} downloading $url")
            }
            val digest = MessageDigest.getInstance("SHA-256")
            response.body().use { body ->
                DigestInputStream(body, digest).use { dis ->
                    destFile.outputStream().buffered().use { out ->
                        dis.copyTo(out)
                    }
                }
            }
            return digest.digest().joinToString("") { byte -> "%02x".format(byte) }
        } catch (t: Throwable) {
            lastError = t
            destFile.delete()
            if (attempt < 3) {
                Thread.sleep(attempt * 1000L)
            }
        }
    }
    throw lastError ?: GradleException("Failed to download $url")
}

private fun isBinaryenRuntimeEntry(relPath: String, exeName: String): Boolean {
    if (relPath == "bin/$exeName") return true
    if (relPath.startsWith("bin/") && relPath.endsWith(".dll", ignoreCase = true) && '/' !in relPath.removePrefix("bin/")) {
        return true
    }
    if (relPath.startsWith("lib/") && '/' !in relPath.removePrefix("lib/")) {
        val name = relPath.removePrefix("lib/")
        if (name.endsWith(".dylib") || name.endsWith(".so") || ".so." in name) return true
    }
    return false
}

internal fun extractBinaryenRuntimeFiles(archive: File, destRoot: File, exeName: String) {
    val destCanonical = destRoot.toPath().toAbsolutePath().normalize()
    val header = ByteArray(512)
    var nextLongName: String? = null
    var nextLongLink: String? = null
    var paxPath: String? = null
    var paxLinkPath: String? = null
    var paxSize: Long? = null

    GZIPInputStream(BufferedInputStream(archive.inputStream())).use { tar ->
        while (true) {
            if (!readFullyOrEof(tar, header)) break
            if (header.all { it == 0.toByte() }) break

            val rawName = parseTarString(header, 0, 100)
            val prefix = parseTarString(header, 345, 155)
            val rawLink = parseTarString(header, 157, 100)
            val rawSize = parseTarSize(header)
            val typeFlag = header[156].toInt().toChar()

            val effectiveName = paxPath ?: nextLongName ?: if (prefix.isNotEmpty()) "$prefix/$rawName" else rawName
            val effectiveLink = paxLinkPath ?: nextLongLink ?: rawLink
            val entrySize = paxSize ?: rawSize

            when (typeFlag) {
                'L' -> {
                    val data = readExactTarBytes(tar, entrySize)
                    skipTarPadding(tar, entrySize)
                    nextLongName = data.decodeToString().trimEnd('\u0000')
                    continue
                }
                'K' -> {
                    val data = readExactTarBytes(tar, entrySize)
                    skipTarPadding(tar, entrySize)
                    nextLongLink = data.decodeToString().trimEnd('\u0000')
                    continue
                }
                'x' -> {
                    val data = readExactTarBytes(tar, entrySize)
                    skipTarPadding(tar, entrySize)
                    val pax = parsePaxHeaders(data.decodeToString())
                    pax["path"]?.let { paxPath = it }
                    pax["linkpath"]?.let { paxLinkPath = it }
                    pax["size"]?.toLongOrNull()?.let { paxSize = it }
                    continue
                }
                'g' -> {
                    skipExact(tar, entrySize)
                    skipTarPadding(tar, entrySize)
                    continue
                }
            }

            nextLongName = null
            nextLongLink = null
            paxPath = null
            paxLinkPath = null
            paxSize = null

            val normalized = effectiveName.trimStart('/').replace('\\', '/')
            val stripped = normalized.substringAfter('/', missingDelimiterValue = "")
            val keep = stripped.isNotEmpty() &&
                !stripped.split('/').any { it == ".." || it.isEmpty() } &&
                isBinaryenRuntimeEntry(stripped, exeName)

            if (!keep) {
                skipExact(tar, entrySize)
                skipTarPadding(tar, entrySize)
                continue
            }

            val outPath = destCanonical.resolve(stripped).normalize()
            if (!outPath.startsWith(destCanonical)) {
                throw GradleException("Unsafe tar entry path: $effectiveName")
            }
            Files.createDirectories(outPath.parent)

            when (typeFlag) {
                '0', '\u0000' -> {
                    copyExactToFile(tar, entrySize, outPath)
                    skipTarPadding(tar, entrySize)
                    if (stripped.startsWith("bin/") || stripped.startsWith("lib/")) {
                        outPath.toFile().setExecutable(true, false)
                    }
                }
                '2' -> {
                    skipExact(tar, entrySize)
                    skipTarPadding(tar, entrySize)
                    Files.deleteIfExists(outPath)
                    Files.createSymbolicLink(outPath, Path.of(effectiveLink))
                }
                else -> {
                    skipExact(tar, entrySize)
                    skipTarPadding(tar, entrySize)
                }
            }
        }
    }
}

private fun parseTarString(buf: ByteArray, offset: Int, length: Int): String {
    var end = offset
    val limit = offset + length
    while (end < limit && buf[end] != 0.toByte()) end++
    return buf.copyOfRange(offset, end).decodeToString()
}

private fun parseTarSize(buf: ByteArray): Long {
    val offset = 124
    val length = 12
    val first = buf[offset].toInt() and 0xff
    if ((first and 0x80) != 0) {
        var value = (first and 0x7f).toLong()
        for (i in 1 until length) {
            value = (value shl 8) or (buf[offset + i].toLong() and 0xff)
        }
        return value
    }
    val text = parseTarString(buf, offset, length).trim()
    return if (text.isEmpty()) 0L else text.toLong(8)
}

private fun parsePaxHeaders(text: String): Map<String, String> {
    val result = linkedMapOf<String, String>()
    var idx = 0
    while (idx < text.length) {
        val space = text.indexOf(' ', idx)
        if (space <= idx) break
        val recLen = text.substring(idx, space).toIntOrNull() ?: break
        val end = (idx + recLen).coerceAtMost(text.length)
        val record = text.substring(space + 1, end).trimEnd('\n')
        val eq = record.indexOf('=')
        if (eq > 0) {
            result[record.substring(0, eq)] = record.substring(eq + 1)
        }
        if (recLen <= 0) break
        idx += recLen
    }
    return result
}

private fun readFullyOrEof(input: InputStream, buf: ByteArray): Boolean {
    var read = 0
    while (read < buf.size) {
        val n = input.read(buf, read, buf.size - read)
        if (n < 0) {
            if (read == 0) return false
            throw EOFException("Unexpected EOF in tar header")
        }
        read += n
    }
    return true
}

private fun readExactTarBytes(input: InputStream, size: Long): ByteArray {
    check(size in 0..Int.MAX_VALUE.toLong()) { "Tar metadata entry too large: $size" }
    val out = ByteArray(size.toInt())
    var offset = 0
    while (offset < out.size) {
        val n = input.read(out, offset, out.size - offset)
        if (n < 0) throw EOFException("Unexpected EOF in tar entry")
        offset += n
    }
    return out
}

private fun copyExactToFile(input: InputStream, size: Long, dest: Path) {
    val buf = ByteArray(65536)
    var remaining = size
    Files.newOutputStream(dest).buffered().use { out ->
        while (remaining > 0L) {
            val toRead = minOf(buf.size.toLong(), remaining).toInt()
            val n = input.read(buf, 0, toRead)
            if (n < 0) throw EOFException("Unexpected EOF while extracting $dest")
            out.write(buf, 0, n)
            remaining -= n.toLong()
        }
    }
}

private fun skipExact(input: InputStream, size: Long) {
    var remaining = size
    val buf = ByteArray(16384)
    while (remaining > 0L) {
        val toRead = minOf(buf.size.toLong(), remaining).toInt()
        val n = input.read(buf, 0, toRead)
        if (n < 0) throw EOFException("Unexpected EOF while skipping tar entry")
        remaining -= n.toLong()
    }
}

private fun skipTarPadding(input: InputStream, size: Long) {
    val rem = (size % 512L).toInt()
    if (rem != 0) {
        skipExact(input, (512 - rem).toLong())
    }
}

private fun findNewestBinaryenWasmOpt(root: File, exeName: String): File? {
    if (!root.isDirectory) return null
    val candidates = root.listFiles()
        .orEmpty()
        .filter { it.isDirectory && it.name.startsWith("binaryen-version_") }
        .sortedByDescending { parseBinaryenVersion(it.name) }
    for (dir in candidates) {
        val bin = File(dir, "bin/$exeName")
        if (bin.isFile && bin.canExecute()) return bin
    }
    return null
}

private fun parseBinaryenVersion(dirName: String): Int =
    dirName.removePrefix("binaryen-version_").substringBefore('.').toIntOrNull() ?: 0

internal fun runWasmOpt(
    wasmOpt: File,
    source: File,
    target: File,
    forRuntimeModule: Boolean,
    logger: Logger,
): Boolean {
    target.parentFile.mkdirs()
    val flags = if (forRuntimeModule) RUNTIME_WASM_OPT_FLAGS else OPEN_WORLD_WASM_OPT_FLAGS
    val cmd = buildList {
        add(wasmOpt.absolutePath)
        addAll(flags)
        add(source.absolutePath)
        add("-o")
        add(target.absolutePath)
    }
    val process = ProcessBuilder(cmd)
        .redirectErrorStream(true)
        .start()
    val output = process.inputStream.bufferedReader().use { it.readText() }
    val exitCode = process.waitFor()
    if (exitCode != 0) {
        throw GradleException(
            "Binaryen wasm-opt failed (exit $exitCode) for ${source.name}:\n${output.trim()}",
        )
    }
    val before = source.length()
    val after = target.length()
    if (before > 0L && after < before) {
        val savedPct = (before - after) * 100.0 / before.toDouble()
        logger.info(
            "wasm-opt ${source.name}: $before -> $after bytes (saved ${before - after} bytes, ${"%.1f".format(savedPct)}%)",
        )
    }
    return true
}

/**
 * Compacts Kotlin/Wasm's passive string literal pool (`seg[0]` chars + `seg[1]` `(offset, len)`
 * index pairs) after dead functions have been pruned.
 *
 * Strictly verifies that:
 * 1. `seg[0]` and `seg[1]` are passive data segments and `seg[0]` is only read via
 *    `array.new_data` inside 1-2 unexported, non-address-taken `(param i32) -> (ref ...)` helpers.
 * 2. Every `call` to those helpers in the entire module is immediately preceded by `i32.const <id>`.
 * 3. Every function body decodes cleanly to its exact byte boundary.
 *
 * Live strings are packed longest-first with substring sharing into a new `seg[0]` and dead
 * entries are zeroed in `seg[1]` without mutating any instructions or code offsets. If any safety
 * invariant does not hold, copies [source] to [target] unchanged and returns `false`.
 */
internal fun compactKotlinWasmStringPool(
    source: File,
    target: File,
    logger: Logger,
): Boolean {
    val bytes = source.readBytes()
    val compacted = tryCompactStringPoolBytes(bytes, source.name, logger) ?: bytes
    target.parentFile.mkdirs()
    target.writeBytes(compacted)
    return compacted !== bytes
}

private data class WasmSectionSlice(
    val id: Int,
    val start: Int,
    val payloadStart: Int,
    val payloadEnd: Int,
)

private class WasmDataSegment(
    val mode: Int,
    val headerBytes: ByteArray,
    val payload: ByteArray,
)

private data class StringHelperInfo(
    val funcIdx: Int,
    val elemBytes: Int,
)

private class ParsedModuleMeta(
    val sections: List<WasmSectionSlice>,
    val arrayElemBytesByType: Map<Int, Int>,
    val funcSigByType: Map<Int, Pair<Int, Int>>,
    val importedFuncCount: Int,
    val definedFuncTypes: IntArray,
    val exportedFuncs: Set<Int>,
    val segments: List<WasmDataSegment>,
)

private fun tryCompactStringPoolBytes(
    bytes: ByteArray,
    label: String,
    logger: Logger,
): ByteArray? {
    if (bytes.size < 8 || !bytes.copyOfRange(0, 8).contentEquals(WASM_MAGIC_HEADER)) return null
    val meta = parseModuleMeta(bytes) ?: return null
    if (meta.segments.size < 2) return null
    val seg0 = meta.segments[0]
    val seg1 = meta.segments[1]
    if (seg0.mode != 1 || seg1.mode != 1) return null
    if (seg1.payload.isEmpty() || (seg1.payload.size % 8) != 0) return null
    val entryCount = seg1.payload.size / 8

    val codeSec = meta.sections.firstOrNull { it.id == 10 } ?: return null
    val scan = scanCodeForStringHelpers(bytes, codeSec, meta) ?: return null
    if (scan.helpers.isEmpty() || scan.helpers.size > 2) return null

    val helperByFunc = scan.helpers.associateBy(StringHelperInfo::funcIdx)
    val nonCode = inspectNonCodeHelperRefs(bytes, meta.sections, helperByFunc, entryCount) ?: return null
    val helpersEscaped = scan.helpers.any { h ->
        h.funcIdx in meta.exportedFuncs || h.funcIdx in nonCode.elemRefFuncs || h.funcIdx in scan.refFuncs
    }
    val inferredElemBytes = inferEntryElemBytes(seg0.payload, seg1.payload, entryCount, scan.helpers) ?: return null

    val liveElemBytes: Map<Int, Int> = if (!helpersEscaped) {
        val codeLive = verifyAndCollectLiveStringIds(bytes, codeSec, helperByFunc, entryCount)
        if (codeLive != null) {
            val merged = HashMap<Int, Int>(codeLive.size + nonCode.globalStringIds.size)
            merged.putAll(codeLive)
            for (gid in nonCode.globalStringIds) {
                merged.putIfAbsent(gid, inferredElemBytes[gid])
            }
            merged
        } else {
            buildAllLiveMap(entryCount, inferredElemBytes)
        }
    } else {
        buildAllLiveMap(entryCount, inferredElemBytes)
    }
    if (liveElemBytes.isEmpty()) return null

    val newPoolAndTable = buildCompactedPool(seg0.payload, seg1.payload, entryCount, liveElemBytes) ?: return null
    val newSeg0 = newPoolAndTable.first
    val newSeg1 = newPoolAndTable.second
    if (newSeg0.size >= seg0.payload.size) return null

    val updatedSegments = meta.segments.mapIndexed { idx, seg ->
        when (idx) {
            0 -> WasmDataSegment(seg.mode, seg.headerBytes, newSeg0)
            1 -> WasmDataSegment(seg.mode, seg.headerBytes, newSeg1)
            else -> seg
        }
    }
    val rebuilt = rewriteDataSection(bytes, meta.sections, updatedSegments)
    val deadCount = entryCount - liveElemBytes.size
    logger.info(
        "string-pool $label: ${seg0.payload.size} -> ${newSeg0.size} B chars " +
            "(live ${liveElemBytes.size}/$entryCount, $deadCount dead, saved ${seg0.payload.size - newSeg0.size} B)",
    )
    return rebuilt
}

private fun parseModuleMeta(bytes: ByteArray): ParsedModuleMeta? {
    val sections = mutableListOf<WasmSectionSlice>()
    val r = WasmCursor(bytes, 8, bytes.size)
    while (r.pos < bytes.size) {
        val start = r.pos
        val id = r.readByte() ?: return null
        val len = r.readUleb32() ?: return null
        val payloadStart = r.pos
        val payloadEnd = payloadStart + len
        if (payloadEnd > bytes.size) return null
        sections += WasmSectionSlice(id, start, payloadStart, payloadEnd)
        r.pos = payloadEnd
    }

    val arrayElemBytes = hashMapOf<Int, Int>()
    val funcSigs = hashMapOf<Int, Pair<Int, Int>>()
    sections.firstOrNull { it.id == 1 }?.let { sec ->
        if (!parseTypeSectionMeta(bytes, sec, arrayElemBytes, funcSigs)) return null
    }

    var importedFuncs = 0
    sections.firstOrNull { it.id == 2 }?.let { sec ->
        importedFuncs = countImportedFuncs(bytes, sec) ?: return null
    }

    val definedFuncTypes = sections.firstOrNull { it.id == 3 }?.let { sec ->
        parseFunctionSectionTypes(bytes, sec) ?: return null
    } ?: IntArray(0)

    val exportedFuncs = hashSetOf<Int>()
    sections.firstOrNull { it.id == 7 }?.let { sec ->
        if (!collectExportedFuncs(bytes, sec, exportedFuncs)) return null
    }

    val dataSec = sections.firstOrNull { it.id == 11 } ?: return null
    val segments = parseDataSegments(bytes, dataSec) ?: return null

    return ParsedModuleMeta(
        sections = sections,
        arrayElemBytesByType = arrayElemBytes,
        funcSigByType = funcSigs,
        importedFuncCount = importedFuncs,
        definedFuncTypes = definedFuncTypes,
        exportedFuncs = exportedFuncs,
        segments = segments,
    )
}

private fun parseTypeSectionMeta(
    bytes: ByteArray,
    sec: WasmSectionSlice,
    arrayElemBytes: MutableMap<Int, Int>,
    funcSigs: MutableMap<Int, Pair<Int, Int>>,
): Boolean {
    val r = WasmCursor(bytes, sec.payloadStart, sec.payloadEnd)
    val groupCount = r.readUleb32() ?: return false
    var nextTypeIdx = 0
    for (g in 0 until groupCount) {
        val lead = r.peekByte() ?: return false
        if (lead == 0x4E) {
            r.pos++
            val subCount = r.readUleb32() ?: return false
            for (s in 0 until subCount) {
                if (!parseSubTypeMeta(r, nextTypeIdx++, arrayElemBytes, funcSigs)) return false
            }
        } else {
            if (!parseSubTypeMeta(r, nextTypeIdx++, arrayElemBytes, funcSigs)) return false
        }
    }
    return r.pos == sec.payloadEnd
}

private fun parseSubTypeMeta(
    r: WasmCursor,
    typeIdx: Int,
    arrayElemBytes: MutableMap<Int, Int>,
    funcSigs: MutableMap<Int, Pair<Int, Int>>,
): Boolean {
    val lead = r.peekByte() ?: return false
    if (lead == 0x50 || lead == 0x4F) {
        r.pos++
        val superCount = r.readUleb32() ?: return false
        for (i in 0 until superCount) {
            r.readUleb32() ?: return false
        }
    }
    val comp = r.readByte() ?: return false
    return when (comp) {
        0x60 -> {
            val params = r.readUleb32() ?: return false
            var firstParam = -1
            for (i in 0 until params) {
                val vt = r.peekByte() ?: return false
                if (i == 0) firstParam = vt
                if (!r.skipValType()) return false
            }
            val results = r.readUleb32() ?: return false
            var firstResult = -1
            for (i in 0 until results) {
                val vt = r.peekByte() ?: return false
                if (i == 0) firstResult = vt
                if (!r.skipValType()) return false
            }
            if (params == 1 && results == 1) {
                funcSigs[typeIdx] = firstParam to firstResult
            }
            true
        }
        0x5F -> {
            val fieldCount = r.readUleb32() ?: return false
            for (i in 0 until fieldCount) {
                if (!r.skipStorageType()) return false
                r.readByte() ?: return false
            }
            true
        }
        0x5E -> {
            val st = r.peekByte() ?: return false
            if (!r.skipStorageType()) return false
            r.readByte() ?: return false
            when (st) {
                0x78 -> arrayElemBytes[typeIdx] = 1
                0x77 -> arrayElemBytes[typeIdx] = 2
            }
            true
        }
        else -> false
    }
}

private fun countImportedFuncs(bytes: ByteArray, sec: WasmSectionSlice): Int? {
    val r = WasmCursor(bytes, sec.payloadStart, sec.payloadEnd)
    val count = r.readUleb32() ?: return null
    var funcs = 0
    for (i in 0 until count) {
        if (!r.skipName() || !r.skipName()) return null
        when (r.readByte() ?: return null) {
            0x00 -> {
                r.readUleb32() ?: return null
                funcs++
            }
            0x01 -> {
                if (!r.skipValType() || !r.skipLimits()) return null
            }
            0x02 -> {
                if (!r.skipLimits()) return null
            }
            0x03 -> {
                if (!r.skipValType()) return null
                r.readByte() ?: return null
            }
            0x04 -> {
                r.readByte() ?: return null
                r.readUleb32() ?: return null
            }
            else -> return null
        }
    }
    return if (r.pos == sec.payloadEnd) funcs else null
}

private fun parseFunctionSectionTypes(bytes: ByteArray, sec: WasmSectionSlice): IntArray? {
    val r = WasmCursor(bytes, sec.payloadStart, sec.payloadEnd)
    val count = r.readUleb32() ?: return null
    val out = IntArray(count)
    for (i in 0 until count) {
        out[i] = r.readUleb32() ?: return null
    }
    return if (r.pos == sec.payloadEnd) out else null
}

private fun collectExportedFuncs(
    bytes: ByteArray,
    sec: WasmSectionSlice,
    out: MutableSet<Int>,
): Boolean {
    val r = WasmCursor(bytes, sec.payloadStart, sec.payloadEnd)
    val count = r.readUleb32() ?: return false
    for (i in 0 until count) {
        if (!r.skipName()) return false
        val kind = r.readByte() ?: return false
        val idx = r.readUleb32() ?: return false
        if (kind == 0x00) out += idx
    }
    return r.pos == sec.payloadEnd
}

private fun parseDataSegments(bytes: ByteArray, sec: WasmSectionSlice): List<WasmDataSegment>? {
    val r = WasmCursor(bytes, sec.payloadStart, sec.payloadEnd)
    val count = r.readUleb32() ?: return null
    val out = ArrayList<WasmDataSegment>(count)
    for (i in 0 until count) {
        val hdrStart = r.pos
        val mode = r.readUleb32() ?: return null
        when (mode) {
            0 -> if (!skipConstExpr(r)) return null
            1 -> Unit
            2 -> {
                r.readUleb32() ?: return null
                if (!skipConstExpr(r)) return null
            }
            else -> return null
        }
        val hdrBytes = bytes.copyOfRange(hdrStart, r.pos)
        val payloadLen = r.readUleb32() ?: return null
        if (r.pos + payloadLen > sec.payloadEnd) return null
        val payload = bytes.copyOfRange(r.pos, r.pos + payloadLen)
        r.pos += payloadLen
        out += WasmDataSegment(mode, hdrBytes, payload)
    }
    return if (r.pos == sec.payloadEnd) out else null
}

private data class CodeHelperScan(
    val helpers: List<StringHelperInfo>,
    val refFuncs: Set<Int>,
)

private fun scanCodeForStringHelpers(
    bytes: ByteArray,
    codeSec: WasmSectionSlice,
    meta: ParsedModuleMeta,
): CodeHelperScan? {
    val r = WasmCursor(bytes, codeSec.payloadStart, codeSec.payloadEnd)
    val count = r.readUleb32() ?: return null
    if (count != meta.definedFuncTypes.size) return null
    val helpers = mutableListOf<StringHelperInfo>()
    val refFuncs = hashSetOf<Int>()

    for (i in 0 until count) {
        val bodySize = r.readUleb32() ?: return null
        val bodyEnd = r.pos + bodySize
        if (bodyEnd > codeSec.payloadEnd) return null
        val funcIdx = meta.importedFuncCount + i
        var seg0ArrayType = -1
        var seg0Uses = 0
        var invalidSeg0Use = false

        val ok = walkFunctionBody(bytes, r.pos, bodyEnd) { op, arg1, arg2 ->
            when (op) {
                WalkOp.REF_FUNC -> refFuncs += arg1
                WalkOp.ARRAY_NEW_DATA -> if (arg2 == 0) {
                    seg0Uses++
                    seg0ArrayType = arg1
                }
                WalkOp.DATA_OTHER -> if (arg1 == 0) {
                    invalidSeg0Use = true
                }
                else -> Unit
            }
        }
        if (!ok || invalidSeg0Use) return null
        if (seg0Uses > 0) {
            if (seg0Uses != 1) return null
            val sig = meta.funcSigByType[meta.definedFuncTypes[i]] ?: return null
            if (sig.first != 0x7F || (sig.second != 0x63 && sig.second != 0x64)) return null
            val elemBytes = meta.arrayElemBytesByType[seg0ArrayType] ?: return null
            helpers += StringHelperInfo(funcIdx, elemBytes)
        }
        r.pos = bodyEnd
    }
    return if (r.pos == codeSec.payloadEnd) CodeHelperScan(helpers, refFuncs) else null
}

private fun verifyAndCollectLiveStringIds(
    bytes: ByteArray,
    codeSec: WasmSectionSlice,
    helperByFunc: Map<Int, StringHelperInfo>,
    entryCount: Int,
): Map<Int, Int>? {
    val r = WasmCursor(bytes, codeSec.payloadStart, codeSec.payloadEnd)
    val count = r.readUleb32() ?: return null
    val live = hashMapOf<Int, Int>()

    for (i in 0 until count) {
        val bodySize = r.readUleb32() ?: return null
        val bodyEnd = r.pos + bodySize
        if (!scanBodyForLiveStringIds(bytes, r.pos, bodyEnd, helperByFunc, entryCount, live)) {
            return null
        }
        r.pos = bodyEnd
    }
    return live
}

private fun scanBodyForLiveStringIds(
    bytes: ByteArray,
    start: Int,
    end: Int,
    helperByFunc: Map<Int, StringHelperInfo>,
    entryCount: Int,
    live: MutableMap<Int, Int>,
): Boolean {
    var prevI32Const: Int? = null
    var failed = false
    val ok = walkFunctionBody(bytes, start, end) { op, arg1, _ ->
        when (op) {
            WalkOp.I32_CONST -> prevI32Const = arg1
            WalkOp.CALL -> {
                val helper = helperByFunc[arg1]
                if (helper != null && !recordLiveStringId(prevI32Const, helper.elemBytes, entryCount, live)) {
                    failed = true
                }
                prevI32Const = null
            }
            else -> prevI32Const = null
        }
    }
    return ok && !failed
}

private fun recordLiveStringId(
    id: Int?,
    elemBytes: Int,
    entryCount: Int,
    live: MutableMap<Int, Int>,
): Boolean {
    if (id == null || id !in 0 until entryCount) return false
    val existing = live[id]
    if (existing != null && existing != elemBytes) return false
    live[id] = elemBytes
    return true
}

private data class NonCodeHelperScan(
    val elemRefFuncs: Set<Int>,
    val globalStringIds: Set<Int>,
)

private fun inspectNonCodeHelperRefs(
    bytes: ByteArray,
    sections: List<WasmSectionSlice>,
    helperByFunc: Map<Int, StringHelperInfo>,
    entryCount: Int,
): NonCodeHelperScan? {
    val elemRefs = hashSetOf<Int>()
    val globalStringIds = hashSetOf<Int>()
    sections.firstOrNull { it.id == 6 }?.let { sec ->
        val r = WasmCursor(bytes, sec.payloadStart, sec.payloadEnd)
        val count = r.readUleb32() ?: return null
        for (i in 0 until count) {
            if (!r.skipValType()) return null
            r.readByte() ?: return null
            val gRefs = hashSetOf<Int>()
            val gConsts = mutableListOf<Int>()
            if (!skipConstExpr(r, gRefs, gConsts)) return null
            if (gRefs.any { it in helperByFunc }) {
                for (c in gConsts) {
                    if (c in 0 until entryCount) globalStringIds += c
                }
            }
        }
        if (r.pos != sec.payloadEnd) return null
    }
    sections.firstOrNull { it.id == 9 }?.let { sec ->
        val r = WasmCursor(bytes, sec.payloadStart, sec.payloadEnd)
        val count = r.readUleb32() ?: return null
        for (i in 0 until count) {
            if (!collectElementRefs(r, elemRefs)) return null
        }
        if (r.pos != sec.payloadEnd) return null
    }
    return NonCodeHelperScan(elemRefs, globalStringIds)
}

private fun inferEntryElemBytes(
    seg0: ByteArray,
    seg1: ByteArray,
    entryCount: Int,
    helpers: List<StringHelperInfo>,
): IntArray? {
    val singleElemBytes = helpers.map(StringHelperInfo::elemBytes).distinct().singleOrNull()
    if (singleElemBytes != null) return IntArray(entryCount) { singleElemBytes }

    val uniqueOffsets = sortedSetOf(seg0.size)
    for (i in 0 until entryCount) {
        val off = readLe32(seg1, i * 8)
        if (off < 0 || off > seg0.size) return null
        uniqueOffsets += off
    }
    val sorted = uniqueOffsets.toIntArray()
    val nextOffByOff = HashMap<Int, Int>(sorted.size * 2)
    for (k in 0 until sorted.lastIndex) {
        nextOffByOff[sorted[k]] = sorted[k + 1]
    }
    val out = IntArray(entryCount)
    for (i in 0 until entryCount) {
        val off = readLe32(seg1, i * 8)
        val count = readLe32(seg1, i * 8 + 4)
        if (count <= 0) {
            out[i] = 1
            continue
        }
        val span = (nextOffByOff[off] ?: seg0.size) - off
        out[i] = when {
            span == count -> 1
            span == count * 2 -> 2
            off + count * 2 <= seg0.size -> 2
            off + count <= seg0.size -> 1
            else -> return null
        }
    }
    return out
}

private fun buildAllLiveMap(entryCount: Int, elemBytes: IntArray): Map<Int, Int> {
    val out = HashMap<Int, Int>(entryCount * 2)
    for (i in 0 until entryCount) out[i] = elemBytes[i]
    return out
}

private fun collectElementRefs(r: WasmCursor, refs: MutableSet<Int>): Boolean {
    val flags = r.readUleb32() ?: return false
    return when (flags) {
        0 -> skipConstExpr(r, refs) && readFuncIndexVec(r, refs)
        1 -> r.readByte() != null && readFuncIndexVec(r, refs)
        3 -> {
            // Declarative element segment only permits ref.func; actual ref.func uses are
            // already checked across code and global initializers.
            r.readByte() != null && readFuncIndexVec(r, null)
        }
        2 -> r.readUleb32() != null &&
            skipConstExpr(r, refs) &&
            r.readByte() != null &&
            readFuncIndexVec(r, refs)
        4 -> skipConstExpr(r, refs) && readConstExprVec(r, refs)
        5 -> r.skipValType() && readConstExprVec(r, refs)
        7 -> r.skipValType() && readConstExprVec(r, null)
        6 -> r.readUleb32() != null &&
            skipConstExpr(r, refs) &&
            r.skipValType() &&
            readConstExprVec(r, refs)
        else -> false
    }
}

private fun readFuncIndexVec(r: WasmCursor, refs: MutableSet<Int>?): Boolean {
    val count = r.readUleb32() ?: return false
    for (i in 0 until count) {
        val idx = r.readUleb32() ?: return false
        if (refs != null) refs += idx
    }
    return true
}

private fun readConstExprVec(r: WasmCursor, refs: MutableSet<Int>?): Boolean {
    val count = r.readUleb32() ?: return false
    for (i in 0 until count) {
        if (!skipConstExpr(r, refs)) return false
    }
    return true
}

private fun buildCompactedPool(
    seg0: ByteArray,
    seg1: ByteArray,
    entryCount: Int,
    liveElemBytes: Map<Int, Int>,
): Pair<ByteArray, ByteArray>? {
    class LiveEntry(val id: Int, val count: Int, val slice: ByteArray)

    val entries = ArrayList<LiveEntry>(liveElemBytes.size)
    for (entry in liveElemBytes.entries) {
        val id = entry.key
        val elemBytes = entry.value
        val off = readLe32(seg1, id * 8)
        val count = readLe32(seg1, id * 8 + 4)
        val byteLen = count * elemBytes
        if (off < 0 || count < 0 || byteLen < 0 || off + byteLen > seg0.size) return null
        entries += LiveEntry(id, count, seg0.copyOfRange(off, off + byteLen))
    }
    entries.sortByDescending { it.slice.size }

    val packed = ByteArrayOutputStream(seg0.size)
    val packedBuf = ByteArray(seg0.size)
    var packedLen = 0
    val newSeg1 = ByteArray(entryCount * 8)
    val keyIndex = HashMap<Int, MutableList<Int>>(entries.size * 2)

    for (entry in entries) {
        val slice = entry.slice
        val newOff = if (slice.isEmpty()) {
            0
        } else {
            val existing = findSubstringOffset(packedBuf, packedLen, slice, keyIndex)
            if (existing >= 0) {
                existing
            } else {
                val off = packedLen
                slice.copyInto(packedBuf, off)
                packed.write(slice)
                packedLen += slice.size
                indexSubstrings(packedBuf, off, packedLen, keyIndex)
                off
            }
        }
        writeLe32(newSeg1, entry.id * 8, newOff)
        writeLe32(newSeg1, entry.id * 8 + 4, entry.count)
    }
    return packed.toByteArray() to newSeg1
}

private fun findSubstringOffset(
    haystack: ByteArray,
    hayLen: Int,
    needle: ByteArray,
    keyIndex: Map<Int, List<Int>>,
): Int {
    val nLen = needle.size
    if (nLen > hayLen) return -1
    if (nLen < 4) {
        for (i in 0..(hayLen - nLen)) {
            if (matchesAt(haystack, i, needle)) return i
        }
        return -1
    }
    val key = pack4(needle, 0)
    val positions = keyIndex[key] ?: return -1
    for (pos in positions) {
        if (pos + nLen <= hayLen && matchesAt(haystack, pos, needle)) return pos
    }
    return -1
}

private fun indexSubstrings(
    buf: ByteArray,
    from: Int,
    end: Int,
    keyIndex: MutableMap<Int, MutableList<Int>>,
) {
    val start = maxOf(0, from - 3)
    val last = end - 4
    for (i in start..last) {
        val key = pack4(buf, i)
        val bucket = keyIndex.getOrPut(key) { ArrayList(2) }
        if (bucket.size < 32) bucket += i
    }
}

private fun pack4(buf: ByteArray, off: Int): Int =
    (buf[off].toInt() and 0xFF) or
        ((buf[off + 1].toInt() and 0xFF) shl 8) or
        ((buf[off + 2].toInt() and 0xFF) shl 16) or
        ((buf[off + 3].toInt() and 0xFF) shl 24)

private fun matchesAt(haystack: ByteArray, pos: Int, needle: ByteArray): Boolean {
    for (i in needle.indices) {
        if (haystack[pos + i] != needle[i]) return false
    }
    return true
}

private fun rewriteDataSection(
    bytes: ByteArray,
    sections: List<WasmSectionSlice>,
    updatedSegments: List<WasmDataSegment>,
): ByteArray {
    val dataPayload = ByteArrayOutputStream()
    writeUleb32(dataPayload, updatedSegments.size)
    for (seg in updatedSegments) {
        dataPayload.write(seg.headerBytes)
        writeUleb32(dataPayload, seg.payload.size)
        dataPayload.write(seg.payload)
    }
    val dataPayloadBytes = dataPayload.toByteArray()

    val out = ByteArrayOutputStream(bytes.size)
    out.write(bytes, 0, 8)
    for (sec in sections) {
        if (sec.id == 11) {
            out.write(11)
            writeUleb32(out, dataPayloadBytes.size)
            out.write(dataPayloadBytes)
        } else {
            out.write(bytes, sec.start, sec.payloadEnd - sec.start)
        }
    }
    return out.toByteArray()
}

private enum class WalkOp {
    I32_CONST,
    CALL,
    REF_FUNC,
    ARRAY_NEW_DATA,
    DATA_OTHER,
    OTHER,
}

private fun walkFunctionBody(
    bytes: ByteArray,
    start: Int,
    end: Int,
    onOp: (WalkOp, Int, Int) -> Unit,
): Boolean {
    val r = WasmCursor(bytes, start, end)
    val localDeclCount = r.readUleb32() ?: return false
    for (i in 0 until localDeclCount) {
        r.readUleb32() ?: return false
        if (!r.skipValType()) return false
    }
    while (r.pos < end) {
        if (!stepInstruction(r, onOp)) return false
    }
    return r.pos == end
}

private fun skipConstExpr(
    r: WasmCursor,
    refFuncs: MutableSet<Int>? = null,
    i32Consts: MutableList<Int>? = null,
): Boolean {
    while (r.pos < r.end) {
        val op = r.peekByte() ?: return false
        if (op == 0x0B) {
            r.pos++
            return true
        }
        val ok = stepInstruction(r) { kind, arg1, _ ->
            when (kind) {
                WalkOp.REF_FUNC -> if (refFuncs != null) refFuncs += arg1
                WalkOp.I32_CONST -> if (i32Consts != null) i32Consts += arg1
                else -> Unit
            }
        }
        if (!ok) return false
    }
    return false
}

private fun stepInstruction(
    r: WasmCursor,
    onOp: (WalkOp, Int, Int) -> Unit,
): Boolean {
    val op = r.readByte() ?: return false
    when (op) {
        0x00, 0x01, 0x05, 0x0A, 0x0B, 0x0F, 0x19, 0x1A, 0x1B, 0xD1, 0xD3, 0xD4 -> onOp(WalkOp.OTHER, 0, 0)
        0x02, 0x03, 0x04, 0x06 -> {
            if (!r.skipBlockType()) return false
            onOp(WalkOp.OTHER, 0, 0)
        }
        0x07, 0x08, 0x09, 0x0C, 0x0D, 0x12, 0x14, 0x15, 0x18,
        0x20, 0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x3F, 0x40, 0xD5, 0xD6,
        -> {
            r.readUleb32() ?: return false
            onOp(WalkOp.OTHER, 0, 0)
        }
        0x0E -> {
            val count = r.readUleb32() ?: return false
            for (i in 0..count) r.readUleb32() ?: return false
            onOp(WalkOp.OTHER, 0, 0)
        }
        0x10 -> {
            val fn = r.readUleb32() ?: return false
            onOp(WalkOp.CALL, fn, 0)
        }
        0x11, 0x13 -> {
            r.readUleb32() ?: return false
            r.readUleb32() ?: return false
            onOp(WalkOp.OTHER, 0, 0)
        }
        0x1C -> {
            val count = r.readUleb32() ?: return false
            for (i in 0 until count) if (!r.skipValType()) return false
            onOp(WalkOp.OTHER, 0, 0)
        }
        0x1F -> {
            if (!skipTryTable(r)) return false
            onOp(WalkOp.OTHER, 0, 0)
        }
        in 0x28..0x3E -> {
            val flags = r.readUleb32() ?: return false
            if ((flags and 0x40) != 0) r.readUleb32() ?: return false
            r.readUleb64() ?: return false
            onOp(WalkOp.OTHER, 0, 0)
        }
        0x41 -> {
            val value = r.readSleb32() ?: return false
            onOp(WalkOp.I32_CONST, value, 0)
        }
        0x42 -> {
            r.readSleb64() ?: return false
            onOp(WalkOp.OTHER, 0, 0)
        }
        0x43 -> {
            if (!r.skipBytes(4)) return false
            onOp(WalkOp.OTHER, 0, 0)
        }
        0x44 -> {
            if (!r.skipBytes(8)) return false
            onOp(WalkOp.OTHER, 0, 0)
        }
        in 0x45..0xC4 -> onOp(WalkOp.OTHER, 0, 0)
        0xD0 -> {
            r.readSleb33() ?: return false
            onOp(WalkOp.OTHER, 0, 0)
        }
        0xD2 -> {
            val fn = r.readUleb32() ?: return false
            onOp(WalkOp.REF_FUNC, fn, 0)
        }
        0xFB -> return stepGcInstruction(r, onOp)
        0xFC -> return stepMiscInstruction(r, onOp)
        else -> return false
    }
    return true
}

private fun skipTryTable(r: WasmCursor): Boolean {
    if (!r.skipBlockType()) return false
    val count = r.readUleb32() ?: return false
    for (i in 0 until count) {
        when (r.readByte() ?: return false) {
            0x00, 0x01 -> {
                r.readUleb32() ?: return false
                r.readUleb32() ?: return false
            }
            0x02, 0x03 -> r.readUleb32() ?: return false
            else -> return false
        }
    }
    return true
}

private fun stepGcInstruction(r: WasmCursor, onOp: (WalkOp, Int, Int) -> Unit): Boolean {
    val sub = r.readUleb32() ?: return false
    when (sub) {
        0, 1, 6, 7, 11, 12, 13, 14, 16 -> {
            r.readUleb32() ?: return false
            onOp(WalkOp.OTHER, 0, 0)
        }
        2, 3, 4, 5, 8, 10, 17, 19 -> {
            r.readUleb32() ?: return false
            r.readUleb32() ?: return false
            onOp(WalkOp.OTHER, 0, 0)
        }
        9 -> {
            val typeIdx = r.readUleb32() ?: return false
            val dataIdx = r.readUleb32() ?: return false
            onOp(WalkOp.ARRAY_NEW_DATA, typeIdx, dataIdx)
        }
        15, 26, 27, 28, 29, 30 -> onOp(WalkOp.OTHER, 0, 0)
        18 -> {
            r.readUleb32() ?: return false
            val dataIdx = r.readUleb32() ?: return false
            onOp(WalkOp.DATA_OTHER, dataIdx, 0)
        }
        20, 21, 22, 23 -> {
            r.readSleb33() ?: return false
            onOp(WalkOp.OTHER, 0, 0)
        }
        24, 25 -> {
            r.readByte() ?: return false
            r.readUleb32() ?: return false
            r.readSleb33() ?: return false
            r.readSleb33() ?: return false
            onOp(WalkOp.OTHER, 0, 0)
        }
        else -> return false
    }
    return true
}

private fun stepMiscInstruction(r: WasmCursor, onOp: (WalkOp, Int, Int) -> Unit): Boolean {
    val sub = r.readUleb32() ?: return false
    when (sub) {
        in 0..7 -> onOp(WalkOp.OTHER, 0, 0)
        8 -> {
            val dataIdx = r.readUleb32() ?: return false
            r.readUleb32() ?: return false
            onOp(WalkOp.DATA_OTHER, dataIdx, 0)
        }
        9 -> {
            val dataIdx = r.readUleb32() ?: return false
            onOp(WalkOp.DATA_OTHER, dataIdx, 0)
        }
        10, 12, 14 -> {
            r.readUleb32() ?: return false
            r.readUleb32() ?: return false
            onOp(WalkOp.OTHER, 0, 0)
        }
        11, 13, 15, 16, 17 -> {
            r.readUleb32() ?: return false
            onOp(WalkOp.OTHER, 0, 0)
        }
        else -> return false
    }
    return true
}

private class WasmCursor(
    val data: ByteArray,
    var pos: Int,
    val end: Int,
) {
    fun peekByte(): Int? = if (pos < end) data[pos].toInt() and 0xFF else null

    fun readByte(): Int? = if (pos < end) data[pos++].toInt() and 0xFF else null

    fun skipBytes(count: Int): Boolean {
        if (pos + count > end) return false
        pos += count
        return true
    }

    fun readUleb32(): Int? {
        var value = 0
        var shift = 0
        while (pos < end) {
            val b = data[pos++].toInt() and 0xFF
            value = value or ((b and 0x7F) shl shift)
            if ((b and 0x80) == 0) return value
            shift += 7
            if (shift >= 35) return null
        }
        return null
    }

    fun readUleb64(): Long? {
        var result = 0L
        var shift = 0
        while (pos < end) {
            val b = data[pos++].toInt() and 0xFF
            result = result or ((b.toLong() and 0x7FL) shl shift)
            if ((b and 0x80) == 0) return result
            shift += 7
            if (shift >= 64) return null
        }
        return null
    }

    fun readSleb32(): Int? {
        var result = 0
        var shift = 0
        while (pos < end) {
            val b = data[pos++].toInt() and 0xFF
            result = result or ((b and 0x7F) shl shift)
            shift += 7
            if ((b and 0x80) == 0) {
                if (shift < 32 && (b and 0x40) != 0) result = result or (-1 shl shift)
                return result
            }
            if (shift >= 35) return null
        }
        return null
    }

    fun readSleb33(): Long? = readSleb64()

    fun readSleb64(): Long? {
        var result = 0L
        var shift = 0
        while (pos < end) {
            val b = data[pos++].toInt() and 0xFF
            result = result or ((b.toLong() and 0x7FL) shl shift)
            shift += 7
            if ((b and 0x80) == 0) {
                if (shift < 64 && (b and 0x40) != 0) result = result or (-1L shl shift)
                return result
            }
            if (shift >= 70) return null
        }
        return null
    }

    fun skipName(): Boolean {
        val len = readUleb32() ?: return false
        return skipBytes(len)
    }

    fun skipValType(): Boolean {
        val b = readByte() ?: return false
        if (b == 0x63 || b == 0x64) {
            readSleb33() ?: return false
        }
        return true
    }

    fun skipStorageType(): Boolean {
        val b = peekByte() ?: return false
        if (b == 0x78 || b == 0x77) {
            pos++
            return true
        }
        return skipValType()
    }

    fun skipBlockType(): Boolean {
        val b = readByte() ?: return false
        if (b == 0x40) return true
        if (b == 0x63 || b == 0x64) return readSleb33() != null
        if ((b and 0x80) == 0 && b >= 0x65) return true
        pos--
        return readSleb33() != null
    }

    fun skipLimits(): Boolean {
        val flags = readByte() ?: return false
        readUleb64() ?: return false
        if ((flags and 0x01) != 0) readUleb64() ?: return false
        return true
    }
}

private fun writeUleb32(out: ByteArrayOutputStream, value: Int) {
    var v = value
    do {
        var b = v and 0x7F
        v = v ushr 7
        if (v != 0) b = b or 0x80
        out.write(b)
    } while (v != 0)
}

private fun readLe32(bytes: ByteArray, offset: Int): Int =
    (bytes[offset].toInt() and 0xFF) or
        ((bytes[offset + 1].toInt() and 0xFF) shl 8) or
        ((bytes[offset + 2].toInt() and 0xFF) shl 16) or
        ((bytes[offset + 3].toInt() and 0xFF) shl 24)

private fun writeLe32(bytes: ByteArray, offset: Int, value: Int) {
    bytes[offset] = (value and 0xFF).toByte()
    bytes[offset + 1] = ((value ushr 8) and 0xFF).toByte()
    bytes[offset + 2] = ((value ushr 16) and 0xFF).toByte()
    bytes[offset + 3] = ((value ushr 24) and 0xFF).toByte()
}
