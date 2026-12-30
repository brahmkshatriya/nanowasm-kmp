package dev.brahmkshatriya.nanowasm.internal

import java.nio.file.Files
import java.nio.file.Paths
import java.nio.file.StandardCopyOption

internal actual object PlatformNativeLoader {
    private var loaded = false

    actual fun load() {
        if (loaded) return
        synchronized(this) {
            if (loaded) return
            runCatching { System.loadLibrary("nanowasm_kmp") }
                .getOrElse { loadBundledLibrary(it) }
            loaded = true
        }
    }

    private fun loadBundledLibrary(cause: Throwable) {
        val os = System.getProperty("os.name").lowercase()
        check(os.contains("linux")) { "NanoWasm JVM native library is unsupported on $os" }
        val resourceArch = when (System.getProperty("os.arch").lowercase()) {
            "amd64", "x86_64" -> "linux-x64"
            "aarch64", "arm64" -> "linux-arm64"
            else -> error("NanoWasm JVM native library is unsupported on ${System.getProperty("os.arch")}")
        }
        val resource = PlatformNativeLoader::class.java
            .getResourceAsStream("/native/$resourceArch/libnanowasm_kmp.so")
            ?: throw IllegalStateException("NanoWasm JVM native library is unavailable for $resourceArch", cause)
        val extracted = Files.createTempFile("nanowasm-kmp-", ".so")
        extracted.toFile().deleteOnExit()
        resource.use { input ->
            Files.copy(input, extracted, StandardCopyOption.REPLACE_EXISTING)
        }
        System.load(extracted.toAbsolutePath().toString())
    }

    actual fun cacheDirectory(): String? =
        System.getProperty("user.home")
            ?.takeIf(String::isNotBlank)
            ?.let { Paths.get(it, ".cache", "nanowasm-kmp").toString() }
}
