package dev.brahmkshatriya.nanowasm.internal

import java.io.File

internal actual object PlatformNativeLoader {
    actual fun load() {
        System.loadLibrary("nanowasm_kmp")
    }

    actual fun cacheDirectory(): String? =
        System.getProperty("nanowasm.kmp.cacheDir")
            ?.takeIf(String::isNotBlank)
            ?: System.getProperty("java.io.tmpdir")
                ?.takeIf(String::isNotBlank)
                ?.let { File(it, "nanowasm-kmp").absolutePath }
}
