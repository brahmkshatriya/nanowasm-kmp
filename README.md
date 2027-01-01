# nanowasm-kmp

Ultra-lean Kotlin Multiplatform WasmGC + Exception Handling runtime, isolated worker process pool, WASI guest runtime, and Gradle plugins (`dev.brahmkshatriya.nanowasm`).

## Modules

- `dev.brahmkshatriya.nanowasm:lib`: Core NanoWasm KMP runtime targeting Android (`arm64-v8a`, `armeabi-v7a`, `x86`, `x86_64`, `riscv64`), JVM (`linux-x64`, `linux-arm64`), WasmJS, Linux (`x64`, `arm64`), Windows (`mingwX64`), macOS (`arm64`), and iOS (`arm64`, simulator `arm64`).
- `dev.brahmkshatriya.nanowasm:worker` — Process-isolated worker pool with embedded native worker binary on desktop targets and in-process fallback elsewhere.
- `dev.brahmkshatriya.nanowasm:guest-runtime` — Kotlin/Wasm (`wasmWasi`) extension guest runtime.
- `dev.brahmkshatriya.nanowasm:nanowasm-kmp-gradle-plugin` — `dev.brahmkshatriya.nanowasm.host` and `dev.brahmkshatriya.nanowasm.extension` Gradle plugins.

## License

Apache License 2.0. See [LICENSE](LICENSE).
