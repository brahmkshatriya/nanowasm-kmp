#!/usr/bin/env bash
set -euo pipefail

upper_ascii() {
    printf '%s' "$1" | tr '[:lower:]' '[:upper:]'
}

NATIVE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$NATIVE_DIR/../../.." && pwd)"

CORE_SOURCES=(
    nw_platform.c
    gc.c
    nw_helpers.c
    host_imports.c
    wasm_decode.c
    interp.c
    jit_x64.c
    jit_arm64.c
    jit_arm32.c
    jit_x86.c
    jit_rv64.c
    nanowasm_kmp_api.c
)

JNI_SOURCES=(
    nanowasm_kmp_jni.c
)

is_windows_host() {
    case "$(uname -s)" in
        MINGW*|MSYS*|CYGWIN*) return 0 ;;
        *) return 1 ;;
    esac
}

find_konan_dependency() {
    local pattern="$1"
    local konan_dir="${KONAN_DATA_DIR:-$HOME/.konan}"
    if is_windows_host && command -v cygpath >/dev/null 2>&1; then
        konan_dir="$(cygpath -u "$konan_dir")"
    fi
    local candidate
    for candidate in "$konan_dir"/dependencies/$pattern; do
        if [[ -d "$candidate" ]]; then
            printf '%s\n' "$candidate"
            return
        fi
    done
    echo "Kotlin/Native dependency not found: $pattern (under $konan_dir/dependencies)" >&2
    exit 1
}

find_linux_arm64_tool() {
    local tool="$1"
    local override_var="NANOWASM_LINUX_ARM64_$(upper_ascii "$tool")"
    local override="${!override_var:-}"
    if [[ -n "$override" ]]; then
        [[ -x "$override" ]] || { echo "$override_var is not executable: $override" >&2; exit 1; }
        printf '%s\n' "$override"
        return
    fi
    case "$(uname -m)" in
        aarch64|arm64)
            command -v "$tool" >/dev/null 2>&1 || { echo "Native ARM64 tool not found: $tool" >&2; exit 1; }
            command -v "$tool"
            return
            ;;
    esac
    local path_tool="aarch64-unknown-linux-gnu-$tool"
    if command -v "$path_tool" >/dev/null 2>&1; then
        command -v "$path_tool"
        return
    fi
    local candidate
    for candidate in "$HOME"/.konan/dependencies/aarch64-unknown-linux-gnu-gcc-*/bin/"$path_tool"; do
        if [[ -x "$candidate" ]]; then
            printf '%s\n' "$candidate"
            return
        fi
    done
    echo "Linux ARM64 cross tool not found: $path_tool (set $override_var)" >&2
    exit 1
}

find_python() {
    local candidate
    for candidate in python3 python; do
        if command -v "$candidate" >/dev/null 2>&1 && "$candidate" -c 'import sys' >/dev/null 2>&1; then
            command -v "$candidate"
            return
        fi
    done
    echo "Python 3 is required to pack the embedded nanowasm-kmp-worker payload" >&2
    exit 1
}

find_java_home() {
    local java_home="${JAVA_HOME:-}"
    if [[ -z "$java_home" ]] && command -v javac >/dev/null 2>&1; then
        java_home="$(dirname "$(dirname "$(readlink -f "$(command -v javac)")")")"
    fi
    if [[ -z "$java_home" || ! -f "$java_home/include/jni.h" ]]; then
        echo "JNI headers not found under JAVA_HOME=${java_home:-<unset>}" >&2
        exit 1
    fi
    printf '%s\n' "$java_home"
}

wait_pids() {
    local status=0
    local pid
    for pid in "$@"; do
        wait "$pid" || status=1
    done
    return "$status"
}

compile_static_lib() {
    local out="$1"
    local cc="$2"
    local ar="$3"
    shift 3
    local cflags=("$@")
    mkdir -p "$out"

    local objects=()
    local pids=()
    local src obj
    for src in "${CORE_SOURCES[@]}"; do
        obj="$out/${src%.c}.o"
        "$cc" "${cflags[@]}" -I"$NATIVE_DIR" -c "$NATIVE_DIR/$src" -o "$obj" &
        pids+=($!)
        objects+=("$obj")
    done
    wait_pids "${pids[@]}"
    rm -f "$out/libnanowasm_kmp.a"
    "$ar" rcs "$out/libnanowasm_kmp.a" "${objects[@]}"
}

build_linux_x64() {
    local cc="${NANOWASM_LINUX_X64_CC:-$(command -v clang || command -v cc)}"
    local ar="${NANOWASM_LINUX_X64_AR:-$(command -v ar)}"
    compile_static_lib "$ROOT/lib/build/native/linuxX64" "$cc" "$ar" \
        -std=c11 -O2 -fPIC -Wall -Wextra -Werror
}

build_linux_arm64() {
    local cc ar
    cc="$(find_linux_arm64_tool gcc)"
    ar="$(find_linux_arm64_tool ar)"
    local extra_cflags=()
    if "$cc" -mno-outline-atomics -x c -c /dev/null -o /dev/null 2>/dev/null; then
        extra_cflags+=(-mno-outline-atomics)
    fi
    compile_static_lib "$ROOT/lib/build/native/linuxArm64" "$cc" "$ar" \
        -std=c11 -O2 -fPIC -Wall -Wextra -Werror ${extra_cflags[@]+"${extra_cflags[@]}"}
}

resolve_windows_toolchain() {
    local mingw
    mingw="$(find_konan_dependency 'msys2-mingw-w64-x86_64-*')"
    if is_windows_host; then
        export PATH="$mingw/bin:$PATH"
        WIN_CC="${NANOWASM_WINDOWS_GCC:-$mingw/bin/gcc.exe}"
        WIN_AR="${NANOWASM_WINDOWS_AR:-$mingw/bin/ar.exe}"
        [[ -x "$WIN_CC" ]] || { echo "Kotlin/Native MinGW gcc not found: $WIN_CC" >&2; exit 1; }
        [[ -x "$WIN_AR" ]] || { echo "Kotlin/Native MinGW ar not found: $WIN_AR" >&2; exit 1; }
        WIN_CFLAGS=(-std=c11 -O2 -D_WIN32_WINNT=0x0601 -D__USE_MINGW_ANSI_STDIO=1 -Wall -Wextra -Werror)
    else
        local llvm
        llvm="$(find_konan_dependency 'llvm-*-x86_64-linux-essentials-*')"
        WIN_CC="$llvm/bin/clang"
        WIN_AR="$llvm/bin/llvm-ar"
        WIN_CFLAGS=(
            --target=x86_64-w64-windows-gnu --sysroot="$mingw"
            -isystem "$mingw/x86_64-w64-mingw32/include"
            -std=c11 -O2 -D_WIN32_WINNT=0x0601 -D__USE_MINGW_ANSI_STDIO=1 -Wall -Wextra -Werror
        )
    fi
}

build_windows_x64() {
    resolve_windows_toolchain
    compile_static_lib "$ROOT/lib/build/native/mingwX64" "$WIN_CC" "$WIN_AR" "${WIN_CFLAGS[@]}"
}

build_apple() {
    local konan_dir="$1"
    local sdk="$2"
    local arch="$3"
    local force_interp="${4:-0}"
    [[ "$(uname -s)" == "Darwin" ]] || { echo "$konan_dir native build requires macOS/Xcode" >&2; exit 1; }
    local sdk_path
    sdk_path="$(xcrun --sdk "$sdk" --show-sdk-path)"
    local cc
    cc="$(xcrun --sdk "$sdk" -f clang)"
    local ar
    ar="$(xcrun -f ar)"
    local flags=(-std=c11 -O2 -fPIC -D_DARWIN_C_SOURCE -Wall -Wextra -Werror -arch "$arch" -isysroot "$sdk_path")
    if [[ "$sdk" == "iphonesimulator" ]]; then
        flags+=(-mios-simulator-version-min="${IPHONEOS_DEPLOYMENT_TARGET:-15.0}")
    elif [[ "$sdk" == "iphoneos" ]]; then
        flags+=(-mios-version-min="${IPHONEOS_DEPLOYMENT_TARGET:-15.0}")
    fi
    [[ "$force_interp" == "1" ]] && flags+=(-DNW_FORCE_INTERPRETER=1)
    compile_static_lib "$ROOT/lib/build/native/$konan_dir" "$cc" "$ar" "${flags[@]}"
}

build_macos_x64() { build_apple macosX64 macosx x86_64 0; }
build_macos_arm64() { build_apple macosArm64 macosx arm64 0; }
build_ios_arm64() { build_apple iosArm64 iphoneos arm64 1; }
build_ios_simulator_arm64() { build_apple iosSimulatorArm64 iphonesimulator arm64 1; }

build_android_abi() {
    local abi="$1"
    local compiler="$2"
    local ndk="${ANDROID_NDK_HOME:-${ANDROID_HOME:-$HOME/Android/Sdk}/ndk/29.0.14206865}"
    local host_tag="linux-x86_64"
    [[ "$(uname -s)" == "Darwin" ]] && host_tag="darwin-x86_64"
    local cc="$ndk/toolchains/llvm/prebuilt/$host_tag/bin/$compiler"
    local out="$ROOT/lib/build/generated/jniLibs/$abi"

    if [[ ! -x "$cc" ]]; then
        echo "Android NDK compiler not found: $cc" >&2
        exit 1
    fi

    mkdir -p "$out"
    local jni_sources=()
    local src
    for src in "${CORE_SOURCES[@]}" "${JNI_SOURCES[@]}"; do
        jni_sources+=("$NATIVE_DIR/$src")
    done
    local linker_flags=(-Wl,--version-script="$NATIVE_DIR/nanowasm_kmp_jni.map" -Wl,--gc-sections)
    case "$abi" in
        arm64-v8a|x86_64|riscv64)
            linker_flags+=(-Wl,-z,max-page-size=16384)
            ;;
    esac
    "$cc" -std=c11 -O2 -fPIC -shared -fvisibility=hidden \
        -Wall -Wextra -Werror \
        -ffunction-sections -fdata-sections \
        -I"$NATIVE_DIR" \
        "${jni_sources[@]}" \
        "${linker_flags[@]}" \
        -lm -llog \
        -o "$out/libnanowasm_kmp.so"
}

build_android_all() {
    local pids=()
    local target
    for target in android-arm64 android-armv7a android-x86 android-x86_64 android-riscv64; do
        "$0" "$target" &
        pids+=($!)
    done
    wait_pids "${pids[@]}"
}

build_jvm_linux() {
    local out_name="$1"
    local cc="$2"
    local strip_tool="$3"
    shift 3
    local linker_flags=("$@")
    local out="$ROOT/lib/build/native/$out_name"
    local java_home
    java_home="$(find_java_home)"

    mkdir -p "$out"
    local jni_sources=()
    local src
    for src in "${CORE_SOURCES[@]}" "${JNI_SOURCES[@]}"; do
        jni_sources+=("$NATIVE_DIR/$src")
    done
    "$cc" -std=c11 -O2 -fPIC -shared -fvisibility=hidden \
        -Wall -Wextra -Werror \
        -ffunction-sections -fdata-sections -DNANOWASM_KMP_JNI \
        -I"$NATIVE_DIR" \
        -I"$java_home/include" -I"$java_home/include/linux" \
        "${jni_sources[@]}" \
        -Wl,--version-script="$NATIVE_DIR/nanowasm_kmp_jni.map" \
        "${linker_flags[@]}" \
        -lpthread -ldl -lm \
        -o "$out/libnanowasm_kmp.so"

    if [[ "${NANOWASM_KEEP_SYMBOLS:-0}" != "1" && -x "$strip_tool" ]]; then
        "$strip_tool" --strip-unneeded "$out/libnanowasm_kmp.so"
    fi
}

build_jvm_linux_x64() {
    local cc="${NANOWASM_LINUX_X64_CC:-$(command -v clang || command -v cc)}"
    local strip_tool="$(command -v strip || true)"
    local linker_flags=("-Wl,--gc-sections")
    if [[ "$cc" == *clang* ]] && command -v ld.lld >/dev/null 2>&1; then
        linker_flags+=("-fuse-ld=lld" "-Wl,--icf=all")
    fi
    build_jvm_linux jvmLinuxX64 "$cc" "$strip_tool" "${linker_flags[@]}"
}

build_jvm_linux_arm64() {
    local cc strip_tool
    cc="$(find_linux_arm64_tool gcc)"
    strip_tool="$(find_linux_arm64_tool strip)"
    build_jvm_linux jvmLinuxArm64 "$cc" "$strip_tool" "-Wl,--gc-sections"
}

pack_and_archive_worker_host() {
    local worker_bin="$1"
    local ext="$2"
    local worker_out="$3"
    local cc="$4"
    local ar="$5"
    shift 5
    local host_cflags=("$@")

    local py
    py="$(find_python)"
    local payload_c="$worker_out/nanowasm_kmp_worker_payload.c"
    "$py" "$ROOT/scripts/pack-worker-payload.py" "$worker_bin" "$payload_c" --ext "$ext"

    local host_obj="$worker_out/nanowasm_kmp_worker_host.o"
    local payload_obj="$worker_out/nanowasm_kmp_worker_payload.o"
    "$cc" "${host_cflags[@]}" -Wall -Wextra -Werror -I"$NATIVE_DIR" \
        -c "$NATIVE_DIR/nanowasm_kmp_worker_host.c" -o "$host_obj" &
    local p1=$!
    "$cc" "${host_cflags[@]}" -c "$payload_c" -o "$payload_obj" &
    local p2=$!
    wait_pids "$p1" "$p2"

    rm -f "$worker_out/libnanowasm_kmp_worker_host.a"
    "$ar" rcs "$worker_out/libnanowasm_kmp_worker_host.a" "$host_obj" "$payload_obj"
}

build_worker_linux() {
    local konan_dir="$1"
    local bridge_fn="$2"
    local cc="$3"
    local ar="$4"
    shift 4
    local extra_cflags=("$@")

    local lib_out="$ROOT/lib/build/native/$konan_dir"
    if [[ ! -f "$lib_out/libnanowasm_kmp.a" ]]; then
        "$bridge_fn"
    fi
    local worker_out="$ROOT/lib/worker/build/native/$konan_dir"
    mkdir -p "$worker_out"
    local worker_bin="$worker_out/nanowasm-kmp-worker"
    "$cc" -std=c11 -O2 -Wall -Wextra -Werror -s ${extra_cflags[@]+"${extra_cflags[@]}"} \
        -ffunction-sections -fdata-sections -Wl,--gc-sections \
        -I"$NATIVE_DIR" \
        "$NATIVE_DIR/nanowasm_kmp_worker.c" \
        "$lib_out/libnanowasm_kmp.a" \
        -lpthread -ldl -lm \
        -o "$worker_bin"
    pack_and_archive_worker_host "$worker_bin" "" "$worker_out" "$cc" "$ar" \
        -std=c11 -O2 -fPIC ${extra_cflags[@]+"${extra_cflags[@]}"}
}

build_worker_linux_x64() {
    local cc="${NANOWASM_LINUX_X64_CC:-$(command -v clang || command -v cc)}"
    local ar="${NANOWASM_LINUX_X64_AR:-$(command -v ar)}"
    build_worker_linux linuxX64 build_linux_x64 "$cc" "$ar"
}

build_worker_linux_arm64() {
    local cc ar
    cc="$(find_linux_arm64_tool gcc)"
    ar="$(find_linux_arm64_tool ar)"
    local extra_cflags=()
    if "$cc" -mno-outline-atomics -x c -c /dev/null -o /dev/null 2>/dev/null; then
        extra_cflags+=(-mno-outline-atomics)
    fi
    build_worker_linux linuxArm64 build_linux_arm64 "$cc" "$ar" ${extra_cflags[@]+"${extra_cflags[@]}"}
}

build_worker_macos_arm64() {
    [[ "$(uname -s)" == "Darwin" ]] || { echo "macosArm64 worker requires macOS/Xcode" >&2; exit 1; }
    local lib_out="$ROOT/lib/build/native/macosArm64"
    if [[ ! -f "$lib_out/libnanowasm_kmp.a" ]]; then
        build_macos_arm64
    fi
    local worker_out="$ROOT/lib/worker/build/native/macosArm64"
    mkdir -p "$worker_out"
    local sdk_path
    sdk_path="$(xcrun --sdk macosx --show-sdk-path)"
    local cc
    cc="$(xcrun --sdk macosx -f clang)"
    local ar
    ar="$(xcrun -f ar)"
    local strip_tool
    strip_tool="$(xcrun -f strip)"
    local worker_bin="$worker_out/nanowasm-kmp-worker"
    "$cc" -std=c11 -O2 -Wall -Wextra -Werror -D_DARWIN_C_SOURCE \
        -arch arm64 -isysroot "$sdk_path" \
        -Wl,-dead_strip \
        -I"$NATIVE_DIR" \
        "$NATIVE_DIR/nanowasm_kmp_worker.c" \
        "$lib_out/libnanowasm_kmp.a" \
        -lm \
        -o "$worker_bin"
    "$strip_tool" -x "$worker_bin"
    pack_and_archive_worker_host "$worker_bin" "" "$worker_out" "$cc" "$ar" \
        -std=c11 -O2 -fPIC -D_DARWIN_C_SOURCE -arch arm64 -isysroot "$sdk_path"
}

build_worker_windows_x64() {
    local lib_out="$ROOT/lib/build/native/mingwX64"
    if [[ ! -f "$lib_out/libnanowasm_kmp.a" ]]; then
        build_windows_x64
    fi
    resolve_windows_toolchain
    local worker_out="$ROOT/lib/worker/build/native/mingwX64"
    mkdir -p "$worker_out"
    local worker_bin="$worker_out/nanowasm-kmp-worker.exe"
    "$WIN_CC" "${WIN_CFLAGS[@]}" -s \
        -ffunction-sections -fdata-sections -Wl,--gc-sections \
        -I"$NATIVE_DIR" \
        "$NATIVE_DIR/nanowasm_kmp_worker.c" \
        "$lib_out/libnanowasm_kmp.a" \
        -static-libgcc -Wl,-Bstatic -lpthread -Wl,-Bdynamic \
        -lws2_32 -lbcrypt -lm \
        -o "$worker_bin"
    pack_and_archive_worker_host "$worker_bin" ".exe" "$worker_out" "$WIN_CC" "$WIN_AR" "${WIN_CFLAGS[@]}"
}

case "${1:-}" in
    linux-x64) build_linux_x64 ;;
    linux-arm64) build_linux_arm64 ;;
    windows-x64) build_windows_x64 ;;
    macos-x64) build_macos_x64 ;;
    macos-arm64) build_macos_arm64 ;;
    ios-arm64) build_ios_arm64 ;;
    ios-simulator-arm64) build_ios_simulator_arm64 ;;
    android-arm64) build_android_abi arm64-v8a aarch64-linux-android24-clang ;;
    android-armv7a) build_android_abi armeabi-v7a armv7a-linux-androideabi24-clang ;;
    android-x86) build_android_abi x86 i686-linux-android24-clang ;;
    android-x86_64) build_android_abi x86_64 x86_64-linux-android24-clang ;;
    android-riscv64) build_android_abi riscv64 riscv64-linux-android35-clang ;;
    android-all) build_android_all ;;
    jvm-linux-x64) build_jvm_linux_x64 ;;
    jvm-linux-arm64) build_jvm_linux_arm64 ;;
    jvm-linux-all)
        build_jvm_linux_x64
        build_jvm_linux_arm64
        ;;
    worker-linux-x64) build_worker_linux_x64 ;;
    worker-linux-arm64) build_worker_linux_arm64 ;;
    worker-macos-arm64) build_worker_macos_arm64 ;;
    worker-windows-x64) build_worker_windows_x64 ;;
    *)
        echo "usage: $0 {linux-x64|linux-arm64|windows-x64|macos-x64|macos-arm64|ios-arm64|ios-simulator-arm64|android-arm64|android-armv7a|android-x86|android-x86_64|android-riscv64|android-all|jvm-linux-x64|jvm-linux-arm64|jvm-linux-all|worker-linux-x64|worker-linux-arm64|worker-macos-arm64|worker-windows-x64}" >&2
        exit 2
        ;;
esac
