#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
repository="${1:?Usage: verify-nanowasm-consumer.sh REPOSITORY VERSION}"
version="${2:?Usage: verify-nanowasm-consumer.sh REPOSITORY VERSION}"
repository="$(realpath "$repository")"
work="$(mktemp -d "${TMPDIR:-/tmp}/nanowasm-consumer.XXXXXX")"
trap 'rm -rf "$work"' EXIT

cat > "$work/settings.gradle.kts" <<EOF
pluginManagement {
    repositories {
        maven { url = uri("$repository") }
        gradlePluginPortal()
        mavenCentral()
    }
}
dependencyResolutionManagement {
    repositories {
        exclusiveContent {
            forRepository { maven { url = uri("$repository") } }
            filter {
                includeGroup("dev.brahmkshatriya.nanowasm")
                includeGroup("dev.brahmkshatriya.nanowasm.host")
                includeGroup("dev.brahmkshatriya.nanowasm.extension")
            }
        }
        mavenCentral()
    }
}
rootProject.name = "nanowasm-host-consumer"
EOF
cat > "$work/build.gradle.kts" <<EOF
plugins {
    kotlin("multiplatform") version "2.5.0"
}

kotlin {
    linuxX64 {
        binaries.executable()
    }
    sourceSets.commonMain.dependencies {
        implementation("dev.brahmkshatriya.nanowasm:lib:$version")
        implementation("dev.brahmkshatriya.nanowasm:worker:$version")
    }
}
EOF
mkdir -p "$work/src/linuxX64Main/kotlin"
cat > "$work/src/linuxX64Main/kotlin/Main.kt" <<'EOF'
import dev.brahmkshatriya.nanowasm.NanoWasmLimits
import dev.brahmkshatriya.nanowasm.worker.NanoWasmProcessWorkerPool

fun main() {
    check(NanoWasmLimits().maxMemoryBytes > 0)
    NanoWasmProcessWorkerPool().use { pool ->
        check(pool.isProcessIsolationSupported)
    }
}
EOF

"$root/gradlew" -p "$work" --no-daemon --stacktrace linkDebugExecutableLinuxX64
"$work/build/bin/linuxX64/debugExecutable/nanowasm-host-consumer.kexe"

echo 'plugins { id("dev.brahmkshatriya.nanowasm.extension") version "'"$version"'" }' > "$work/build.gradle.kts"
"$root/gradlew" -p "$work" --no-daemon --stacktrace dependencies --configuration wasmWasiMainCompileOnly > "$work/plugin-dependencies.txt"
grep -F "dev.brahmkshatriya.nanowasm:guest-runtime:$version" "$work/plugin-dependencies.txt" >/dev/null
if grep -F "dev.brahmkshatriya.nanowasm:guest-runtime:$version FAILED" "$work/plugin-dependencies.txt" >/dev/null; then
    echo "Published Gradle plugin could not resolve guest-runtime:$version" >&2
    exit 1
fi

echo "Verified external Linux consumer link and Gradle plugin guest-runtime resolution for $version"
