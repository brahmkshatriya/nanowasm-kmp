package dev.brahmkshatriya.nanowasm.worker

import dev.brahmkshatriya.nanowasm.NanoWasmExtensionException
import dev.brahmkshatriya.nanowasm.NanoWasmExtensionLogEvent
import dev.brahmkshatriya.nanowasm.NanoWasmExtensionLogger
import dev.brahmkshatriya.nanowasm.NanoWasmExtensionManifest
import dev.brahmkshatriya.nanowasm.NanoWasmExtensionStorage
import dev.brahmkshatriya.nanowasm.NanoWasmExtensionTransport
import dev.brahmkshatriya.nanowasm.NanoWasmHostServiceDispatcher
import dev.brahmkshatriya.nanowasm.NanoWasmHostServices
import dev.brahmkshatriya.nanowasm.NanoWasmLimits
import dev.brahmkshatriya.nanowasm.NanoWasmLoadedExtension
import dev.brahmkshatriya.nanowasm.NanoWasmPermissionDeniedException
import dev.brahmkshatriya.nanowasm.NanoWasmRuntime
import dev.brahmkshatriya.nanowasm.NanoWasmTimeoutException
import dev.brahmkshatriya.nanowasm.NanoWasmUnboundedWaitContext
import dev.brahmkshatriya.nanowasm.loadNanoWasmExtensionWithTransport
import dev.brahmkshatriya.nanowasm.worker.cinterop.*
import kotlin.concurrent.atomics.AtomicInt
import kotlin.concurrent.atomics.ExperimentalAtomicApi
import kotlin.concurrent.atomics.plusAssign
import kotlin.coroutines.coroutineContext
import kotlin.time.Duration
import kotlin.time.Duration.Companion.milliseconds
import kotlin.time.Duration.Companion.seconds
import kotlin.time.TimeSource
import kotlinx.cinterop.ByteVar
import kotlinx.cinterop.CPointer
import kotlinx.cinterop.CPointerVar
import kotlinx.cinterop.ExperimentalForeignApi
import kotlinx.cinterop.IntVar
import kotlinx.cinterop.UByteVar
import kotlinx.cinterop.addressOf
import kotlinx.cinterop.alloc
import kotlinx.cinterop.allocArray
import kotlinx.cinterop.convert
import kotlinx.cinterop.cstr
import kotlinx.cinterop.memScoped
import kotlinx.cinterop.ptr
import kotlinx.cinterop.readBytes
import kotlinx.cinterop.reinterpret
import kotlinx.cinterop.set
import kotlinx.cinterop.toKString
import kotlinx.cinterop.usePinned
import kotlinx.cinterop.value
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.IO
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.delay
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.Semaphore
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeoutOrNull
import platform.posix.size_tVar

private val WORKER_CONNECT_TIMEOUT = 15.seconds
private val ZYGOTE_CONNECT_TIMEOUT = 90.seconds
private val ZYGOTE_RETRY_COOLDOWN = 15.seconds
private val WORKER_INIT_TIMEOUT = 90.seconds
private val WORKER_SHUTDOWN_TIMEOUT = 1_500.milliseconds
private val WORKER_KILL_GRACE_PERIOD = 300.milliseconds
private const val ACCEPT_POLL_SLICE_MS = 200L
private const val PATH_BUFFER_BYTES = 4096
private const val ERR_BUFFER_BYTES = 512

private val processCleanupScope = CoroutineScope(SupervisorJob() + Dispatchers.IO)

private inline fun <T> Mutex.withSyncLock(crossinline block: () -> T): T {
    if (tryLock()) {
        return try {
            block()
        } finally {
            unlock()
        }
    }
    return runBlocking { withLock { block() } }
}

internal actual fun createPlatformNanoWasmWorkerPool(
    config: NanoWasmWorkerConfig,
): PlatformNanoWasmWorkerPool = DesktopNativeNanoWasmWorkerPool(config)

private class SpawnedWorker(
    val pid: Long,
    val zygote: DesktopWasmZygoteConnection?,
)

private sealed class ZygoteSpawnResult {
    class Success(val pid: Long) : ZygoteSpawnResult()
    data object SpawnRejected : ZygoteSpawnResult()
    data object ConnectionBroken : ZygoteSpawnResult()
}

private sealed interface RuntimeDirectoryResolution {
    data object None : RuntimeDirectoryResolution
    class Directory(val path: String) : RuntimeDirectoryResolution
    data object MaterializeFailed : RuntimeDirectoryResolution
}

@OptIn(ExperimentalForeignApi::class, ExperimentalAtomicApi::class)
private class ManagedIpcConn(
    private val raw: CPointer<nanowasm_kmp_ipc_conn_t>,
) {
    private val state = AtomicInt(2)

    inline fun <R> use(block: (CPointer<nanowasm_kmp_ipc_conn_t>) -> R): R? {
        if (!tryAcquire()) return null
        return try {
            block(raw)
        } finally {
            release()
        }
    }

    fun shutdown() {
        use { nanowasm_kmp_ipc_conn_shutdown(it) }
    }

    fun close() {
        while (true) {
            val current = state.load()
            if ((current and 1) != 0) return
            if (state.compareAndSet(current, current or 1)) {
                nanowasm_kmp_ipc_conn_shutdown(raw)
                release()
                return
            }
        }
    }

    private fun tryAcquire(): Boolean {
        while (true) {
            val current = state.load()
            if ((current and 1) != 0) return false
            if (state.compareAndSet(current, current + 2)) return true
        }
    }

    private fun release() {
        val remaining = state.addAndFetch(-2)
        if ((remaining ushr 1) == 0) nanowasm_kmp_ipc_conn_close(raw)
    }
}

@OptIn(ExperimentalForeignApi::class, ExperimentalAtomicApi::class)
private class DesktopNativeNanoWasmWorkerPool(
    private val config: NanoWasmWorkerConfig,
) : PlatformNanoWasmWorkerPool {
    private val workerExeMutex = Mutex()
    private val runtimeCacheMutex = Mutex()
    private val zygoteMutex = Mutex()
    private val zygoteMapMutex = Mutex()
    private val poolClosed = AtomicInt(0)
    private var resolvedWorkerExe: String? = null
    private val zygotes = mutableMapOf<String, DesktopWasmZygoteConnection>()
    private val retiredZygotes = mutableSetOf<DesktopWasmZygoteConnection>()
    private val zygoteCooldownUntil = mutableMapOf<String, TimeSource.Monotonic.ValueTimeMark>()

    override val isSupported: Boolean = true

    override suspend fun <T> tryLoadExtension(
        wasm: ByteArray,
        extensionId: String,
        extensionName: String,
        runtime: NanoWasmRuntime?,
        runtimeLoader: (suspend () -> NanoWasmRuntime?)?,
        manifest: NanoWasmExtensionManifest?,
        services: NanoWasmHostServices,
        limits: NanoWasmLimits,
        maxArgumentBytes: Int,
        maxResultBytes: Int,
        proxyFactory: (NanoWasmExtensionTransport) -> T,
    ): NanoWasmLoadedExtension<T>? {
        if (poolClosed.load() != 0) return null
        val workerExe = resolveWorkerExecutable() ?: return null
        val runtimeDir = when (val resolved = resolveRuntimeDirectory(runtime, runtimeLoader)) {
            RuntimeDirectoryResolution.None -> null
            is RuntimeDirectoryResolution.Directory -> resolved.path
            RuntimeDirectoryResolution.MaterializeFailed -> return null
        }
        val serverHandle = createLoopbackServer() ?: return null
        val token = generateWorkerAuthToken() ?: run {
            nanowasm_kmp_ipc_server_close(serverHandle.server)
            return null
        }

        val spawned = spawnWorkerProcess(
            workerExe = workerExe,
            runtimeDir = runtimeDir,
            port = serverHandle.port,
            token = token,
            extensionName = extensionName,
            extensionId = extensionId,
        ) ?: run {
            nanowasm_kmp_ipc_server_close(serverHandle.server)
            return null
        }

        val rawConn = try {
            acceptAuthenticatedConnection(serverHandle.server, token, WORKER_CONNECT_TIMEOUT, spawned.pid)
        } catch (ce: CancellationException) {
            withContext(NonCancellable) { cleanupUnconnectedWorker(spawned) }
            throw ce
        } finally {
            nanowasm_kmp_ipc_server_close(serverHandle.server)
        } ?: run {
            withContext(NonCancellable) { cleanupUnconnectedWorker(spawned) }
            return null
        }

        val managedConn = ManagedIpcConn(rawConn)
        val hasHttpServices = hasAnyHostService(services)
        val dispatcher = createServiceDispatcherOrCleanup(
            hasHttpServices = hasHttpServices,
            services = services,
            extensionId = extensionId.ifBlank { manifest?.id },
            maxHostCallBytes = limits.maxHostCallBytes,
            managedConn = managedConn,
            spawned = spawned,
        )

        val transport = ProcessNanoWasmExtensionTransport(
            extensionName = extensionName.ifBlank { "wasm" },
            childPid = spawned.pid,
            zygote = spawned.zygote,
            conn = managedConn,
            serviceDispatcher = dispatcher,
            maxArgumentBytes = maxArgumentBytes,
            maxHttpResponseBytes = limits.maxHttpResponseBytes,
        )
        return try {
            transport.initialize(limits, maxResultBytes, hasHttpServices, services.storage, wasm)
            loadNanoWasmExtensionWithTransport(
                transport = transport,
                manifest = manifest,
                logger = services.logger ?: config.logger,
                closeHostServices = { transport.shutdownGracefully() },
                proxyFactory = proxyFactory,
            )
        } catch (ce: CancellationException) {
            withContext(NonCancellable) { transport.shutdownGracefully() }
            throw ce
        } catch (failure: Throwable) {
            withContext(NonCancellable) { transport.shutdownGracefully() }
            throw failure
        }
    }

    private suspend fun createServiceDispatcherOrCleanup(
        hasHttpServices: Boolean,
        services: NanoWasmHostServices,
        extensionId: String?,
        maxHostCallBytes: Int,
        managedConn: ManagedIpcConn,
        spawned: SpawnedWorker,
    ): NanoWasmHostServiceDispatcher? = try {
        if (hasHttpServices) {
            services.createServiceDispatcher(extensionId = extensionId, maxHostCallBytes = maxHostCallBytes)
        } else {
            null
        }
    } catch (failure: Throwable) {
        managedConn.close()
        withContext(NonCancellable) { cleanupUnconnectedWorker(spawned) }
        throw failure
    }

    override fun close() {
        if (!poolClosed.compareAndSet(0, 1)) return
        val toClose = zygoteMapMutex.withSyncLock {
            val all = ArrayList<DesktopWasmZygoteConnection>(zygotes.size + retiredZygotes.size)
            all.addAll(zygotes.values)
            all.addAll(retiredZygotes)
            zygotes.clear()
            retiredZygotes.clear()
            zygoteCooldownUntil.clear()
            all
        }
        toClose.forEach { it.close() }
    }

    private suspend fun cleanupUnconnectedWorker(spawned: SpawnedWorker) {
        val z = spawned.zygote
        if (z != null) {
            try {
                z.killWorker(spawned.pid, force = true)
            } finally {
                z.releaseWorker()
            }
            return
        }
        withContext(Dispatchers.IO) { killAndReapDirectChildBlocking(spawned.pid) }
    }

    private suspend fun resolveWorkerExecutable(): String? = workerExeMutex.withLock {
        resolvedWorkerExe?.let { return@withLock it }
        val resolved = withContext(Dispatchers.IO) { resolveWorkerExecutableBlocking() }
        if (resolved != null) resolvedWorkerExe = resolved
        resolved
    }

    private fun resolveWorkerExecutableBlocking(): String? {
        config.workerExecutablePath?.trim()?.takeIf { it.isNotEmpty() }?.let { explicit ->
            if (nanowasm_kmp_worker_file_readable(explicit) != 0) return explicit
        }
        config.siblingWorkerName?.trim()?.takeIf { it.isNotEmpty() }?.let { sibling ->
            findSiblingWorker(sibling)?.let { return it }
        }
        return materializeEmbeddedWorker(config.cacheDirectory)
    }

    private suspend fun resolveRuntimeDirectory(
        runtime: NanoWasmRuntime?,
        runtimeLoader: (suspend () -> NanoWasmRuntime?)?,
    ): RuntimeDirectoryResolution {
        val configured = config.runtimeDirectory?.trim()?.takeIf { it.isNotEmpty() }
        if (configured != null) {
            if (nanowasm_kmp_worker_file_readable("$configured/runtime.tsv") != 0) {
                return RuntimeDirectoryResolution.Directory(configured)
            }
            evictStaleZygote(configured)
            config.logger?.log(
                NanoWasmExtensionLogEvent(
                    extensionId = null,
                    level = NanoWasmExtensionLogEvent.Level.Warning,
                    message = "Configured NanoWasm runtime directory is unavailable (missing runtime.tsv): $configured",
                ),
            )
            val fallback = runtime ?: runtimeLoader?.invoke()
                ?: error("Configured NanoWasm runtime directory is unavailable (missing runtime.tsv): $configured")
            return materializeRuntimeDirectory(fallback)
        }
        val resolvedRuntime = runtime ?: runtimeLoader?.invoke() ?: return RuntimeDirectoryResolution.None
        return materializeRuntimeDirectory(resolvedRuntime)
    }

    private suspend fun materializeRuntimeDirectory(runtime: NanoWasmRuntime): RuntimeDirectoryResolution {
        val dir = runtimeCacheMutex.withLock {
            withContext(Dispatchers.IO) { materializeRuntimeDirectoryBlocking(runtime) }
        }
        return if (dir != null) {
            RuntimeDirectoryResolution.Directory(dir)
        } else {
            config.logger?.log(
                NanoWasmExtensionLogEvent(
                    extensionId = null,
                    level = NanoWasmExtensionLogEvent.Level.Warning,
                    message = "Failed to materialize NanoWasm runtime directory in worker cache",
                ),
            )
            RuntimeDirectoryResolution.MaterializeFailed
        }
    }

    private suspend fun evictStaleZygote(runtimeDir: String) {
        val stale = zygoteMapMutex.withLock { zygotes[runtimeDir] } ?: return
        retireOrCloseBrokenZygote(runtimeDir, stale)
    }

    private fun materializeRuntimeDirectoryBlocking(runtime: NanoWasmRuntime): String? {
        val baseCache = config.cacheDirectory?.trim()?.takeIf { it.isNotEmpty() }
            ?: resolveDefaultCacheDir()
            ?: return null
        val hash = computeRuntimeFingerprint(runtime)
        val dir = "$baseCache/runtime-$hash"
        val tsvPath = "$dir/runtime.tsv"
        if (nanowasm_kmp_worker_file_readable(tsvPath) != 0) return dir
        if (nanowasm_kmp_worker_mkdirs(dir) == 0) return null

        val manifest = StringBuilder()
        runtime.modules.forEachIndexed { index, module ->
            val fileName = "mod_$index.wasm"
            if (!writeFileAtomicBlocking("$dir/$fileName", module.wasm)) return null
            manifest.append(module.name).append('\t').append(fileName).append('\n')
        }
        val tsvBytes = manifest.toString().encodeToByteArray()
        if (!writeFileAtomicBlocking(tsvPath, tsvBytes)) return null
        return dir
    }

    private suspend fun spawnWorkerProcess(
        workerExe: String,
        runtimeDir: String?,
        port: Int,
        token: String,
        extensionName: String,
        extensionId: String,
    ): SpawnedWorker? {
        if (config.useZygote && !runtimeDir.isNullOrBlank() && nanowasm_kmp_worker_supports_zygote() != 0) {
            trySpawnViaZygote(workerExe, runtimeDir, port, token, extensionName, extensionId)?.let { return it }
        }

        val displayName = formatDisplayName(config.processNamePrefix, extensionName, extensionId)
        val args = buildList {
            add("--wasm-worker")
            add("--port"); add(port.toString())
            add("--token"); add(token)
            add("--parent-pid"); add(nanowasm_kmp_proc_current_pid().toString())
            add("--name"); add(extensionName)
            add("--id"); add(extensionId)
            add("--process-prefix"); add(config.processNamePrefix)
            if (!runtimeDir.isNullOrBlank()) {
                add("--runtime-dir"); add(runtimeDir)
            }
        }
        val pid = withContext(Dispatchers.IO) { spawnNativeProcess(workerExe, displayName, args) }
        return if (pid > 0L) SpawnedWorker(pid = pid, zygote = null) else null
    }

    private suspend fun trySpawnViaZygote(
        workerExe: String,
        runtimeDir: String,
        workerPort: Int,
        workerToken: String,
        extensionName: String,
        extensionId: String,
    ): SpawnedWorker? = zygoteMutex.withLock {
        if (poolClosed.load() != 0) return@withLock null
        val inCooldown = zygoteMapMutex.withLock {
            val until = zygoteCooldownUntil[runtimeDir]
            if (until != null && !until.hasPassedNow()) {
                true
            } else {
                if (until != null) zygoteCooldownUntil.remove(runtimeDir)
                false
            }
        }
        if (inCooldown) return@withLock null

        val conn = acquireOrStartZygote(workerExe, runtimeDir) ?: return@withLock null
        when (val result = conn.spawnWorker(workerPort, workerToken, extensionName, extensionId)) {
            is ZygoteSpawnResult.Success -> SpawnedWorker(pid = result.pid, zygote = conn)
            ZygoteSpawnResult.SpawnRejected -> null
            ZygoteSpawnResult.ConnectionBroken -> {
                retireOrCloseBrokenZygote(runtimeDir, conn)
                null
            }
        }
    }

    private suspend fun acquireOrStartZygote(
        workerExe: String,
        runtimeDir: String,
    ): DesktopWasmZygoteConnection? {
        var deadPrevious: DesktopWasmZygoteConnection? = null
        val existing = zygoteMapMutex.withLock {
            val current = zygotes[runtimeDir]
            if (current != null && !current.isAlive()) {
                zygotes.remove(runtimeDir)
                deadPrevious = current
                null
            } else {
                current
            }
        }
        deadPrevious?.close()
        if (existing != null) return existing

        val started = startZygoteConnection(workerExe, runtimeDir)
        if (started == null) {
            zygoteMapMutex.withLock {
                if (poolClosed.load() == 0) {
                    zygoteCooldownUntil[runtimeDir] = TimeSource.Monotonic.markNow() + ZYGOTE_RETRY_COOLDOWN
                }
            }
            return null
        }

        val accepted = zygoteMapMutex.withLock {
            if (poolClosed.load() != 0) {
                false
            } else {
                zygotes[runtimeDir] = started
                zygoteCooldownUntil.remove(runtimeDir)
                true
            }
        }
        if (!accepted) {
            started.close()
            return null
        }
        return started
    }

    private suspend fun retireOrCloseBrokenZygote(
        runtimeDir: String,
        conn: DesktopWasmZygoteConnection,
    ) {
        val shouldCloseNow = zygoteMapMutex.withLock {
            if (zygotes[runtimeDir] === conn) zygotes.remove(runtimeDir)
            if (conn.isAlive() && conn.activeWorkerCount() > 0) {
                retiredZygotes.add(conn)
                false
            } else {
                true
            }
        }
        if (shouldCloseNow) conn.close() else conn.retire()
    }

    private suspend fun startZygoteConnection(
        workerExe: String,
        runtimeDir: String,
    ): DesktopWasmZygoteConnection? {
        val serverHandle = createLoopbackServer() ?: return null
        val token = generateWorkerAuthToken() ?: run {
            nanowasm_kmp_ipc_server_close(serverHandle.server)
            return null
        }
        val args = listOf(
            "--zygote",
            "--port", serverHandle.port.toString(),
            "--token", token,
            "--parent-pid", nanowasm_kmp_proc_current_pid().toString(),
            "--runtime-dir", runtimeDir,
            "--process-prefix", config.processNamePrefix,
            "--zygote-name", config.zygoteProcessName,
        )
        val zygotePid = withContext(Dispatchers.IO) {
            spawnNativeProcess(workerExe, config.zygoteProcessName, args)
        }
        if (zygotePid <= 0L) {
            nanowasm_kmp_ipc_server_close(serverHandle.server)
            return null
        }
        val rawConn = try {
            acceptAuthenticatedConnection(serverHandle.server, token, ZYGOTE_CONNECT_TIMEOUT, zygotePid)
        } catch (ce: CancellationException) {
            withContext(NonCancellable + Dispatchers.IO) { killAndReapDirectChildBlocking(zygotePid) }
            throw ce
        } finally {
            nanowasm_kmp_ipc_server_close(serverHandle.server)
        }
        if (rawConn == null) {
            withContext(NonCancellable + Dispatchers.IO) { killAndReapDirectChildBlocking(zygotePid) }
            return null
        }
        return DesktopWasmZygoteConnection(
            zygotePid = zygotePid,
            conn = ManagedIpcConn(rawConn),
            logger = config.logger,
            onClosed = { closedConn -> zygoteMapMutex.withSyncLock { retiredZygotes.remove(closedConn) } },
        )
    }

    private fun materializeEmbeddedWorker(cacheDir: String?): String? = memScoped {
        val outBuf = allocArray<ByteVar>(PATH_BUFFER_BYTES)
        val errBuf = allocArray<ByteVar>(ERR_BUFFER_BYTES)
        val ok = nanowasm_kmp_worker_materialize(
            cache_dir_override = cacheDir,
            out_path = outBuf,
            out_cap = PATH_BUFFER_BYTES.convert(),
            err_buf = errBuf,
            err_cap = ERR_BUFFER_BYTES.convert(),
        )
        if (ok != 0) {
            outBuf.toKString()
        } else {
            config.logger?.log(
                NanoWasmExtensionLogEvent(
                    extensionId = null,
                    level = NanoWasmExtensionLogEvent.Level.Warning,
                    message = "Failed to extract embedded worker: ${errBuf.toKString()}",
                ),
            )
            null
        }
    }
}

@OptIn(ExperimentalForeignApi::class, ExperimentalAtomicApi::class)
private class DesktopWasmZygoteConnection(
    private val zygotePid: Long,
    private val conn: ManagedIpcConn,
    private val logger: NanoWasmExtensionLogger?,
    private val onClosed: (DesktopWasmZygoteConnection) -> Unit = {},
) {
    private val ctrlMutex = Mutex()
    private val nextRequestId = AtomicInt(1)
    private val activeWorkers = AtomicInt(0)
    private val retired = AtomicInt(0)
    private val closed = AtomicInt(0)

    fun isAlive(): Boolean = closed.load() == 0 && nanowasm_kmp_proc_is_alive(zygotePid) != 0
    fun activeWorkerCount(): Int = activeWorkers.load()

    fun releaseWorker() {
        val remaining = activeWorkers.addAndFetch(-1)
        if (retired.load() != 0 && remaining <= 0) close()
    }

    fun retire() {
        retired.store(1)
        if (activeWorkers.load() <= 0) close()
    }

    suspend fun spawnWorker(
        workerPort: Int,
        workerToken: String,
        extensionName: String,
        extensionId: String,
    ): ZygoteSpawnResult = ctrlMutex.withLock {
        if (closed.load() != 0) return@withLock ZygoteSpawnResult.ConnectionBroken
        val reqId = nextRequestId.addAndFetch(1)
        val payload = encodeZygoteSpawn(workerPort, workerToken, extensionName, extensionId)
        val reply = withContext(Dispatchers.IO) {
            if (!sendManagedFrameBlocking(conn, WORKER_FRAME_ZYGOTE_SPAWN, reqId, payload)) return@withContext null
            receiveManagedFrameBlocking(conn, WORKER_CONNECT_TIMEOUT.inWholeMilliseconds.toInt())
        } ?: return@withLock ZygoteSpawnResult.ConnectionBroken

        when (reply.type) {
            WORKER_FRAME_ZYGOTE_SPAWN_OK -> {
                if (reply.requestId != reqId) return@withLock ZygoteSpawnResult.ConnectionBroken
                val pid = decodeZygoteSpawnOk(reply.payload)
                if (pid <= 0L) return@withLock ZygoteSpawnResult.ConnectionBroken
                activeWorkers += 1
                ZygoteSpawnResult.Success(pid)
            }
            WORKER_FRAME_ZYGOTE_SPAWN_ERROR -> {
                logger?.log(
                    NanoWasmExtensionLogEvent(
                        extensionId = extensionId.ifBlank { null },
                        level = NanoWasmExtensionLogEvent.Level.Warning,
                        message = "Zygote spawn failed: ${reply.payload.decodeToString()}",
                    ),
                )
                ZygoteSpawnResult.SpawnRejected
            }
            else -> ZygoteSpawnResult.ConnectionBroken
        }
    }

    suspend fun killWorker(pid: Long, force: Boolean) {
        if (pid <= 0L || closed.load() != 0) return
        ctrlMutex.withLock {
            if (closed.load() != 0) return@withLock
            val reqId = nextRequestId.addAndFetch(1)
            val payload = encodeZygoteKill(pid, force)
            withContext(Dispatchers.IO) {
                sendManagedFrameBlocking(conn, WORKER_FRAME_ZYGOTE_KILL, reqId, payload)
            }
        }
    }

    fun close() {
        if (!closed.compareAndSet(0, 1)) return
        onClosed(this)
        conn.close()
        processCleanupScope.launch {
            terminateAndReapDirectChildBlocking(zygotePid, WORKER_KILL_GRACE_PERIOD.inWholeMilliseconds.toInt())
        }
    }
}

@OptIn(ExperimentalForeignApi::class, ExperimentalAtomicApi::class)
private class ProcessNanoWasmExtensionTransport(
    private val extensionName: String,
    private val childPid: Long,
    private val zygote: DesktopWasmZygoteConnection?,
    private val conn: ManagedIpcConn,
    private val serviceDispatcher: NanoWasmHostServiceDispatcher?,
    private val maxArgumentBytes: Int,
    private val maxHttpResponseBytes: Int,
) : NanoWasmExtensionTransport {
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
    private val nextRequestId = AtomicInt(1)
    private val concurrencyPermits = Semaphore(60)
    private val pendingLock = Mutex()
    private val pendingInvokes = mutableMapOf<Int, CompletableDeferred<ByteArray>>()
    private var disconnectCause: Throwable? = null
    private val initDeferred = CompletableDeferred<Unit>()
    private val shutdownDeferred = CompletableDeferred<Unit>()
    private val deadlineControlChannel = Channel<Byte>(Channel.UNLIMITED)
    private val closed = AtomicInt(0)
    private val zygoteReleased = AtomicInt(0)
    private val muxSupported = AtomicInt(0)

    override val supportsPersistentResources: Boolean = true
    override val supportsConcurrentInvocations: Boolean
        get() = muxSupported.load() != 0

    init {
        scope.launch(Dispatchers.IO) { readLoop() }
        scope.launch(Dispatchers.IO) { pumpDeadlineControlFrames() }
    }

    suspend fun initialize(
        limits: NanoWasmLimits,
        maxResultBytes: Int,
        hasHttpServices: Boolean,
        storage: NanoWasmExtensionStorage?,
        wasmBytes: ByteArray,
    ) {
        val reqId = nextRequestId.addAndFetch(1)
        val payload = encodeWorkerInit(limits, maxResultBytes, hasHttpServices, storage, wasmBytes)
        require(payload.size <= WORKER_MAX_FRAME_PAYLOAD_BYTES) {
            "NanoWasm worker INIT payload exceeds maximum IPC frame size: ${payload.size} > $WORKER_MAX_FRAME_PAYLOAD_BYTES"
        }
        val sent = withContext(Dispatchers.IO) {
            sendManagedFrameBlocking(conn, WORKER_FRAME_INIT, reqId, payload)
        }
        check(sent) { "Failed to send INIT frame to NanoWasm worker '$extensionName'" }
        val ok = withTimeoutOrNull(WORKER_INIT_TIMEOUT) {
            initDeferred.await()
            true
        }
        check(ok == true) { "Timed out initializing NanoWasm worker '$extensionName'" }
    }

    override suspend fun invoke(methodId: Int, arguments: ByteArray): ByteArray {
        check(closed.load() == 0) { "NanoWasm worker '$extensionName' is closed" }
        require(maxArgumentBytes == 0 || arguments.size <= maxArgumentBytes) {
            "extension arguments exceed maxArgumentBytes: ${arguments.size} > $maxArgumentBytes"
        }
        val payload = encodeGuestInvoke(methodId, arguments)
        require(payload.size <= WORKER_MAX_FRAME_PAYLOAD_BYTES) {
            "extension invoke payload exceeds maximum IPC frame size: ${payload.size} > $WORKER_MAX_FRAME_PAYLOAD_BYTES"
        }
        concurrencyPermits.acquire()
        return try {
            val reqId = nextRequestId.addAndFetch(1)
            val deferred = CompletableDeferred<ByteArray>()
            pendingLock.withLock {
                disconnectCause?.let { throw it }
                check(closed.load() == 0) { "NanoWasm worker '$extensionName' is closed" }
                pendingInvokes[reqId] = deferred
            }
            val frameType = if (coroutineContext[NanoWasmUnboundedWaitContext] != null) {
                WORKER_FRAME_GUEST_INVOKE_UNBOUNDED
            } else {
                WORKER_FRAME_GUEST_INVOKE
            }
            try {
                val sent = withContext(Dispatchers.IO) {
                    sendManagedFrameBlocking(conn, frameType, reqId, payload)
                }
                if (!sent) {
                    val cause = withContext(NonCancellable) {
                        pendingLock.withLock { pendingInvokes.remove(reqId); disconnectCause }
                    }
                    throw cause ?: IllegalStateException("NanoWasm worker '$extensionName' disconnected while sending invoke")
                }
                deferred.await()
            } catch (ce: CancellationException) {
                cancelPendingInvoke(reqId)
                throw ce
            }
        } finally {
            concurrencyPermits.release()
        }
    }

    private suspend fun cancelPendingInvoke(reqId: Int) {
        val removed = withContext(NonCancellable) {
            pendingLock.withLock { pendingInvokes.remove(reqId) != null }
        }
        if (removed && closed.load() == 0) {
            withContext(NonCancellable + Dispatchers.IO) {
                sendManagedFrameBlocking(conn, WORKER_FRAME_CANCEL, reqId, ByteArray(0))
            }
        }
    }

    override fun pauseExecutionDeadline(): AutoCloseable {
        if (closed.load() != 0) return AutoCloseable {}
        deadlineControlChannel.trySend(WORKER_FRAME_DEADLINE_PAUSE)
        val released = AtomicInt(0)
        return AutoCloseable {
            if (!released.compareAndSet(0, 1)) return@AutoCloseable
            if (closed.load() != 0) return@AutoCloseable
            deadlineControlChannel.trySend(WORKER_FRAME_DEADLINE_RESUME)
        }
    }

    suspend fun shutdownGracefully() {
        if (!closed.compareAndSet(0, 1)) return
        withContext(NonCancellable) {
            try {
                withTimeoutOrNull(WORKER_SHUTDOWN_TIMEOUT) {
                    val sent = withContext(Dispatchers.IO) {
                        sendManagedFrameBlocking(conn, WORKER_FRAME_SHUTDOWN, nextRequestId.addAndFetch(1), ByteArray(0))
                    }
                    if (sent) shutdownDeferred.await()
                }
            } catch (ce: CancellationException) {
                throw ce
            } catch (_: Throwable) {
            } finally {
                try {
                    serviceDispatcher?.closeAsync()
                } catch (ce: CancellationException) {
                    throw ce
                } catch (_: Throwable) {
                }
                teardownConnectionAndProcess()
            }
        }
    }

    override fun close() {
        if (!closed.compareAndSet(0, 1)) return
        deadlineControlChannel.close()
        failAllPendingSync(IllegalStateException("NanoWasm worker '$extensionName' closed"))
        try { serviceDispatcher?.close() } catch (_: Throwable) {}
        conn.shutdown()
        scope.cancel()
        conn.close()
        val z = zygote
        if (z != null) {
            processCleanupScope.launch { teardownZygoteChild(z) }
        } else {
            processCleanupScope.launch {
                terminateAndReapDirectChildBlocking(childPid, WORKER_KILL_GRACE_PERIOD.inWholeMilliseconds.toInt())
            }
        }
    }

    private suspend fun pumpDeadlineControlFrames() {
        for (frameType in deadlineControlChannel) {
            if (closed.load() != 0) break
            sendManagedFrameBlocking(conn, frameType, nextRequestId.addAndFetch(1), ByteArray(0))
        }
    }

    private suspend fun teardownConnectionAndProcess() {
        deadlineControlChannel.close()
        failAllPending(IllegalStateException("NanoWasm worker '$extensionName' shut down"))
        conn.shutdown()
        scope.cancel()
        conn.close()
        val z = zygote
        if (z != null) {
            teardownZygoteChild(z)
        } else {
            withContext(Dispatchers.IO) {
                terminateAndReapDirectChildBlocking(childPid, WORKER_KILL_GRACE_PERIOD.inWholeMilliseconds.toInt())
            }
        }
    }

    private suspend fun teardownZygoteChild(z: DesktopWasmZygoteConnection) {
        try {
            val deadline = TimeSource.Monotonic.markNow() + WORKER_KILL_GRACE_PERIOD
            while (!deadline.hasPassedNow()) {
                if (nanowasm_kmp_proc_is_alive(childPid) == 0) return
                delay(25.milliseconds)
            }
            if (nanowasm_kmp_proc_is_alive(childPid) != 0) z.killWorker(childPid, force = true)
        } finally {
            releaseZygoteOnce()
        }
    }

    private fun releaseZygoteOnce() {
        if (zygoteReleased.compareAndSet(0, 1)) zygote?.releaseWorker()
    }

    private suspend fun readLoop() {
        var failureCause: Throwable? = null
        try {
            while (true) {
                val frame = receiveManagedFrameBlocking(conn, timeoutMs = -1) ?: break
                handleIncomingFrame(frame)
            }
        } catch (_: CancellationException) {
            failureCause = IllegalStateException("NanoWasm worker '$extensionName' shut down")
        } catch (failure: Throwable) {
            failureCause = failure
        } finally {
            val cause = failureCause ?: IllegalStateException("NanoWasm worker '$extensionName' disconnected")
            withContext(NonCancellable) { failAllPending(cause) }
        }
    }

    private suspend fun handleIncomingFrame(frame: WorkerFrame) {
        when (frame.type) {
            WORKER_FRAME_INIT_OK -> {
                if (frame.payload.isNotEmpty() && frame.payload[0].toInt() != 0) {
                    muxSupported.store(1)
                }
                initDeferred.complete(Unit)
            }
            WORKER_FRAME_INIT_ERROR -> {
                val message = frame.payload.decodeToString().ifBlank { "Worker initialization failed" }
                initDeferred.completeExceptionally(IllegalStateException(message))
            }
            WORKER_FRAME_GUEST_INVOKE_OK -> {
                val deferred = pendingLock.withLock { pendingInvokes.remove(frame.requestId) }
                deferred?.complete(frame.payload)
            }
            WORKER_FRAME_GUEST_INVOKE_ERROR -> {
                val err = decodeGuestInvokeError(frame.payload)
                val deferred = pendingLock.withLock { pendingInvokes.remove(frame.requestId) }
                val exception: Throwable = if (err.remoteType == "NanoWasmTimeoutException") {
                    NanoWasmTimeoutException(err.message)
                } else {
                    NanoWasmExtensionException(err.remoteType, err.message, err.stackTrace)
                }
                deferred?.completeExceptionally(exception)
            }
            WORKER_FRAME_HOST_HTTP -> {
                scope.launch { dispatchHostHttp(frame.requestId, frame.payload) }
            }
            WORKER_FRAME_SHUTDOWN_OK -> shutdownDeferred.complete(Unit)
        }
    }

    private suspend fun dispatchHostHttp(requestId: Int, payload: ByteArray) {
        val dispatcher = serviceDispatcher ?: run {
            sendHostHttpErrorQuietly(requestId, HOST_ERROR_PERMISSION_DENIED, "Host HTTP services are disabled")
            return
        }
        try {
            val request = decodeHostHttpRequest(payload)
            val response = dispatcher.execute(request)
            if (maxHttpResponseBytes > 0 && response.body.size > maxHttpResponseBytes) {
                sendHostHttpErrorQuietly(
                    requestId,
                    HOST_ERROR_GENERIC,
                    "HTTP response body exceeds maxHttpResponseBytes: ${response.body.size} > $maxHttpResponseBytes",
                )
                return
            }
            val encoded = encodeHostHttpResponse(response)
            if (encoded.size > WORKER_MAX_FRAME_PAYLOAD_BYTES) {
                sendHostHttpErrorQuietly(
                    requestId,
                    HOST_ERROR_GENERIC,
                    "HTTP response exceeds maximum IPC frame size: ${encoded.size} > $WORKER_MAX_FRAME_PAYLOAD_BYTES",
                )
                return
            }
            val sent = withContext(Dispatchers.IO) {
                sendManagedFrameBlocking(conn, WORKER_FRAME_HOST_HTTP_OK, requestId, encoded)
            }
            if (!sent && closed.load() == 0) {
                sendHostHttpErrorQuietly(requestId, HOST_ERROR_GENERIC, "Failed to send HTTP response frame")
            }
        } catch (ce: CancellationException) {
            if (closed.load() == 0 && coroutineContext.isActive) {
                sendHostHttpErrorQuietly(requestId, HOST_ERROR_GENERIC, ce.message ?: "Host request cancelled")
            }
            throw ce
        } catch (denied: NanoWasmPermissionDeniedException) {
            sendHostHttpErrorQuietly(requestId, HOST_ERROR_PERMISSION_DENIED, denied.message)
        } catch (timeout: NanoWasmTimeoutException) {
            sendHostHttpErrorQuietly(requestId, HOST_ERROR_TIMEOUT, timeout.message)
        } catch (failure: Throwable) {
            sendHostHttpErrorQuietly(requestId, HOST_ERROR_GENERIC, failure.message ?: failure::class.simpleName)
        }
    }

    private suspend fun sendHostHttpErrorQuietly(requestId: Int, kind: Byte, message: String?) {
        withContext(Dispatchers.IO) {
            sendManagedFrameBlocking(conn, WORKER_FRAME_HOST_HTTP_ERROR, requestId, encodeHostHttpError(kind, message.orEmpty()))
        }
    }

    private class DrainedPending(
        val cause: Throwable,
        val pending: List<CompletableDeferred<ByteArray>>,
    )

    private suspend fun failAllPending(cause: Throwable) {
        val drained = withContext(NonCancellable) { pendingLock.withLock { drainPendingLocked(cause) } }
        completeFailedPending(drained)
    }

    private fun failAllPendingSync(cause: Throwable) {
        val drained = pendingLock.withSyncLock { drainPendingLocked(cause) }
        completeFailedPending(drained)
    }

    private fun drainPendingLocked(cause: Throwable): DrainedPending {
        if (disconnectCause == null) disconnectCause = cause
        val effective = disconnectCause ?: cause
        val copy = pendingInvokes.values.toList()
        pendingInvokes.clear()
        return DrainedPending(effective, copy)
    }

    private fun completeFailedPending(drained: DrainedPending) {
        if (!initDeferred.isCompleted) initDeferred.completeExceptionally(drained.cause)
        if (!shutdownDeferred.isCompleted) shutdownDeferred.complete(Unit)
        drained.pending.forEach { it.completeExceptionally(drained.cause) }
    }
}

@OptIn(ExperimentalForeignApi::class)
private fun terminateAndReapDirectChildBlocking(pid: Long, gracePeriodMs: Int) {
    if (pid <= 0L) return
    if (nanowasm_kmp_proc_reap(pid, 100) != 0) return
    nanowasm_kmp_proc_terminate(pid, force = 0)
    if (nanowasm_kmp_proc_reap(pid, gracePeriodMs) != 0) return
    nanowasm_kmp_proc_terminate(pid, force = 1)
    nanowasm_kmp_proc_reap(pid, 500)
}

@OptIn(ExperimentalForeignApi::class)
private fun killAndReapDirectChildBlocking(pid: Long) {
    if (pid <= 0L) return
    nanowasm_kmp_proc_terminate(pid, force = 1)
    nanowasm_kmp_proc_reap(pid, 500)
}

@OptIn(ExperimentalForeignApi::class)
private class LoopbackServerHandle(
    val server: CPointer<nanowasm_kmp_ipc_server_t>,
    val port: Int,
)

@OptIn(ExperimentalForeignApi::class)
private fun createLoopbackServer(): LoopbackServerHandle? = memScoped {
    val portOut = alloc<IntVar>()
    val server = nanowasm_kmp_ipc_server_create(portOut.ptr) ?: return null
    val port = portOut.value
    if (port <= 0) {
        nanowasm_kmp_ipc_server_close(server)
        return null
    }
    LoopbackServerHandle(server = server, port = port)
}

@OptIn(ExperimentalForeignApi::class)
private suspend fun acceptAuthenticatedConnection(
    server: CPointer<nanowasm_kmp_ipc_server_t>,
    expectedToken: String,
    timeout: Duration,
    childPid: Long,
): CPointer<nanowasm_kmp_ipc_conn_t>? = withContext(Dispatchers.IO) {
    val effectiveTimeout = if (timeout < 1.seconds) 1.seconds else timeout
    val deadline = TimeSource.Monotonic.markNow() + effectiveTimeout
    while (!deadline.hasPassedNow()) {
        coroutineContext.ensureActive()
        val remainingMs = (-deadline.elapsedNow()).inWholeMilliseconds
        if (remainingMs <= 0L) break
        val slice = remainingMs.coerceAtMost(ACCEPT_POLL_SLICE_MS).toInt()
        val conn = nanowasm_kmp_ipc_server_accept(server, slice)
        if (conn == null) {
            if (childPid > 0L && nanowasm_kmp_proc_is_alive(childPid) == 0) return@withContext null
            continue
        }
        val authTimeoutMs = (-deadline.elapsedNow()).inWholeMilliseconds.coerceIn(1L, 3_000L).toInt()
        val auth = receiveFrameBlocking(conn, timeoutMs = authTimeoutMs)
        if (auth != null && auth.type == WORKER_FRAME_AUTH && auth.payload.decodeToString() == expectedToken) {
            return@withContext conn
        }
        nanowasm_kmp_ipc_conn_close(conn)
    }
    null
}

@OptIn(ExperimentalForeignApi::class)
private fun sendManagedFrameBlocking(
    conn: ManagedIpcConn,
    frameType: Byte,
    requestId: Int,
    payload: ByteArray,
): Boolean = conn.use { raw -> sendFrameBlocking(raw, frameType, requestId, payload) } ?: false

@OptIn(ExperimentalForeignApi::class)
private fun receiveManagedFrameBlocking(
    conn: ManagedIpcConn,
    timeoutMs: Int,
): WorkerFrame? = conn.use { raw -> receiveFrameBlocking(raw, timeoutMs) }

@OptIn(ExperimentalForeignApi::class)
private fun sendFrameBlocking(
    conn: CPointer<nanowasm_kmp_ipc_conn_t>,
    frameType: Byte,
    requestId: Int,
    payload: ByteArray,
): Boolean {
    if (payload.size > WORKER_MAX_FRAME_PAYLOAD_BYTES) return false
    if (payload.isEmpty()) {
        return nanowasm_kmp_ipc_send_frame(conn, frameType.toUByte(), requestId, null, 0u) != 0
    }
    return payload.usePinned { pinned ->
        nanowasm_kmp_ipc_send_frame(
            conn = conn,
            frame_type = frameType.toUByte(),
            req_id = requestId,
            payload = pinned.addressOf(0).reinterpret(),
            payload_len = payload.size.convert(),
        ) != 0
    }
}

@OptIn(ExperimentalForeignApi::class)
private fun receiveFrameBlocking(
    conn: CPointer<nanowasm_kmp_ipc_conn_t>,
    timeoutMs: Int,
): WorkerFrame? = memScoped {
    val typeOut = alloc<UByteVar>()
    val reqIdOut = alloc<IntVar>()
    val payloadOut = alloc<CPointerVar<UByteVar>>()
    val lenOut = alloc<size_tVar>()
    val rc = nanowasm_kmp_ipc_recv_frame(conn, timeoutMs, typeOut.ptr, reqIdOut.ptr, payloadOut.ptr, lenOut.ptr)
    if (rc <= 0) return null
    val ptr = payloadOut.value
    val length = lenOut.value.toInt()
    val bytes = try {
        if (ptr != null && length > 0) ptr.reinterpret<ByteVar>().readBytes(length) else ByteArray(0)
    } finally {
        if (ptr != null) nanowasm_kmp_worker_free(ptr)
    }
    WorkerFrame(type = typeOut.value.toByte(), requestId = reqIdOut.value, payload = bytes)
}

@OptIn(ExperimentalForeignApi::class)
private fun spawnNativeProcess(
    exePath: String,
    displayName: String,
    args: List<String>,
): Long = memScoped {
    val cArgs = allocArray<CPointerVar<ByteVar>>(args.size)
    args.forEachIndexed { index, arg -> cArgs[index] = arg.cstr.getPointer(this) }
    nanowasm_kmp_proc_spawn(exePath, displayName, cArgs, args.size)
}

@OptIn(ExperimentalForeignApi::class)
private fun generateWorkerAuthToken(): String? = memScoped {
    val byteCount = 16
    val buf = allocArray<ByteVar>(byteCount * 2 + 1)
    if (nanowasm_kmp_random_hex(buf, byteCount.convert()) == 0) return null
    buf.toKString()
}

@OptIn(ExperimentalForeignApi::class)
private fun resolveDefaultCacheDir(): String? = memScoped {
    val buf = allocArray<ByteVar>(PATH_BUFFER_BYTES)
    if (nanowasm_kmp_worker_default_cache_dir(buf, PATH_BUFFER_BYTES.convert()) == 0) return null
    buf.toKString()
}

@OptIn(ExperimentalForeignApi::class)
private fun findSiblingWorker(siblingName: String): String? = memScoped {
    val buf = allocArray<ByteVar>(PATH_BUFFER_BYTES)
    if (nanowasm_kmp_worker_sibling_path(siblingName, buf, PATH_BUFFER_BYTES.convert()) == 0) return null
    buf.toKString()
}

@OptIn(ExperimentalForeignApi::class)
private fun writeFileAtomicBlocking(path: String, data: ByteArray): Boolean {
    if (data.isEmpty()) return nanowasm_kmp_worker_write_file_atomic(path, null, 0u, 0) != 0
    return data.usePinned { pinned ->
        nanowasm_kmp_worker_write_file_atomic(
            path = path,
            data = pinned.addressOf(0).reinterpret(),
            len = data.size.convert(),
            executable = 0,
        ) != 0
    }
}

private fun hasAnyHostService(services: NanoWasmHostServices): Boolean =
    services.http != null ||
        services.webSocket != null ||
        services.sockets != null ||
        services.resources != null ||
        services.remoteResources != null ||
        services.logger != null

private fun formatDisplayName(prefix: String, extensionName: String, extensionId: String): String {
    val raw = extensionName.trim().ifEmpty { extensionId.trim() }.ifEmpty { "wasm" }
    val normalized = raw.replace(Regex("\\s+"), " ")
    return "$prefix$normalized"
}

private fun computeRuntimeFingerprint(runtime: NanoWasmRuntime): String {
    var h1 = -3750763034362895579L
    var h2 = 0x517cc1b727220a95L
    val modules = runtime.modules
    for (i in modules.indices) {
        val nameBytes = modules[i].name.encodeToByteArray()
        for (b in nameBytes) {
            h1 = (h1 xor (b.toLong() and 0xFFL)) * 1099511628211L
            h2 = ((h2 shl 5) or (h2 ushr 59)) xor (b.toLong() and 0xFFL)
        }
        val wasmBytes = modules[i].wasm
        h1 = (h1 xor wasmBytes.size.toLong()) * 1099511628211L
        for (b in wasmBytes) {
            h1 = (h1 xor (b.toLong() and 0xFFL)) * 1099511628211L
            h2 = ((h2 shl 7) or (h2 ushr 57)) xor ((b.toLong() and 0xFFL) * 0x9e3779b97f4a7c15uL.toLong())
        }
    }
    return "${h1.toULong().toString(16).padStart(16, '0')}${h2.toULong().toString(16).padStart(16, '0')}"
}
