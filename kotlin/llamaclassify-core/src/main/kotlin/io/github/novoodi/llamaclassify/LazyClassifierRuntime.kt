package io.github.novoodi.llamaclassify

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import java.io.File

/**
 * Thread-safe, lazy-loading lifecycle wrapper for on-device classification.
 * Serializes access with a [Mutex], unloads after [idleTimeoutMs], and remembers permanently broken files.
 */
class LazyClassifierRuntime(
    private val ggufFile: File,
    private val headFile: File,
    private val config: ClassifierConfig = ClassifierConfig(),
    private val idleTimeoutMs: Long = 90_000L,
    private val dispatcher: CoroutineDispatcher = Dispatchers.Default,
    private val nativeLibFile: File? = null,
    private val opener: (File, File, ClassifierConfig) -> LlamaClassifier = { g, h, c ->
        LlamaClassifier.open(g, h, c, nativeLibFile)
    },
) {
    private val mutex = Mutex()
    private val scope = CoroutineScope(SupervisorJob() + dispatcher)
    private var instance: LlamaClassifier? = null
    private var unloadJob: Job? = null
    private var failedSignature: String? = null

    val isLoaded: Boolean
        get() = instance?.isOpen == true

    suspend fun classifyPointer(
        state: String,
        questions: List<PointerQuestion>,
        maxStateTokens: Int = 384,
    ): Map<String, PointerResult>? = withClassifier { clf ->
        clf.classifyPointer(state, questions, maxStateTokens)
    }

    suspend fun classifyLinear(
        text: String,
        maxTokens: Int = 512,
        addSpecial: Boolean = true,
        multiLabelSigmoid: Boolean = false,
    ): FloatArray? = withClassifier { clf ->
        clf.classifyLinear(text, maxTokens, addSpecial, multiLabelSigmoid)
    }

    suspend fun <T> withClassifier(block: (LlamaClassifier) -> T): T? = mutex.withLock {
        unloadJob?.cancel()
        val clf = instance ?: loadLocked() ?: return@withLock null
        try {
            block(clf)
        } catch (e: CancellationException) {
            scheduleUnloadLocked()
            throw e
        } catch (_: Throwable) {
            null
        } finally {
            if (instance != null) {
                scheduleUnloadLocked()
            }
        }
    }

    suspend fun unloadNow() = mutex.withLock {
        unloadJob?.cancel()
        unloadJob = null
        instance?.close()
        instance = null
    }

    private fun loadLocked(): LlamaClassifier? {
        if (!ggufFile.exists() || !headFile.exists()) return null
        val sig = "${ggufFile.absolutePath}:${ggufFile.length()}|${headFile.absolutePath}:${headFile.length()}"
        if (failedSignature == sig) return null
        return runCatching { opener(ggufFile, headFile, config) }
            .onSuccess { instance = it }
            .onFailure { failedSignature = sig }
            .getOrNull()
    }

    private fun scheduleUnloadLocked() {
        if (idleTimeoutMs <= 0L) return
        unloadJob = scope.launch {
            delay(idleTimeoutMs)
            mutex.withLock {
                instance?.close()
                instance = null
            }
        }
    }
}
