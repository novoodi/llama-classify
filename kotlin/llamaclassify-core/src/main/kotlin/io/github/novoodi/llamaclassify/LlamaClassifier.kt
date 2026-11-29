package io.github.novoodi.llamaclassify

import java.io.File

enum class ExecMode(val code: Int) {
    BASELINE_FULL_EMBED(0),
    SPARSE_FULL_ROW(1),
    SPARSE_PREFIX_COW(2),
}

data class ClassifierConfig(
    val nThreads: Int = 4,
    val nCtx: Int = 1024,
    val nBatch: Int = 512,
    val nUbatch: Int = 512,
    val nOutputsMax: Int = 16,
    val loadMode: Int = 0,
    val repack: Boolean = true,
    val execMode: ExecMode = ExecMode.SPARSE_PREFIX_COW,
)

data class PointerQuestion(
    val name: String,
    val instruction: String,
    val options: List<String> = listOf("Yes", "No"),
)

data class PointerResult(
    val name: String,
    val options: List<String>,
    val probabilities: FloatArray,
) {
    val bestIndex: Int
        get() = probabilities.indices.maxByOrNull { probabilities[it] } ?: 0

    val bestOption: String
        get() = options[bestIndex]

    val yesProb: Float
        get() = probabilities[0]
}

data class ClassifierStats(
    val loadMs: Double,
    val lastStatePrefillMs: Double,
    val lastBranchDecodeMs: Double,
    val lastHeadMs: Double,
    val lastStateTokens: Int,
    val lastBranchTokens: Int,
    val prefixCacheHits: Long,
    val prefixCacheMisses: Long,
    val outputBufferBytes: Long,
    val computeBufferBytes: Long,
    val kvRecurrentBytes: Long,
    val modelBufferBytes: Long,
    val usedNextnFastpath: Boolean,
)

class LlamaClassifier private constructor(
    private var handle: Long,
) : AutoCloseable {

    val isOpen: Boolean
        get() = handle != 0L

    val embdDim: Int
        get() = NativeBridge.embdDim(requireOpen())

    val headType: HeadType
        get() = HeadType.fromCode(NativeBridge.headType(requireOpen()))

    val outDim: Int
        get() = NativeBridge.outDim(requireOpen())

    val poolingType: PoolingType
        get() = PoolingType.fromCode(NativeBridge.poolingType(requireOpen()))

    fun tokenize(text: String, addSpecial: Boolean = false, parseSpecial: Boolean = false, sanitize: Boolean = false): IntArray {
        val h = requireOpen()
        val bytes = text.toByteArray(Charsets.UTF_8)
        return if (sanitize) {
            NativeBridge.sanitizeAndTokenize(h, bytes)
        } else {
            NativeBridge.tokenize(h, bytes, addSpecial, parseSpecial)
        }
    }

    fun scorePointerIds(ids: IntArray, decideIdx: Int, optIdxs: IntArray): FloatArray =
        NativeBridge.scorePointerIds(requireOpen(), ids, decideIdx, optIdxs)

    fun classifyPointer(
        state: String,
        questions: List<PointerQuestion>,
        maxStateTokens: Int = 384,
    ): Map<String, PointerResult> {
        require(questions.isNotEmpty()) { "questions must not be empty" }
        val h = requireOpen()
        val stateBytes = state.toByteArray(Charsets.UTF_8)
        val instrs = Array(questions.size) { q -> questions[q].instruction.toByteArray(Charsets.UTF_8) }
        val opts = Array(questions.size) { q ->
            val os = questions[q].options
            require(os.size >= 2) { "Each question must have at least 2 options" }
            Array(os.size) { j -> os[j].toByteArray(Charsets.UTF_8) }
        }
        val flat = NativeBridge.classifyPointer(h, stateBytes, maxStateTokens, instrs, opts)
        val out = LinkedHashMap<String, PointerResult>(questions.size)
        var off = 0
        for (q in questions) {
            val probs = flat.copyOfRange(off, off + q.options.size)
            off += q.options.size
            out[q.name] = PointerResult(q.name, q.options, probs)
        }
        return out
    }

    fun classifyLinear(
        text: String,
        maxTokens: Int = 512,
        addSpecial: Boolean = true,
        multiLabelSigmoid: Boolean = false,
    ): FloatArray = NativeBridge.classifyLinear(
        requireOpen(),
        text.toByteArray(Charsets.UTF_8),
        maxTokens,
        addSpecial,
        multiLabelSigmoid,
    )

    fun clearPrefixCache() {
        NativeBridge.clearPrefixCache(requireOpen())
    }

    fun stats(): ClassifierStats {
        val arr = NativeBridge.getStats(requireOpen())
        return ClassifierStats(
            loadMs = arr[0],
            lastStatePrefillMs = arr[1],
            lastBranchDecodeMs = arr[2],
            lastHeadMs = arr[3],
            lastStateTokens = arr[4].toInt(),
            lastBranchTokens = arr[5].toInt(),
            prefixCacheHits = arr[6].toLong(),
            prefixCacheMisses = arr[7].toLong(),
            outputBufferBytes = arr[8].toLong(),
            computeBufferBytes = arr[9].toLong(),
            kvRecurrentBytes = arr[10].toLong(),
            modelBufferBytes = arr[11].toLong(),
            usedNextnFastpath = arr[12] != 0.0,
        )
    }

    private fun requireOpen(): Long {
        check(handle != 0L) { "LlamaClassifier is closed" }
        return handle
    }

    override fun close() {
        if (handle != 0L) {
            NativeBridge.close(handle)
            handle = 0L
        }
    }

    companion object {
        fun open(
            ggufFile: File,
            headFile: File,
            config: ClassifierConfig = ClassifierConfig(),
            nativeLibFile: File? = null,
        ): LlamaClassifier {
            require(ggufFile.exists()) { "GGUF model not found: ${ggufFile.absolutePath}" }
            require(headFile.exists()) { "Head binary not found: ${headFile.absolutePath}" }
            HeadBinaryHeader.parse(headFile)
            NativeBridge.ensureLoaded(nativeLibFile)
            val handle = NativeBridge.open(
                ggufFile.absolutePath,
                headFile.absolutePath,
                config.nThreads,
                config.nCtx,
                config.nBatch,
                config.nUbatch,
                config.nOutputsMax,
                config.loadMode,
                config.repack,
                config.execMode.code,
            )
            return LlamaClassifier(handle)
        }
    }
}
