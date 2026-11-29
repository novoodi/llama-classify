package io.github.novoodi.llamaclassify

import java.io.File

internal object NativeBridge {
    @Volatile
    private var loaded = false

    @Synchronized
    fun ensureLoaded(explicitPath: File? = null) {
        if (loaded) return
        if (explicitPath != null) {
            System.load(explicitPath.absolutePath)
            loaded = true
            return
        }
        val prop = System.getProperty("llamaclassify.lib")
        if (!prop.isNullOrBlank()) {
            System.load(File(prop).absolutePath)
            loaded = true
            return
        }
        System.loadLibrary("llamaclassify")
        loaded = true
    }

    @JvmStatic external fun open(
        ggufPath: String,
        headPath: String,
        nThreads: Int,
        nCtx: Int,
        nBatch: Int,
        nUbatch: Int,
        nOutputsMax: Int,
        loadMode: Int,
        repack: Boolean,
        execMode: Int,
    ): Long

    @JvmStatic external fun close(handle: Long)
    @JvmStatic external fun lastError(handle: Long): String
    @JvmStatic external fun embdDim(handle: Long): Int
    @JvmStatic external fun headType(handle: Long): Int
    @JvmStatic external fun outDim(handle: Long): Int
    @JvmStatic external fun poolingType(handle: Long): Int
    @JvmStatic external fun execMode(handle: Long): Int
    @JvmStatic external fun tokenize(handle: Long, utf8: ByteArray, addSpecial: Boolean, parseSpecial: Boolean): IntArray
    @JvmStatic external fun sanitizeAndTokenize(handle: Long, utf8: ByteArray): IntArray
    @JvmStatic external fun scorePointerIds(handle: Long, ids: IntArray, decideIdx: Int, optIdxs: IntArray): FloatArray
    @JvmStatic external fun classifyPointer(
        handle: Long,
        stateUtf8: ByteArray,
        maxStateTokens: Int,
        instrsUtf8: Array<ByteArray>,
        optionsUtf8: Array<Array<ByteArray>>,
    ): FloatArray

    @JvmStatic external fun classifyLinear(
        handle: Long,
        textUtf8: ByteArray,
        maxTokens: Int,
        addSpecial: Boolean,
        multiLabelSigmoid: Boolean,
    ): FloatArray

    @JvmStatic external fun clearPrefixCache(handle: Long)
    @JvmStatic external fun getStats(handle: Long): DoubleArray
}
