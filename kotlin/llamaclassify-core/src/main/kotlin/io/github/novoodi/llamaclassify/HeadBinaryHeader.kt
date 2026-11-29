package io.github.novoodi.llamaclassify

import java.io.File
import java.io.InputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder

enum class HeadType(val code: Int) {
    POINTER(1),
    LINEAR(2);

    companion object {
        fun fromCode(code: Int): HeadType = entries.firstOrNull { it.code == code }
            ?: throw IllegalArgumentException("Unsupported head_type code: $code")
    }
}

enum class PoolingType(val code: Int) {
    NONE(0),
    LAST(1),
    MEAN(2),
    FIRST(3);

    companion object {
        fun fromCode(code: Int): PoolingType = entries.firstOrNull { it.code == code }
            ?: throw IllegalArgumentException("Unsupported pooling code: $code")
    }
}

data class HeadBinaryHeader(
    val headType: HeadType,
    val pooling: PoolingType,
    val dModel: Int,
    val dOut: Int,
    val scale: Float,
    val temperature: Float,
    val isLegacy: Boolean,
    val expectedFileBytes: Long,
) {
    companion object {
        private const val LCHD_HEADER_BYTES = 32
        private const val LEGACY_HEADER_BYTES = 16

        fun parse(bytes: ByteArray): HeadBinaryHeader {
            require(bytes.size >= LEGACY_HEADER_BYTES) { "Head binary too short: ${bytes.size} bytes" }
            val isLchd = bytes[0] == 'L'.code.toByte() &&
                bytes[1] == 'C'.code.toByte() &&
                bytes[2] == 'H'.code.toByte() &&
                bytes[3] == 'D'.code.toByte()

            val buf = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
            if (isLchd) {
                require(bytes.size >= LCHD_HEADER_BYTES) { "Truncated LCHD header: ${bytes.size} bytes" }
                buf.position(4)
                val version = buf.int
                require(version == 1) { "Unsupported LCHD version: $version" }
                val headType = HeadType.fromCode(buf.int)
                val pooling = PoolingType.fromCode(buf.int)
                val dModel = buf.int
                val dOut = buf.int
                val scale = buf.float
                val temperature = buf.float
                validateScalars(dModel, dOut, scale, temperature)

                val nMat = dOut.toLong() * dModel.toLong()
                val nVec = dOut.toLong()
                val expected = when (headType) {
                    HeadType.POINTER -> LCHD_HEADER_BYTES + (2L * nMat + 2L * nVec) * 4L
                    HeadType.LINEAR -> LCHD_HEADER_BYTES + (nMat + nVec) * 4L
                }
                require(bytes.size.toLong() == expected) {
                    "LCHD payload size mismatch: actual=${bytes.size}, expected=$expected"
                }
                return HeadBinaryHeader(headType, pooling, dModel, dOut, scale, temperature, isLegacy = false, expectedFileBytes = expected)
            }

            val dModel = buf.int
            val dProj = buf.int
            val scale = buf.float
            val temperature = buf.float
            validateScalars(dModel, dProj, scale, temperature)
            val expected = LEGACY_HEADER_BYTES + (2L * dProj.toLong() * dModel.toLong() + 2L * dProj.toLong()) * 4L
            require(bytes.size.toLong() == expected) {
                "Legacy head.bin size mismatch: actual=${bytes.size}, expected=$expected"
            }
            return HeadBinaryHeader(
                headType = HeadType.POINTER,
                pooling = PoolingType.NONE,
                dModel = dModel,
                dOut = dProj,
                scale = scale,
                temperature = temperature,
                isLegacy = true,
                expectedFileBytes = expected,
            )
        }

        fun parse(file: File): HeadBinaryHeader = parse(file.readBytes())

        fun parse(stream: InputStream): HeadBinaryHeader = parse(stream.readBytes())

        private fun validateScalars(dModel: Int, dOut: Int, scale: Float, temperature: Float) {
            require(dModel > 0 && dOut > 0) { "Invalid head dimensions: dModel=$dModel, dOut=$dOut" }
            require(scale.isFinite() && temperature.isFinite() && temperature > 0f) {
                "Invalid scale/temperature: scale=$scale, temperature=$temperature"
            }
        }
    }
}
