package io.github.novoodi.llamaclassify

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

class HeadBinaryHeaderTest {
    @Test
    fun parsesLchdPointerHeader() {
        val d = 4
        val dp = 2
        val total = 32 + (2 * dp * d + 2 * dp) * 4
        val buf = ByteBuffer.allocate(total).order(ByteOrder.LITTLE_ENDIAN)
        buf.put("LCHD".toByteArray(Charsets.US_ASCII))
        buf.putInt(1)
        buf.putInt(HeadType.POINTER.code)
        buf.putInt(PoolingType.NONE.code)
        buf.putInt(d)
        buf.putInt(dp)
        buf.putFloat(0.5f)
        buf.putFloat(1.25f)

        val h = HeadBinaryHeader.parse(buf.array())
        assertFalse(h.isLegacy)
        assertEquals(HeadType.POINTER, h.headType)
        assertEquals(PoolingType.NONE, h.pooling)
        assertEquals(d, h.dModel)
        assertEquals(dp, h.dOut)
        assertEquals(0.5f, h.scale, 1e-6f)
        assertEquals(1.25f, h.temperature, 1e-6f)
    }

    @Test
    fun parsesLchdLinearHeader() {
        val d = 8
        val nc = 3
        val total = 32 + (nc * d + nc) * 4
        val buf = ByteBuffer.allocate(total).order(ByteOrder.LITTLE_ENDIAN)
        buf.put("LCHD".toByteArray(Charsets.US_ASCII))
        buf.putInt(1)
        buf.putInt(HeadType.LINEAR.code)
        buf.putInt(PoolingType.LAST.code)
        buf.putInt(d)
        buf.putInt(nc)
        buf.putFloat(1.0f)
        buf.putFloat(1.0f)

        val h = HeadBinaryHeader.parse(buf.array())
        assertEquals(HeadType.LINEAR, h.headType)
        assertEquals(PoolingType.LAST, h.pooling)
        assertEquals(8, h.dModel)
        assertEquals(3, h.dOut)
    }

    @Test
    fun parsesLegacyHeadBinWhenPresent() {
        val legacy = File("E:/mindPet/app/src/main/assets/kev/head.bin")
        if (!legacy.exists()) return
        val h = HeadBinaryHeader.parse(legacy)
        assertTrue(h.isLegacy)
        assertEquals(HeadType.POINTER, h.headType)
        assertEquals(1024, h.dModel)
        assertEquals(256, h.dOut)
    }
}
