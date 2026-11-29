package io.github.novoodi.llamaclassify

import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Test
import java.io.File
import java.nio.file.Files
import java.util.concurrent.atomic.AtomicInteger

class LazyClassifierRuntimeTest {
    @Test
    fun brokenSignatureIsNotRetriedAndMissingFilesReturnNull() = runBlocking {
        val tempDir = Files.createTempDirectory("lc-runtime-test").toFile()
        try {
            val missing = File(tempDir, "missing.gguf")
            val head = File(tempDir, "head.bin").apply { writeBytes(ByteArray(32)) }
            val rtMissing = LazyClassifierRuntime(missing, head)
            assertNull(rtMissing.classifyPointer("hello", listOf(PointerQuestion("q", "instr"))))
            assertFalse(rtMissing.isLoaded)

            val gguf = File(tempDir, "fake.gguf").apply { writeBytes(ByteArray(16)) }
            val calls = AtomicInteger(0)
            val rtBroken = LazyClassifierRuntime(gguf, head) { _, _, _ ->
                calls.incrementAndGet()
                error("corrupted gguf")
            }
            assertNull(rtBroken.classifyPointer("hello", listOf(PointerQuestion("q", "instr"))))
            assertNull(rtBroken.classifyPointer("hello", listOf(PointerQuestion("q", "instr"))))
            assertEquals(1, calls.get())
        } finally {
            tempDir.deleteRecursively()
        }
    }
}
