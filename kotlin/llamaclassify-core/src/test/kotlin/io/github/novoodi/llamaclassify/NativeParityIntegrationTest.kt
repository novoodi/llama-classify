package io.github.novoodi.llamaclassify

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File
import kotlin.math.abs

class NativeParityIntegrationTest {

    private data class ParityRow(
        val task: String,
        val ids: IntArray,
        val ptYes: Float,
    )

    private fun parseParityJson(raw: String): List<ParityRow> {
        val pattern = Regex("""\{\s*"text"\s*:\s*"(?:\\.|[^"\\])*"\s*,\s*"task"\s*:\s*"([^"]+)"\s*,\s*"ids"\s*:\s*\[([0-9,\s]+)\]\s*,\s*"pt_yes"\s*:\s*([0-9eE.+\-]+)\s*\}""")
        return pattern.findAll(raw).map { m ->
            val task = m.groupValues[1]
            val ids = m.groupValues[2].split(",").map { it.trim().toInt() }.toIntArray()
            val ptYes = m.groupValues[3].toFloat()
            ParityRow(task, ids, ptYes)
        }.toList()
    }

    @Test
    fun liveJniParityAndPrefixCowCache() {
        val libPath = System.getProperty("llamaclassify.lib") ?: "../../dist/windows-x64/llamaclassify.dll"
        val ggufPath = System.getProperty("llamaclassify.testModel")
            ?: "E:/AI 키보드 앱 만들기~/dataset-evaluation/llamacpp/kev-notif-v3-Q6_K.gguf"
        val headPath = System.getProperty("llamaclassify.testHead")
            ?: "E:/mindPet/app/src/main/assets/kev/head.bin"
        val parityPath = System.getProperty("llamaclassify.testParity")
            ?: "E:/mindPet/app/src/main/assets/kev/parity.json"

        val libFile = File(libPath)
        val ggufFile = File(ggufPath)
        val headFile = File(headPath)
        val parityFile = File(parityPath)

        assumeTrue(
            "Skipping live JNI test because native lib or GGUF fixture is absent",
            libFile.exists() && ggufFile.exists() && headFile.exists() && parityFile.exists(),
        )

        val rows = parseParityJson(parityFile.readText(Charsets.UTF_8))
        assertEquals(60, rows.size)

        LlamaClassifier.open(
            ggufFile,
            headFile,
            ClassifierConfig(execMode = ExecMode.SPARSE_PREFIX_COW),
            nativeLibFile = libFile,
        ).use { cow ->
            LlamaClassifier.open(
                ggufFile,
                headFile,
                ClassifierConfig(execMode = ExecMode.BASELINE_FULL_EMBED),
                nativeLibFile = libFile,
            ).use { base ->
                val boxEnd = cow.tokenize("<|box_end|>", parseSpecial = true).single()
                var agree = 0
                var maxDiffVsBase = 0f
                for (r in rows) {
                    val opts = r.ids.indices.filter { r.ids[it] == boxEnd }.toIntArray()
                    val decide = r.ids.size - 1
                    val pCow = cow.scorePointerIds(r.ids, decide, opts)
                    val pBase = base.scorePointerIds(r.ids, decide, opts)
                    if ((pCow[0] > 0.5f) == (r.ptYes > 0.5f)) agree++
                    maxDiffVsBase = maxOf(maxDiffVsBase, abs(pCow[0] - pBase[0]))
                }
                assertEquals(60, agree)
                assertTrue("maxDiffVsBase=$maxDiffVsBase", maxDiffVsBase < 5e-3f)

                val state = KoreanNotifPreset.chatState(
                    group = true,
                    context = listOf(KoreanNotifPreset.Line("지훈", "오늘 몇 시에 만나? 🔥")),
                    target = KoreanNotifPreset.Line("민수", "7시에 역 앞에서 만나고 영수증 좀 보내줄래?"),
                )
                val qs = listOf(
                    PointerQuestion("chat_question", KoreanNotifPreset.TASKS.getValue("chat_question")),
                    PointerQuestion("chat_request", KoreanNotifPreset.TASKS.getValue("chat_request")),
                    PointerQuestion("triage", "Choose the best category.", listOf("Urgent", "Normal", "Promo", "Ignore")),
                )

                val res1 = cow.classifyPointer(state, qs)
                val s1 = cow.stats()
                val res2 = cow.classifyPointer(state, qs)
                val s2 = cow.stats()

                assertEquals(s1.prefixCacheHits + 1L, s2.prefixCacheHits)
                assertEquals(0.0, s2.lastStatePrefillMs, 1e-9)
                assertEquals(res1.getValue("triage").probabilities.size, 4)
                assertEquals(1.0f, res2.getValue("triage").probabilities.sum(), 1e-4f)
                assertEquals(res1.getValue("chat_request").yesProb, res2.getValue("chat_request").yesProb, 1e-6f)
            }
        }
    }
}
