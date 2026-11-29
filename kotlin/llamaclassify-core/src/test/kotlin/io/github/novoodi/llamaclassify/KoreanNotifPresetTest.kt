package io.github.novoodi.llamaclassify

import org.junit.Assert.assertEquals
import org.junit.Test

class KoreanNotifPresetTest {
    @Test
    fun groupChatKeepsLastFourContextLines() {
        val ctx = listOf(
            KoreanNotifPreset.Line("민수", "내일 몇 시?"),
            KoreanNotifPreset.Line("나", "7시"),
            KoreanNotifPreset.Line("지민", "a"),
            KoreanNotifPreset.Line("b", "c"),
            KoreanNotifPreset.Line("d", "e"),
        )
        assertEquals(
            "[대화방] 단톡\n[앞 대화]\n나: 7시\n지민: a\nb: c\nd: e\n[마지막 메시지]\n지민: 그럼 정문에서 봐",
            KoreanNotifPreset.chatState(true, ctx, KoreanNotifPreset.Line("지민", "그럼 정문에서 봐")),
        )
    }

    @Test
    fun notificationWithAndWithoutTitle() {
        assertEquals(
            "[앱] 토스\n[제목] 순금 복권\n[내용] 오늘 응모하지 않으면 사라져요.",
            KoreanNotifPreset.notifState("토스", "순금 복권", "오늘 응모하지 않으면 사라져요."),
        )
        assertEquals("[앱] 시계\n[내용] 오전 7:35", KoreanNotifPreset.notifState("시계", "", "오전 7:35"))
        assertEquals("[앱] 시계\n[내용] 오전 7:35", KoreanNotifPreset.notifState("시계", null, "오전 7:35"))
    }
}
