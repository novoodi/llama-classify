from __future__ import annotations

import unittest

from llama_classify.presets.korean_notif import (
    CHAT_REQUEST,
    NOTIF_TIMELY,
    TASKS,
    ChatLine,
    chat_state,
    notif_state,
)


class KoreanPresetTests(unittest.TestCase):
    def test_group_chat_keeps_last_four_lines(self) -> None:
        ctx = [
            ChatLine("민수", "내일 몇 시?"),
            ChatLine("나", "7시"),
            ChatLine("지민", "a"),
            ChatLine("b", "c"),
            ChatLine("d", "e"),
        ]
        expected = "[대화방] 단톡\n[앞 대화]\n나: 7시\n지민: a\nb: c\nd: e\n[마지막 메시지]\n지민: 그럼 정문에서 봐"
        self.assertEqual(chat_state(True, ctx, ChatLine("지민", "그럼 정문에서 봐")), expected)

    def test_one_on_one_without_context(self) -> None:
        self.assertEqual(
            chat_state(False, [], ChatLine("엄마", "우유 사 와")),
            "[대화방] 1:1\n[마지막 메시지]\n엄마: 우유 사 와",
        )

    def test_notif_state(self) -> None:
        self.assertEqual(
            notif_state("토스", "순금 복권", "오늘 응모하지 않으면 사라져요."),
            "[앱] 토스\n[제목] 순금 복권\n[내용] 오늘 응모하지 않으면 사라져요.",
        )
        self.assertEqual(notif_state("시계", "", "오전 7:35"), "[앱] 시계\n[내용] 오전 7:35")
        self.assertEqual(notif_state("시계", None, "오전 7:35"), "[앱] 시계\n[내용] 오전 7:35")

    def test_task_instructions_match_training(self) -> None:
        self.assertEqual(
            TASKS[NOTIF_TIMELY],
            "Does the user need to see or act on this Korean phone notification today? Fake urgency in ads does not count.",
        )
        self.assertTrue(TASKS[CHAT_REQUEST].startswith("The last Korean chat message was sent to the phone owner (나)."))


if __name__ == "__main__":
    unittest.main()
