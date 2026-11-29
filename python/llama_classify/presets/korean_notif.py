"""Korean chat & phone notification triage preset (extracted from mindPet kev-notif-v3)."""

from __future__ import annotations

from dataclasses import dataclass

CHAT_CONTEXT_MAX = 4

CHAT_QUESTION = "chat_question"
CHAT_REQUEST = "chat_request"
NOTIF_PROMO = "notif_promo"
NOTIF_TIMELY = "notif_timely"

TASKS: dict[str, str] = {
    CHAT_QUESTION: (
        "The last Korean chat message was sent to the phone owner (나). "
        "Does it ask 나 a genuine question that needs an answer? "
        "Rhetorical questions, self-talk about the sender's own matters, "
        "unfinished story fragments, and questions aimed at someone else in a group chat do not count."
    ),
    CHAT_REQUEST: (
        "The last Korean chat message was sent to the phone owner (나). "
        "Does it ask 나 to do something? "
        "Joking or exclamatory commands, story fragments, the sender's own promises, "
        "and requests aimed at someone else in a group chat do not count. "
        "A request split across several consecutive messages counts."
    ),
    NOTIF_PROMO: (
        "Is this Korean phone notification mainly trying to pull the user into the app "
        "for the sender's benefit, such as ads, discounts, coupons, events, points to claim, "
        "recommendations, or engagement nudges?"
    ),
    NOTIF_TIMELY: (
        "Does the user need to see or act on this Korean phone notification today? "
        "Fake urgency in ads does not count."
    ),
}


@dataclass(frozen=True)
class ChatLine:
    who: str
    text: str


def chat_state(group: bool, context: list[ChatLine], target: ChatLine) -> str:
    lines = [f"[대화방] {'단톡' if group else '1:1'}"]
    ctx = context[-CHAT_CONTEXT_MAX:]
    if ctx:
        lines.append("[앞 대화]")
        lines.extend(f"{line.who}: {line.text}" for line in ctx)
    lines.append("[마지막 메시지]")
    lines.append(f"{target.who}: {target.text}")
    return "\n".join(lines)


def notif_state(app: str, title: str | None, text: str) -> str:
    lines = [f"[앱] {app}"]
    if title:
        lines.append(f"[제목] {title}")
    lines.append(f"[내용] {text}")
    return "\n".join(lines)
