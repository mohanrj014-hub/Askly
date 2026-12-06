from src.config import MAX_HISTORY_MESSAGES


def recent_history(messages: list[dict]) -> list[dict]:
    return [
        {"role": message["role"], "content": message["content"]}
        for message in messages[-MAX_HISTORY_MESSAGES:]
        if message.get("role") in {"user", "assistant"}
    ]


def new_thread_title(question: str) -> str:
    title = " ".join(question.strip().split())
    return title if len(title) <= 42 else title[:39].rstrip() + "..."
