from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import answer_from_facts, estimate_tokens, extract_profile_updates, merge_facts
from model_provider import build_chat_model


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


class BaselineAgent:
    """TODO CP2: implement Agent A.

    Requirements:
    - Within-session memory only
    - No persistent `User.md`
    - Should forget long-term facts across new threads
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        # Khoá phiên = (user, thread) để hai user trùng tên thread không thấy lịch sử của nhau.
        self.sessions: dict[str, SessionState] = {}
        self._keys_by_thread: dict[str, list[str]] = {}
        self._current_user = ""

        # (Tuỳ chọn, bonus) bật live mode khi config cho phép, ví dụ:
        # if not force_offline and self.config.live_mode:
        #     self.langchain_agent = self._maybe_build_langchain_agent()
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """TODO CP2: return the agent response and token accounting.

        Pseudocode:
        - If a live agent exists, call the live path.
        - Otherwise use a deterministic offline path.

        Return contract (dùng chung cho benchmark và chấm tự động):
        - trả về `dict` có ít nhất key `"response"` (str): câu trả lời của agent
        - có thể thêm key khác, ví dụ `"prompt_tokens"`, `"mode"`
        """

        self._current_user = user_id
        # Live mode là bonus và chưa triển khai: luôn dùng đường offline xác định.
        return self._reply_offline(thread_id, message)

    @staticmethod
    def _session_key(user_id: str, thread_id: str) -> str:
        return f"{user_id}\x1f{thread_id}"

    def _session(self, user_id: str, thread_id: str) -> SessionState:
        key = self._session_key(user_id, thread_id)
        if key not in self.sessions:
            self.sessions[key] = SessionState()
            self._keys_by_thread.setdefault(thread_id, []).append(key)
        return self.sessions[key]

    def token_usage(self, thread_id: str) -> int:
        return sum(self.sessions[k].token_usage for k in self._keys_by_thread.get(thread_id, []))

    def prompt_token_usage(self, thread_id: str) -> int:
        return sum(self.sessions[k].prompt_tokens_processed for k in self._keys_by_thread.get(thread_id, []))

    def compaction_count(self, thread_id: str) -> int:
        # Baseline has no compact memory.
        return 0

    def memory_file_size(self, user_id: str) -> int:
        # Baseline has no persistent memory file, so memory growth is always 0.
        return 0

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        """TODO CP2: implement a simple offline behavior.

        Suggested behavior:
        - Store the new user message in the session
        - Generate a short deterministic reply
        - Update token counts
        - Never remember facts across different thread ids
        """

        session = self._session(self._current_user, thread_id)
        session.messages.append({"role": "user", "content": message})

        # Baseline gửi TOÀN BỘ lịch sử thread vào prompt mỗi lượt (gồm message hiện tại 1 lần).
        prompt_tokens = sum(estimate_tokens(m["content"]) for m in session.messages)
        session.prompt_tokens_processed += prompt_tokens

        # Chỉ "nhớ" những gì nằm trong lịch sử của chính thread này (không có User.md).
        thread_facts: dict[str, str] = {}
        for item in session.messages:
            if item["role"] == "user":
                thread_facts = merge_facts(thread_facts, extract_profile_updates(item["content"]))
        answer = answer_from_facts(thread_facts, message)
        response = answer if answer is not None else "Đã ghi nhận trong cuộc trò chuyện này."

        session.messages.append({"role": "assistant", "content": response})
        session.token_usage += estimate_tokens(message) + estimate_tokens(response)
        return {"response": response, "prompt_tokens": prompt_tokens, "mode": "offline"}

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — bỏ qua được nếu chỉ làm offline.

        Optionally wire `create_agent` + `InMemorySaver` here.

        Use `build_chat_model(self.config.model)` so the baseline can run with any supported provider.
        """

        raise NotImplementedError
