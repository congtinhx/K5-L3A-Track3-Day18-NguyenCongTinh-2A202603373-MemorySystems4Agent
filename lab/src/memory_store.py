from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

from vi_text import find_known_locations, normalize_text, split_sentences

# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
# Không bắt buộc lưu đúng dạng key-value này (lưu câu khẳng định nguyên văn rồi truy xuất
# theo từ khoá cũng được); tách fact thành field có cấu trúc là hướng bonus "Entity extraction".
PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}

# Field dạng "danh sách": giá trị mới được gộp (union) vào giá trị cũ thay vì ghi đè.
LIST_FIELDS = {"response_style", "interests"}
LIST_SEPARATOR = "; "


# ---------------------------------------------------------------------------
# Token estimator (dùng chung cho mọi agent và benchmark)
# ---------------------------------------------------------------------------

def estimate_tokens(text: str) -> int:
    """Ước lượng token xác định: ceil(số ký tự sau khi strip / 4); chuỗi rỗng = 0."""

    stripped = (text or "").strip()
    if not stripped:
        return 0
    return max(1, math.ceil(len(stripped) / 4))


# ---------------------------------------------------------------------------
# Persistent profile: một file User.md cho mỗi user
# ---------------------------------------------------------------------------

_SAFE_ID = re.compile(r"[^A-Za-z0-9_-]")
_PROFILE_LINE = re.compile(r"^- ([a-z_]+): (.*)$")
PROFILE_HEADER = "# User Profile\n"


@dataclass
class UserProfileStore:
    """Persistent storage for `User.md` (mỗi user một thư mục riêng dưới `root_dir`)."""

    root_dir: Path

    def __post_init__(self) -> None:
        self.root_dir = Path(self.root_dir)

    def path_for(self, user_id: str) -> Path:
        raw = (user_id or "").strip()
        if not raw:
            raise ValueError("user_id must not be empty")
        safe = _SAFE_ID.sub("_", raw).strip("_-")
        if not safe:
            raise ValueError(f"unsafe user_id: {user_id!r}")
        if safe != raw:
            # Hai ID khác nhau có thể cùng ra một slug (vd "a/b" và "a_b"): thêm hash ID gốc.
            safe = f"{safe}-{hashlib.sha1(raw.encode('utf-8')).hexdigest()[:8]}"
        root = self.root_dir.resolve()
        path = (root / safe / "User.md").resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"user path escapes profile root: {user_id!r}")
        return path

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        if not path.exists():
            return ""
        return path.read_text(encoding="utf-8")

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8", newline="\n")
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        if not search_text:
            return False
        content = self.read_text(user_id)
        if search_text not in content:
            return False
        self.write_text(user_id, content.replace(search_text, replacement, 1))
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        return path.stat().st_size if path.exists() else 0

    # --- helper có cấu trúc trên nền read/write/edit ---

    def facts(self, user_id: str) -> dict[str, str]:
        return parse_profile(self.read_text(user_id))

    def upsert_facts(self, user_id: str, updates: dict[str, str]) -> bool:
        """Ghi các fact mới vào User.md; correction ghi đè đúng dòng cũ bằng `edit_text`."""

        if not updates:
            return False
        current = self.facts(user_id)
        changed = False
        if not self.read_text(user_id).strip():
            self.write_text(user_id, PROFILE_HEADER)
        for key, value in updates.items():
            merged = merge_fact_value(key, current.get(key), value)
            if merged == current.get(key):
                continue
            new_line = f"- {key}: {merged}"
            if key in current:
                self.edit_text(user_id, f"- {key}: {current[key]}", new_line)
            else:
                content = self.read_text(user_id)
                if content and not content.endswith("\n"):
                    content += "\n"
                self.write_text(user_id, content + new_line + "\n")
            current[key] = merged
            changed = True
        return changed


def parse_profile(text: str) -> dict[str, str]:
    facts: dict[str, str] = {}
    for line in (text or "").splitlines():
        match = _PROFILE_LINE.match(line.strip())
        if match:
            facts[match.group(1)] = match.group(2).strip()
    return facts


def merge_fact_value(key: str, old: str | None, new: str) -> str:
    """Field đơn trị: giá trị mới thắng (correction). Field danh sách: gộp không trùng."""

    if key not in LIST_FIELDS or not old:
        return _canonical_list(new) if key in LIST_FIELDS else new
    return _canonical_list(old + LIST_SEPARATOR + new)


def _canonical_list(value: str) -> str:
    items: list[str] = []
    for item in value.split(LIST_SEPARATOR):
        item = item.strip()
        if item and item.casefold() not in {x.casefold() for x in items}:
            items.append(item)
    # "3 bullet" cụ thể hơn "bullet" chung chung.
    if any(re.fullmatch(r"\d+ bullet", x) for x in items):
        items = [x for x in items if x != "bullet"]
    return LIST_SEPARATOR.join(items)


def merge_facts(base: dict[str, str], updates: dict[str, str]) -> dict[str, str]:
    merged = dict(base)
    for key, value in updates.items():
        merged[key] = merge_fact_value(key, merged.get(key), value)
    return merged


# ---------------------------------------------------------------------------
# Trích fact từ câu nói của người dùng (heuristic, không gọi model)
# ---------------------------------------------------------------------------

_CLAUSE_SPLIT = re.compile(r"\s*[,;:]\s*|\s+(?:nhưng|chứ|dù|mặc dù)\s+", re.IGNORECASE)
_STOP = r"(?=\s+(?:và|nhưng|như cũ|mỗi|cho|để)\b|[,.;:!?]|$)"
_REQUEST = re.compile(
    r"(?:^|[,:]\s*)(?:hãy\s+)?(?:nhắc lại|tóm tắt ngắn về mình|cho mình biết)"
    r"|\b(?:là gì|gì|ở đâu|đâu|nào|là ai)(?:\s+(?:nhỉ|vậy|thế|ạ))?\s*[.!]*$",
    re.IGNORECASE,
)

_LOCATION_NOISE = (
    "không còn", "không sống", "không ở", "không phải", "chỉ là", "họp", "lúc đầu", "trước đó",
    "trước đây", "ví dụ", "nếu", "đùa", "du lịch", "công tác", "đi chơi", "từng",
)
_PROFESSION_NOISE = (
    "không còn", "không phải", "không làm", "chỉ là", "đùa", "nếu", "đừng", "nghề cũ", "từng",
    "trước đây", "hay là",
)
_PROFESSION_MARKERS = ("làm", "là", "nghề", "chuyển sang", "công việc")
_PROFESSION = re.compile(
    r"(?<![\w-])([A-Za-z][A-Za-z0-9+.]*\s(?:engineer|developer|manager|scientist|designer|analyst|architect))\b",
    re.IGNORECASE,
)
_NAME = re.compile(r"\btên\s+(?:mình|tôi|em|của mình)?\s*là\s+([^,.;:!?]+?)" + _STOP, re.IGNORECASE)
_DRINK = re.compile(
    r"(?:đồ uống yêu thích(?: của mình)?(?: vẫn)? là|vẫn uống|hay uống|thích uống)\s+([^,.;:!?]+?)" + _STOP,
    re.IGNORECASE,
)
_FOOD = re.compile(
    r"(?:món ăn yêu thích(?: của mình)?(?: vẫn)? là|món ruột(?: của mình)? là)\s+([^,.;:!?]+?)" + _STOP,
    re.IGNORECASE,
)
_PET = re.compile(r"\bnuôi\s+(?:một\s+|1\s+|hai\s+|2\s+)?(?:bé|con|chú|em)?\s*([^\s,.;:!?]+(?:\s+tên\s+[^\s,.;:!?]+)?)", re.IGNORECASE)
_STYLE_TRIGGER = re.compile(r"trả lời|style|giải thích|phong cách", re.IGNORECASE)
_STYLE_TOKENS = (
    (re.compile(r"\b(\d+)\s+bullet", re.IGNORECASE), None),
    (re.compile(r"ngắn gọn", re.IGNORECASE), "ngắn gọn"),
    (re.compile(r"\bbullet\b", re.IGNORECASE), "bullet"),
    (re.compile(r"rõ ý", re.IGNORECASE), "rõ ý"),
    (re.compile(r"có cấu trúc", re.IGNORECASE), "có cấu trúc"),
    (re.compile(r"ví dụ thực tế", re.IGNORECASE), "có ví dụ thực tế"),
    (re.compile(r"ví dụ thực chiến", re.IGNORECASE), "có ví dụ thực chiến"),
    (re.compile(r"trade-off", re.IGNORECASE), "so sánh trade-off"),
    (re.compile(r"định lượng", re.IGNORECASE), "có định lượng"),
)
_INTEREST_TRIGGER = re.compile(r"(?<!không )\b(?:thích|quan tâm|đam mê|đang học|học thêm)\b", re.IGNORECASE)
_INTEREST_TERMS = (
    "AI ứng dụng", "AI agent", "machine learning", "deep learning", "data engineering", "async Python",
    "Python", "JavaScript", "TypeScript", "Rust", "Java", "Kotlin", "MLOps", "DevOps", "RAG", "LLM",
    "NLP", "evaluation", "AI",
)


def is_request(sentence: str) -> bool:
    """Câu hỏi hoặc yêu cầu nhắc lại: không được lưu thành fact."""

    sentence = normalize_text(sentence)
    return sentence.endswith("?") or bool(_REQUEST.search(sentence))


def _clauses(sentence: str) -> list[str]:
    return [c for c in _CLAUSE_SPLIT.split(sentence) if c and c.strip()]


def _has_any(text: str, words: tuple[str, ...]) -> bool:
    lowered = text.casefold()
    return any(w in lowered for w in words)


def _extract_location(sentence: str) -> str | None:
    found = None
    for clause in _clauses(sentence):
        if _has_any(clause, _LOCATION_NOISE):
            continue
        for name, start in find_known_locations(clause):
            before = normalize_text(clause)[:start].casefold()
            if re.search(r"(?:\bở|\bsống|\bsang|\btại|nơi ở(?: hiện tại)? là)\s*$", before):
                found = name  # câu sau / mệnh đề sau thắng: thông tin mới nhất trong câu
    return found


def _extract_profession(sentence: str) -> str | None:
    found = None
    for clause in _clauses(sentence):
        if _has_any(clause, _PROFESSION_NOISE) or not _has_any(clause, _PROFESSION_MARKERS):
            continue
        for match in _PROFESSION.finditer(clause):
            prefix = match.group(1).split()[0].casefold()
            if prefix in {"sang", "la", "lam"}:
                continue
            found = match.group(1)
    return found


def _extract_style(sentence: str) -> str | None:
    if not _STYLE_TRIGGER.search(sentence):
        return None
    items: list[str] = []
    for clause in _clauses(sentence):
        if re.search(r"không (?:thích|muốn)", clause, re.IGNORECASE):
            continue
        for pattern, label in _STYLE_TOKENS:
            for match in pattern.finditer(clause):
                items.append(f"{match.group(1)} bullet" if label is None else label)
    return _canonical_list(LIST_SEPARATOR.join(items)) if items else None


def _extract_interests(sentence: str) -> str | None:
    if not _INTEREST_TRIGGER.search(sentence):
        return None
    text = sentence
    items: list[str] = []
    for term in _INTEREST_TERMS:
        pattern = re.compile(r"(?<![\w-])" + re.escape(term) + r"(?![\w-])")
        if pattern.search(text):
            items.append(term)
            text = pattern.sub(" ", text)  # tránh đếm "AI" lần nữa sau "AI ứng dụng"
    return LIST_SEPARATOR.join(items) if items else None


def _first(pattern: re.Pattern[str], sentence: str) -> str | None:
    match = pattern.search(sentence)
    if not match:
        return None
    value = normalize_text(match.group(1))
    return value or None


def extract_profile_updates(message: str) -> dict[str, str]:
    """Chuyển câu nói thô thành fact ổn định theo `PROFILE_FIELDS`.

    - Bỏ câu hỏi / câu yêu cầu nhắc lại.
    - Làm việc theo mệnh đề: mệnh đề chứa dấu hiệu nhiễu ("chỉ là", "đi họp", "câu đùa",
      "không còn", "lúc đầu"...) không được ghi đè nơi ở / nghề.
    - Câu/mệnh đề sau thắng câu trước, nên correction trong cùng message cũng đúng.
    """

    updates: dict[str, str] = {}
    for sentence in split_sentences(message):
        if is_request(sentence):
            continue
        found: dict[str, str | None] = {
            "name": _first(_NAME, sentence),
            "location": _extract_location(sentence),
            "profession": _extract_profession(sentence),
            "favorite_drink": _first(_DRINK, sentence),
            "favorite_food": _first(_FOOD, sentence),
            "pet": _first(_PET, sentence),
            "response_style": _extract_style(sentence),
            "interests": _extract_interests(sentence),
        }
        if found["name"] and len(found["name"].split()) > 5:
            found["name"] = None
        for key, value in found.items():
            if value:
                updates[key] = merge_fact_value(key, updates.get(key), value)
    return updates


# ---------------------------------------------------------------------------
# Trả lời từ fact (dùng chung cho Baseline - fact trong thread, Advanced - User.md)
# ---------------------------------------------------------------------------

_FIELD_QUERIES = {
    "name": r"\btên\b|là ai",
    "location": r"ở đâu|nơi ở|đang ở|còn ở|\bsống\b",
    "profession": r"nghề|làm gì|công việc",
    "response_style": r"style|kiểu trả lời|trả lời như|phong cách",
    "interests": r"quan tâm|sở thích kỹ thuật",
    "favorite_drink": r"đồ uống|uống gì",
    "favorite_food": r"món ăn|ăn gì",
    "pet": r"\bnuôi\b|thú cưng",
}


def requested_fields(message: str) -> list[str]:
    text = normalize_text(message).casefold()
    if not any(is_request(s) for s in split_sentences(message)):
        return []
    return [key for key, pattern in _FIELD_QUERIES.items() if re.search(pattern, text)]


def answer_from_facts(facts: dict[str, str], message: str) -> str | None:
    """Trả câu trả lời cho câu hỏi recall, hoặc None nếu message không phải câu hỏi."""

    fields = requested_fields(message)
    is_question = any(is_request(s) for s in split_sentences(message))
    if not is_question:
        return None
    if not fields:
        return "Mình chưa rõ bạn muốn hỏi thông tin nào."
    lines = []
    for key in fields:
        value = facts.get(key)
        lines.append(f"- {PROFILE_FIELDS[key]}: {value if value else 'mình chưa có thông tin này'}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Compact memory
# ---------------------------------------------------------------------------

_SUMMARY_FACT = re.compile(r"^\* ([a-z_]+): (.*)$")
_SUMMARY_NOTE = re.compile(r"^~ (.*)$")
NOTE_WORDS = 10


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Tóm tắt heuristic.

    - Message role `summary` (summary cũ) được parse lại để kế thừa fact và ghi chú.
    - Fact ổn định (theo `extract_profile_updates`) được giữ đầy đủ: `* key: value`.
    - Phần còn lại chỉ giữ ghi chú ngắn (NOTE_WORDS từ đầu) của tối đa `max_items` message user
      gần nhất: `~ ...`. Nhờ vậy summary ngắn hơn lịch sử bị thay thế nhưng không mất fact.
    """

    facts: dict[str, str] = {}
    notes: list[str] = []
    for message in messages:
        role = message.get("role", "")
        content = message.get("content", "") or ""
        if role == "summary":
            for line in content.splitlines():
                fact = _SUMMARY_FACT.match(line)
                note = _SUMMARY_NOTE.match(line)
                if fact:
                    facts = merge_facts(facts, {fact.group(1): fact.group(2)})
                elif note:
                    notes.append(note.group(1))
            continue
        if role != "user":
            continue  # câu trả lời của assistant offline không chứa fact mới
        facts = merge_facts(facts, extract_profile_updates(content))
        words = normalize_text(content).split()
        if words:
            snippet = " ".join(words[:NOTE_WORDS]) + ("…" if len(words) > NOTE_WORDS else "")
            notes.append(snippet)
    notes = notes[-max_items:] if max_items > 0 else []
    lines = [f"* {key}: {value}" for key, value in facts.items()]
    lines += [f"~ {note}" for note in notes]
    return "\n".join(lines)


@dataclass
class CompactMemoryManager:
    """Compact memory cho thread dài: giữ nguyên recent messages, nén phần cũ vào summary."""

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def _thread(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            self.state[thread_id] = {"messages": [], "summary": "", "compactions": 0}
        return self.state[thread_id]

    @staticmethod
    def context_tokens(thread: dict[str, object]) -> int:
        messages = thread["messages"]  # type: ignore[assignment]
        return estimate_tokens(str(thread["summary"])) + sum(
            estimate_tokens(m["content"]) for m in messages  # type: ignore[union-attr]
        )

    def append(self, thread_id: str, role: str, content: str) -> None:
        thread = self._thread(thread_id)
        messages: list[dict[str, str]] = thread["messages"]  # type: ignore[assignment]
        messages.append({"role": role, "content": content})
        keep = max(0, self.keep_messages)
        if self.context_tokens(thread) > self.threshold_tokens and len(messages) > keep:
            old = messages[: len(messages) - keep]
            recent = messages[len(messages) - keep :]
            previous = str(thread["summary"])
            source = ([{"role": "summary", "content": previous}] if previous else []) + old
            thread["summary"] = summarize_messages(source)
            thread["messages"] = recent
            thread["compactions"] = int(thread["compactions"]) + 1  # type: ignore[arg-type]

    def context(self, thread_id: str) -> dict[str, object]:
        thread = self.state.get(thread_id)
        if thread is None:
            return {"messages": [], "summary": "", "compactions": 0}
        return {
            "messages": [dict(m) for m in thread["messages"]],  # type: ignore[union-attr]
            "summary": str(thread["summary"]),
            "compactions": int(thread["compactions"]),  # type: ignore[arg-type]
        }

    def compaction_count(self, thread_id: str) -> int:
        thread = self.state.get(thread_id)
        return int(thread["compactions"]) if thread else 0  # type: ignore[arg-type]
