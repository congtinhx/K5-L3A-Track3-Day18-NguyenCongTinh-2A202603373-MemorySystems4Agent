from __future__ import annotations

import dataclasses
import json
import tempfile
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tabulate import tabulate

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import estimate_tokens

COLUMNS = (
    "Agent",
    "Agent tokens only",
    "Prompt tokens processed",
    "Cross-session recall",
    "Response quality",
    "Memory growth (bytes)",
    "Compactions",
)
# Câu trả lời từ 60 token trở xuống được coi là "gọn" trong heuristic quality.
CONCISE_TOKEN_LIMIT = 60
HEDGE_MARKERS = ("chưa có thông tin", "chưa rõ", "không biết", "không nhớ")


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Đọc dataset JSON (list conversation) từ đĩa, kiểm tra cấu trúc tối thiểu."""

    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"{path} must contain a list of conversations")
    for conv in data:
        missing = {"id", "user_id", "turns", "recall_questions"} - set(conv)
        if missing:
            raise ValueError(f"conversation {conv.get('id')} missing {sorted(missing)}")
    return data


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def recall_points(answer: str, expected: list[str]) -> float:
    """1 nếu có đủ mọi chuỗi kỳ vọng, 0.5 nếu có một phần, 0 nếu không có / expected rỗng."""

    if not expected:
        return 0
    normalized = _norm(answer)
    hits = sum(1 for item in expected if _norm(item) in normalized)
    if hits == len(expected):
        return 1
    return 0.5 if hits else 0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Heuristic 0–5 (không phải đánh giá ngữ nghĩa của LLM thật).

    quality = 3 * recall_points            (0 / 1.5 / 3: trả lời đúng fact)
            + 1 nếu câu trả lời <= 60 token (gọn, đúng style người dùng yêu cầu)
            + 1 nếu không né tránh ("chưa có thông tin", "không biết", ...)
    Câu trả lời rỗng = 0.
    """

    if not (answer or "").strip():
        return 0.0
    score = 3 * recall_points(answer, expected)
    if estimate_tokens(answer) <= CONCISE_TOKEN_LIMIT:
        score += 1
    if not any(marker in _norm(answer) for marker in HEDGE_MARKERS):
        score += 1
    return float(max(0.0, min(5.0, score)))


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """TODO CP4: evaluate one agent over many conversations.

    Pseudocode:
    1. For each conversation: feed its turns, then immediately ask its recall questions.
    2. Track `agent tokens only`.
    3. Track `prompt tokens processed`.
    4. Give EVERY recall question its own fresh thread. Include those turns in token totals.
    5. Compute average recall and quality.
    6. Record memory file growth and compaction count.
    """

    users = list(dict.fromkeys(conv["user_id"] for conv in conversations))
    size_before = {user: agent.memory_file_size(user) for user in users}
    threads: list[str] = []
    recall_scores: list[float] = []
    quality_scores: list[float] = []

    for conv in conversations:
        user_id = conv["user_id"]
        train_thread = f"{conv['id']}::train"
        threads.append(train_thread)
        for turn in conv["turns"]:
            agent.reply(user_id, train_thread, turn)
        # Hỏi recall ngay sau conversation, mỗi câu một thread mới. Chỉ đưa câu hỏi vào agent;
        # expected_contains chỉ dùng cho hàm chấm.
        for index, item in enumerate(conv["recall_questions"]):
            recall_thread = f"{conv['id']}::recall-{index}"
            threads.append(recall_thread)
            answer = agent.reply(user_id, recall_thread, item["question"])["response"]
            recall_scores.append(recall_points(answer, item["expected_contains"]))
            quality_scores.append(heuristic_quality(answer, item["expected_contains"]))

    growth = sum(agent.memory_file_size(user) - size_before[user] for user in users)
    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=sum(agent.token_usage(t) for t in threads),
        prompt_tokens_processed=sum(agent.prompt_token_usage(t) for t in threads),
        recall_score=round(sum(recall_scores) / len(recall_scores), 3) if recall_scores else 0.0,
        response_quality=round(sum(quality_scores) / len(quality_scores), 3) if quality_scores else 0.0,
        memory_growth_bytes=growth,
        compactions=sum(agent.compaction_count(t) for t in threads),
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    """Bảng markdown với đủ 6 chỉ số."""

    table = [
        (
            row.agent_name,
            row.agent_tokens_only,
            row.prompt_tokens_processed,
            f"{row.recall_score:.3f}",
            f"{row.response_quality:.3f}",
            row.memory_growth_bytes,
            row.compactions,
        )
        for row in rows
    ]
    return tabulate(table, headers=COLUMNS, tablefmt="github")


def run_suite(title: str, conversations: list[dict[str, Any]], config) -> list[BenchmarkRow]:
    """Mỗi suite: state tạm mới, agent mới, cùng input và thứ tự cho cả hai agent."""

    rows: list[BenchmarkRow] = []
    for name, cls in (("Baseline", BaselineAgent), ("Advanced", AdvancedAgent)):
        with tempfile.TemporaryDirectory(prefix="day18-bench-") as tmp:
            suite_config = dataclasses.replace(config, state_dir=Path(tmp))
            agent = cls(suite_config, force_offline=True)
            rows.append(run_agent_benchmark(name, agent, conversations, suite_config))
    turns = sum(len(c["turns"]) for c in conversations)
    recalls = sum(len(c["recall_questions"]) for c in conversations)
    print(f"## {title}")
    print(f"{len(conversations)} conversation(s), {turns} turns, {recalls} recall questions "
          f"(threshold={config.compact_threshold_tokens}, keep={config.compact_keep_messages})")
    print()
    print(format_rows(rows))
    print()
    return rows


def main() -> None:
    """TODO CP4: run both benchmark suites.

    Required benchmark sections:
    - Standard benchmark from `lab/raw-data/conversations.json`
    - Long-context stress benchmark from `lab/raw-data/advanced_long_context.json`

    Compare:
    - Baseline
    - Advanced

    Keep the same output columns as listed in README.md:
    - Agent tokens only
    - Prompt tokens processed
    - Cross-session recall
    - Response quality
    - Memory growth (bytes)
    - Compactions
    """

    root = Path(__file__).resolve().parents[2]
    config = load_config(root)
    data_dir = root / "lab/raw-data"
    run_suite("Standard benchmark", load_conversations(data_dir / "conversations.json"), config)
    run_suite("Long-Context Stress benchmark", load_conversations(data_dir / "advanced_long_context.json"), config)


if __name__ == "__main__":
    main()
