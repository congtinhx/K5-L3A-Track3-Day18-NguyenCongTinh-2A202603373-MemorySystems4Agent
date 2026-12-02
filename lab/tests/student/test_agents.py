from __future__ import annotations

import dataclasses
import unicodedata
from pathlib import Path

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import CompactMemoryManager, UserProfileStore, estimate_tokens


def norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def make_config(tmp_path: Path):
    """Config cô lập cho test: state trong tmp_path, ngưỡng compact nhỏ để nén nhanh."""

    config = load_config(tmp_path)
    return dataclasses.replace(
        config,
        state_dir=tmp_path / "state",
        compact_threshold_tokens=80,
        compact_keep_messages=2,
        live_mode=False,
    )


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    """User.md: chưa có file -> rỗng; ghi/đọc lại qua instance mới; edit đúng 1 lần; tách user."""

    store = UserProfileStore(tmp_path / "profiles")
    assert store.read_text("bao_tram") == ""
    assert store.file_size("bao_tram") == 0

    path = store.write_text("bao_tram", "- location: Cần Thơ\n- note: Cần Thơ\n")
    store.write_text("quoc_viet", "- location: Vũng Tàu\n")
    assert path.name == "User.md" and path.exists()
    assert path.resolve().is_relative_to((tmp_path / "profiles").resolve())

    assert store.edit_text("bao_tram", "Cần Thơ", "Quy Nhơn") is True
    assert store.read_text("bao_tram") == "- location: Quy Nhơn\n- note: Cần Thơ\n"  # chỉ lần đầu
    assert store.edit_text("bao_tram", "Hà Nội", "x") is False
    assert store.read_text("quoc_viet") == "- location: Vũng Tàu\n"  # user khác không bị đụng

    # đọc lại bằng instance mới (chứng minh nằm trên đĩa, không phải RAM)
    fresh = UserProfileStore(tmp_path / "profiles")
    assert fresh.facts("bao_tram")["location"] == "Quy Nhơn"
    assert fresh.file_size("bao_tram") == len(fresh.read_text("bao_tram").encode("utf-8"))

    # correction có cấu trúc thay đúng dòng cũ, không nhân đôi field
    fresh.upsert_facts("bao_tram", {"location": "Đà Lạt"})
    assert fresh.read_text("bao_tram").count("- location:") == 1
    assert fresh.facts("bao_tram")["location"] == "Đà Lạt"

    # ID nguy hiểm bị từ chối hoặc vẫn nằm trong root
    for bad in ("../escape", "..\\escape", "/etc/passwd"):
        try:
            p = store.path_for(bad)
        except ValueError:
            continue
        assert p.resolve().is_relative_to((tmp_path / "profiles").resolve())
    assert store.path_for("a/b") != store.path_for("a_b")


def test_compact_trigger(tmp_path: Path) -> None:
    """Thread dài phải nén: giữ recent đúng thứ tự, summary kế thừa fact cũ, counter riêng theo thread."""

    config = make_config(tmp_path)
    manager = CompactMemoryManager(config.compact_threshold_tokens, config.compact_keep_messages)
    manager.append("long", "user", "Mình tên là Bảo Trâm. Mình đang sống ở Quy Nhơn.")
    filler = [("Ghi chép về pipeline dữ liệu và kiểm thử. " * 8) + str(i) for i in range(8)]
    for text in filler:
        manager.append("long", "user", text)
    manager.append("short", "user", "chỉ một tin")

    ctx = manager.context("long")
    assert manager.compaction_count("long") >= 2
    assert ctx["compactions"] == manager.compaction_count("long")
    assert ctx["messages"] == [{"role": "user", "content": t} for t in filler[-2:]]
    summary = norm(ctx["summary"])
    assert "bảo trâm" in summary and "quy nhơn" in summary  # fact sống sót qua nhiều lần nén
    replaced = sum(estimate_tokens(t) for t in filler[:-2]) + estimate_tokens("Mình tên là Bảo Trâm.")
    assert 0 < estimate_tokens(ctx["summary"]) < replaced  # summary thật sự ngắn hơn
    assert manager.compaction_count("short") == 0
    assert manager.context("short")["messages"] == [{"role": "user", "content": "chỉ một tin"}]


def test_cross_session_recall(tmp_path: Path) -> None:
    """Advanced nhớ qua instance mới + thread mới, kể cả sau correction; Baseline quên ở thread mới."""

    config = make_config(tmp_path)
    advanced = AdvancedAgent(config, force_offline=True)
    baseline = BaselineAgent(config, force_offline=True)
    for message in (
        "Tôi tên là Bảo Trâm. Tôi sống ở Cần Thơ và làm data scientist.",
        "Tôi không còn sống ở Cần Thơ, giờ tôi chuyển sang ở Quy Nhơn.",
        "Singapore chỉ là nơi đi họp tuần trước, không phải nơi tôi ở.",
        "Tôi có sống ở Cần Thơ không?",
    ):
        advanced.reply("tram", "learn", message)
        baseline.reply("tram", "learn", message)
    advanced.reply("khoa", "learn", "Mình tên là Quốc Khoa. Mình ở Hải Phòng.")

    question = "Nhắc lại tên, nơi ở hiện tại và nghề của mình."
    restarted = AdvancedAgent(config, force_offline=True)
    answer = norm(restarted.reply("tram", "fresh", question)["response"])
    assert "bảo trâm" in answer and "quy nhơn" in answer and "data scientist" in answer
    for wrong in ("cần thơ", "singapore", "quốc khoa", "hải phòng"):
        assert wrong not in answer

    # Baseline: nhớ trong thread cũ, quên ở thread mới, không tạo User.md
    assert "bảo trâm" in norm(baseline.reply("tram", "learn", "Mình tên gì?")["response"])
    assert "bảo trâm" not in norm(baseline.reply("tram", "fresh", question)["response"])
    assert baseline.memory_file_size("tram") == 0
    assert advanced.memory_file_size("tram") > 0


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    """Thread dài: Advanced nén nên prompt thấp hơn Baseline, vẫn trả lời được fact đầu thread."""

    config = make_config(tmp_path)
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)
    first = "Mình tên là Quốc Khoa và mình ở Hải Phòng."
    baseline.reply("khoa", "long", first)
    advanced.reply("khoa", "long", first)
    for index in range(30):
        text = ("Nhật ký vận hành hệ thống, cảnh báo và số liệu latency. " * 9) + str(index)
        baseline.reply("khoa", "long", text)
        advanced.reply("khoa", "long", text)

    assert baseline.compaction_count("long") == 0
    assert advanced.compaction_count("long") > 0
    assert 0 < advanced.prompt_token_usage("long") < baseline.prompt_token_usage("long") / 2
    # cùng nội dung hội thoại -> token hội thoại (không lặp lịch sử) có cùng bậc độ lớn
    assert advanced.token_usage("long") > 0 and baseline.token_usage("long") > 0

    answer = norm(advanced.reply("khoa", "long", "Mình tên gì và ở đâu?")["response"])
    assert "quốc khoa" in answer and "hải phòng" in answer
