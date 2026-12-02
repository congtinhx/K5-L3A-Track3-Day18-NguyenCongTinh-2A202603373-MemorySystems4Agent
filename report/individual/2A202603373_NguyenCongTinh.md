# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- Họ và tên: Nguyễn Công Tình
- MSSV: 2A202603373
- Link repo và commit code đã chạy: https://github.com/congtinhx/K5-L3A-Track3-Day18-NguyenCongTinh-2A202603373-MemorySystems4Agent — commit `84bc5e3`
- Môi trường đã chạy log trong `lab/results/`: Windows, PowerShell, 3.12.10, pytest 9.1.1, tabulate 0.10.0 (bản offline, không API key). Log đã chuyển từ UTF-16 (Tee-Object) sang UTF-8 để GitHub hiển thị đúng; nội dung không đổi.
- Lệnh (từ root repo):

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\Activate.ps1
python -m pip install -r lab/config/requirements.txt
set -o pipefail
python lab/tools/check_frozen.py
python lab/tools/test_lab.py lab/tests/autograder -q 2>&1 | tee lab/results/pytest-core.txt
python lab/tools/test_lab.py lab/tests/student -q 2>&1 | tee lab/results/pytest-student.txt
python lab/src/benchmark.py 2>&1 | tee lab/results/benchmark.txt
```

Kết quả: `FROZEN OK: 39/39`, autograder **27 passed**, test cá nhân **4 passed**, toàn bộ `python lab/tools/test_lab.py -q` **51 passed** (27 autograder + 4 cá nhân + 20 hạ tầng).

## Thiết kế CP1–CP3

**Ba lớp memory tách biệt**

| Lớp | Nơi lưu | Vai trò | Hàm chính |
|---|---|---|---|
| Short-term | `CompactMemoryManager.state[(user, thread)]["messages"]` (RAM) | giữ nguyên văn các message gần nhất để xử lý follow-up | `append`, `context` |
| Compact summary | `state[...]["summary"]` (RAM, theo thread) | thay phần lịch sử cũ bằng fact + ghi chú ngắn để giảm prompt | `summarize_messages`, `append` |
| Persistent | `state_dir/profiles/<user>/User.md` (đĩa) | fact ổn định của user, sống qua instance và thread mới | `UserProfileStore.*`, `upsert_facts` |

**Estimator** (`estimate_tokens`): `ceil(len(text.strip()) / 4)`, chuỗi rỗng/toàn khoảng trắng = 0. Dùng chung cho Baseline, Advanced, compact và benchmark nên hai agent được đếm cùng một cách.

**Định dạng `User.md`**: markdown có cấu trúc, mỗi field một dòng `- key: value` theo `PROFILE_FIELDS`:

```markdown
# User Profile
- name: DũngCT Stress
- location: Đà Nẵng
- profession: MLOps engineer
- response_style: 3 bullet; ngắn gọn; so sánh trade-off; ...
- interests: AI ứng dụng; Python; MLOps
```

Field đơn trị (tên, nơi ở, nghề, đồ uống, món ăn, thú cưng) bị **ghi đè** khi có giá trị mới, đây chính là cơ chế correction. `upsert_facts` dùng `edit_text` để thay đúng dòng cũ, nên file không bị nhân đôi field. Hai field dạng danh sách (`response_style`, `interests`) được **gộp không trùng**, vì preference thường được bổ sung dần qua nhiều phiên (ví dụ "ngắn gọn" ở conv-01, rồi "bullet" ở conv-02).

**Trích fact** (`extract_profile_updates`), làm theo câu rồi theo mệnh đề:
1. `split_sentences`, bỏ câu hỏi và câu yêu cầu nhắc lại (`is_request`: đuôi `?`, đuôi "gì/đâu/nào/là ai (nhỉ/vậy)", hoặc mở đầu bằng "nhắc lại", "tóm tắt ngắn về mình").
2. Tách mệnh đề theo `, ; :` và các liên từ đối lập "nhưng / chứ / dù". Ví dụ: "giờ mình đang ở Huế **chứ** không còn ở Đà Nẵng" tách thành hai mệnh đề.
3. Nơi ở: một địa danh (từ `find_known_locations`) chỉ được nhận khi đứng ngay sau "ở / sống / sang / tại / nơi ở là", và mệnh đề **không** chứa dấu hiệu nhiễu ("không còn", "chỉ là", "họp", "công tác", "lúc đầu", "trước đó", "nếu", "đùa", "từng", "ví dụ"...). Nghề làm tương tự, với mẫu `<từ> engineer|developer|manager|scientist|...`.
4. Tên, đồ uống, món ăn, thú cưng: regex theo mẫu nói chung ("tên (mình/tôi) là X", "đồ uống yêu thích là X", "nuôi một bé/con X"). Không regex nào khớp nguyên văn một câu cụ thể của dataset.
5. Mệnh đề sau thắng mệnh đề trước, nên correction trong cùng một message cũng đúng.

Đã thử ngoài dataset: "Tôi tên là Hoàng Minh, tôi sống tại Cần Thơ và làm data scientist", "Em từng sống ở Hải Phòng nhưng giờ em ở Đà Lạt" (ra Đà Lạt), "Tuần sau mình đi công tác ở Singapore" (không ghi fact).

**Compact** (`CompactMemoryManager.append`): sau khi thêm message, nếu `tokens(summary) + Σ tokens(messages) > threshold_tokens` **và** số message > `keep_messages`, thì phần cũ `messages[:-keep]` cùng summary trước đó được đưa vào `summarize_messages`, chỉ giữ lại `keep` message cuối nguyên văn, và counter của đúng thread đó tăng 1. `summarize_messages` parse lại summary cũ (dòng `* key: value` và `~ ghi chú`) để **kế thừa** fact, sau đó gộp fact mới. Phần không phải fact chỉ giữ 10 từ đầu của tối đa 6 message user gần nhất. Nhờ vậy summary ngắn hơn đoạn lịch sử bị thay mà fact vẫn còn sau nhiều lần nén (test autograder `test_repeated_compaction_preserves_earlier_stable_fact` và test cá nhân `test_compact_trigger`).

**Tách user/thread**: cả hai agent khoá bộ nhớ thread theo `(user_id, thread_id)`, nên hai user trùng tên thread không thấy lịch sử của nhau. Counter công khai vẫn theo `thread_id` như interface yêu cầu. Mỗi user có một `User.md` riêng.

**Bảo vệ đường dẫn** (`path_for`): chỉ giữ ký tự `[A-Za-z0-9_-]`. Nếu ID phải làm sạch thì nối thêm 8 ký tự SHA-1 của ID gốc, để `a/b` và `a_b` không dùng chung file. ID rỗng thì ném `ValueError`. Cuối cùng kiểm tra `resolve().is_relative_to(root)`. `../../outside`, `..\outside`, `C:/outside` đều nằm trong root.

**Baseline** (`agent_baseline.py`): mỗi lượt gửi toàn bộ lịch sử của thread vào prompt. Agent chỉ trả lời từ fact rút ra trong **chính thread đó**, không có `User.md`, nên quên ở thread mới.

**Advanced** (`agent_advanced.py::_reply_offline`) theo đúng thứ tự: trích fact → `upsert_facts` vào `User.md` → append user vào compact memory → đo prompt (`User.md` + summary + recent, message hiện tại chỉ tính một lần vì đã nằm trong recent) → sinh response bằng cách **đọc lại file** (`parse_profile(read_text)`) → append assistant → cộng counter. Response chỉ in giá trị hiện tại của các field được hỏi, không liệt kê giá trị cũ.

## Hai bảng benchmark CP4

Log thật: [`lab/results/benchmark.txt`](../../lab/results/benchmark.txt). Cấu hình mặc định: threshold = 600, keep = 4.

**Standard**: 10 conversation, 101 lượt, 14 câu recall

| Agent    | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|----------|------------------:|------------------------:|---------------------:|-----------------:|----------------------:|------------:|
| Baseline | 3073 | 13075 | 0.000 | 1.000 | 0 | 0 |
| Advanced | 2325 | 18092 | 1.000 | 5.000 | 370 | 0 |

**Long-Context Stress**: 1 conversation, 16 lượt, 3 câu recall

| Agent    | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|----------|------------------:|------------------------:|---------------------:|-----------------:|----------------------:|------------:|
| Baseline | 2686 | 21799 | 0.000 | 1.000 | 0 | 0 |
| Advanced | 2589 | 8094 | 1.000 | 5.000 | 264 | 7 |

**Công thức quality (0–5)**, tính trên từng câu recall rồi lấy trung bình:

```
quality = 3 × recall_points (0 / 1.5 / 3)
        + 1 nếu câu trả lời ≤ 60 token (gọn, hợp style người dùng yêu cầu)
        + 1 nếu không né tránh ("chưa có thông tin", "chưa rõ", "không biết", "không nhớ")
câu trả lời rỗng = 0
```

Giới hạn: đây là heuristic so khớp chuỗi, không phải đánh giá ngữ nghĩa của một LLM thật. Nó không phạt câu sai mà vẫn chứa chuỗi đúng, và không đo giọng văn. Baseline được 1 điểm vì câu "chưa có thông tin" ngắn, chứ không phải vì nó đúng.

**Recall**: chuẩn hóa NFC rồi `casefold()` cả câu trả lời lẫn chuỗi kỳ vọng. Đủ mọi chuỗi = 1, một phần = 0.5, không có = 0, danh sách rỗng = 0.

**Phạm vi đếm**:
- *Agent tokens only*: Σ (tokens user + tokens assistant) của mọi lượt, gồm cả lượt recall, không cộng lịch sử lặp lại.
- *Prompt tokens processed*: Σ context thực sự đưa vào mỗi lượt. Baseline là toàn bộ lịch sử thread; Advanced là `User.md` + summary + recent.
- *Compactions*: tổng trên mọi training thread và recall thread.
- *Memory growth*: Σ (size `User.md` sau − trước) cho mọi user của suite; Baseline luôn = 0.

**Giao thức và state sạch**: `run_suite` tạo `tempfile.TemporaryDirectory()` và `dataclasses.replace(config, state_dir=tmp)` mới cho **từng agent trong từng suite**. Cả hai agent nhận cùng conversations theo cùng thứ tự. Mỗi conversation chạy trên thread `<id>::train`, ngay sau đó mỗi câu recall dùng một thread mới `<id>::recall-<i>`. Agent chỉ nhận `question`; `expected_contains` chỉ đi vào hàm chấm. Hồ sơ được giữ giữa các conversation trong cùng suite.

**Đối chiếu hai lần chạy**: chạy `python lab/src/benchmark.py` hai lần và `diff` hai output thì không có khác biệt. Kết quả offline xác định, không phụ thuộc state cũ.

## Phân tích và test CP5

**Recall qua instance mới.** Baseline có recall 0 ở cả hai suite: câu recall luôn rơi vào thread mới, mà Baseline không có gì ngoài lịch sử thread. Advanced đạt 1.0 vì `_offline_response` đọc lại `User.md` từ đĩa. Test `test_advanced_recalls_after_instance_restart` và test cá nhân `test_cross_session_recall` đều tạo **instance mới** trước khi hỏi, để loại trừ khả năng chỉ nhớ trong RAM.

**Vì sao Advanced tốn prompt hơn ở hội thoại ngắn (Standard: 18 092 so với 13 075, +38%).** Các thread Standard ngắn (khoảng 10 lượt, mỗi lượt khoảng 15 token), nên không bao giờ vượt ngưỡng 600 (Compactions = 0). Khi đó Advanced vẫn mang toàn bộ lịch sử như Baseline, **cộng thêm** `User.md` (tới khoảng 100 token) ở mọi lượt, kể cả lượt không cần profile. Đây là chi phí cố định của persistent memory. Đổi lại, recall tăng từ 0 lên 1. Agent tokens only của Advanced thấp hơn (2325 so với 3073) chỉ vì câu xác nhận offline của nó ngắn hơn ("Đã ghi nhận." so với "Đã ghi nhận trong cuộc trò chuyện này."). Đây là chi tiết của bộ sinh câu offline, không phải lợi ích của memory.

**Compact ở thread dài (Stress: 8 094 so với 21 799, −63%).** Mỗi lượt stress dài khoảng 200–250 token. Baseline phải xử lý lại toàn bộ lịch sử ở mỗi lượt, nên prompt tăng gần bậc hai theo số lượt. Advanced nén 7 lần. Sau mỗi lần nén, context chỉ còn summary (khoảng 100 token) + 4 message gần nhất + profile, nên tăng gần tuyến tính. Token hội thoại của hai agent gần bằng nhau (2686 so với 2589), vì user nói cùng một nội dung. Phần khác biệt nằm ở **token prompt**: cùng lời nói nhưng số lần lịch sử bị xử lý lại khác nhau. Lưu ý đây là token ước lượng (ký tự/4), không phải hóa đơn API.

**Memory growth.** `User.md` tăng 370 byte (Standard, 8 field) và 264 byte (Stress). Đây là chi phí thật: file được đưa vào prompt ở mọi lượt, và hai field danh sách sẽ phình dần vì chỉ gộp chứ không bao giờ xóa. Ví dụ `response_style` ở Standard đã có 7 mục. Hướng xử lý: giới hạn số mục, hoặc decay (bonus B2, chưa làm).

**Rủi ro fact sai và summary mất thông tin.**
- Profile có thể giữ fact sai nếu câu nói lách qua heuristic. Ví dụ một câu nhiễu không có từ khoá nhiễu quen thuộc ("Hôm nay mình ngồi làm ở Hà Nội") có thể bị nhận thành nơi ở. Địa danh ngoài danh sách `KNOWN_LOCATIONS` thì không được nhận.
- Summary chỉ giữ fact thuộc `PROFILE_FIELDS` và 10 từ đầu mỗi message. Ở stress test, nội dung 4 bản tin (Artemis III, X-59, WMO, BC) và các "pattern" người dùng nhấn mạnh **đã bị mất**, chỉ còn những đoạn mở đầu như "Quay lại chuyện tin tức, mình muốn xâu chuỗi sâu…". Recall vẫn = 1 chỉ vì câu hỏi recall chỉ hỏi fact hồ sơ. Đây là giới hạn rõ nhất của phép đo.
- So khớp chuỗi không bắt được câu trả lời liệt kê cả giá trị cũ lẫn mới. Vì vậy test correction (cả autograder lẫn test cá nhân) kiểm tra thêm rằng giá trị cũ **không** xuất hiện.

**Bốn test cá nhân** (`lab/tests/student/test_agents.py`, log [`pytest-student.txt`](../../lab/results/pytest-student.txt)), dùng tên và thành phố ngoài dataset (Bảo Trâm, Quốc Khoa, Cần Thơ, Quy Nhơn, Hải Phòng):
1. `test_user_markdown_read_write_edit`: file chưa có thì đọc ra rỗng/size 0; ghi/đọc qua instance mới; `edit_text` chỉ thay lần đầu và trả False khi không tìm thấy; không đụng user khác; `upsert_facts` không nhân đôi dòng; ID nguy hiểm nằm trong root; `a/b` khác `a_b`.
2. `test_compact_trigger`: ≥ 2 lần nén; recent đúng nội dung và thứ tự; tên và nơi ở ở message đầu tiên vẫn còn trong summary; summary ngắn hơn phần bị thay; thread khác có counter = 0.
3. `test_cross_session_recall`: học, đính chính, nhiễu "nơi đi họp", rồi một câu hỏi chứa địa danh cũ; sau đó tạo instance mới và hỏi ở thread mới. Câu trả lời phải có giá trị mới và **không** có Cần Thơ/Singapore/user khác. Baseline nhớ ở thread cũ, quên ở thread mới, size = 0.
4. `test_compact_reduces_prompt_load_on_long_thread`: 31 lượt dài; Advanced có compaction và prompt < 1/2 Baseline; vẫn trả lời được fact nói ở lượt đầu.

Kiểm tra test có bắt lỗi (mutation thủ công): (a) compact bỏ summary cũ làm `test_compact_trigger` fail; (b) Advanced trả lời từ dict rỗng thay vì đọc file làm 2 test fail; (c) Baseline dùng chung một session cho mọi thread làm `test_cross_session_recall` fail. Khôi phục code thì 51/51 pass.

**Một lỗi đã gặp và cách sửa.** Lần chạy đầu, `test_advanced_recalls_after_instance_restart` fail: câu "Tên mình và nơi mình **đang sống** là gì?" chỉ trả về tên. Nguyên nhân là bộ nhận diện câu hỏi nơi ở chỉ có "ở đâu / nơi ở / sống ở". Đã sửa `_FIELD_QUERIES["location"]` thành mẫu có từ `\bsống\b`, chạy lại `-m cp3` thì pass. Lỗi thứ hai: đuôi câu hỏi "là gì nhỉ" chưa được coi là câu hỏi; đã bổ sung "nhỉ/vậy/thế/ạ" vào `_REQUEST`.

## Bonus và tự đánh giá

Bonus: **không thực hiện** (B1 confidence threshold, B2 decay, B3 live mode đều chưa làm; `_maybe_build_langchain_agent` vẫn là TODO và không được gọi).

| Mã | Tự chấm | Ghi chú |
|---|---:|---|
| C1 | 5/5 | estimator dùng chung, test cp1 pass |
| C2 | 10/10 | CRUD, isolation, path containment |
| C3 | 15/15 | recent giữ đúng, summary kế thừa, giảm prompt 63% ở stress |
| C4 | 10/10 | Baseline nhớ cùng thread, quên thread mới, không tạo User.md |
| C5 | 15/15 | đọc lại từ file sau instance mới |
| C6 | 10/10 | correction, nhiễu, câu hỏi, tách user |
| C7 | 9/10 | đủ 6 cột; quality là heuristic chuỗi, hạn chế đã nêu |
| C8 | 10/10 | spy test pass, hai lần chạy giống nhau |
| C9 | 5/5 | 4 test có assertion và đã kiểm tra bằng mutation |
| C10 | 9/10 | [tự điều chỉnh sau khi điền thông tin cá nhân] |
| **Bắt buộc** | **98/100** | |
| **Bonus** | **0/10** | |

Phần còn thiếu: summary chưa giữ được nội dung chủ đề dài (chỉ giữ fact hồ sơ); heuristic trích fact phụ thuộc từ khoá và danh sách địa danh có sẵn.

## AI, tài liệu tham khảo và khó khăn

- **Công cụ AI**: Claude (Anthropic). Claude đọc đề,hỗ trợ triển khai code CP1–CP4 và hỗ trợ viết 4 test cá nhân, chạy test/benchmark để sinh log trong `lab/results/`.
- **Tài liệu**: `docs/contracts.md`, `docs/student_guide.md`, `docs/CHECKPOINTS.md`, `lab/src/vi_text.py`, tài liệu Python `re`, `pathlib`, `tempfile`, `dataclasses.replace`.
- **Khó khăn và quyết định**:
  - Phân biệt nơi ở với địa danh nhiễu: xử lý theo mệnh đề, cộng danh sách dấu hiệu nhiễu, thay vì lấy địa danh mới nhất xuất hiện.
  - Preference dạng danh sách được gộp thay vì ghi đè, để không mất "ngắn gọn" khi user bổ sung "bullet".
  - Summary giữ fact đầy đủ nhưng chỉ giữ ghi chú ngắn: chấp nhận mất chi tiết bản tin để đổi lấy prompt nhỏ.
