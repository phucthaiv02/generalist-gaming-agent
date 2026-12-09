# Generalist Gaming Agent: harness chuyển giao từ ARC-AGI-3 (không training)

Harness cho cuộc thi Kaggle [Generalist Gaming Agent](https://www.kaggle.com/competitions/generalist-gaming-agent)
(32 game trình duyệt thời gian thực, 10 phút mỗi game). Thiết kế lấy từ các lời giải ARC-AGI-3 của
ARC Prize 2026 và đổi lại cho game thời gian thực. Chi tiết nghiên cứu nằm trong [`docs/RESEARCH.md`](docs/RESEARCH.md).

Nguyên tắc:

* **Không training**: không fine-tune, RL hay distillation. Chỉ có prompt, công cụ, bộ nhớ và code do
  model tự viết trong lúc chơi.
* **Không solver viết sẵn**: không có code riêng cho game nào và không định tuyến theo `game_id`. 4 game
  mẫu được chơi y như 28 game ẩn, nên dùng chúng để thử harness không làm sai lệch kết quả.
* Một harness, hai backend: **OpenAI API** (phát triển, thử nghiệm) và **model local trên Kaggle**
  (Qwen3.8-Flash-Next trên RTX Pro 6000, để nộp bài).

## Kiến trúc

```
step() mỗi 200 ms, không bao giờ chờ model
├── Perception: crop vùng game, đo thay đổi, gán hiệu ứng cho đúng lệnh, tracker tìm "player"
├── Memory (PRO-LONG): log đầy đủ mọi input và hiệu ứng, journal ghi chú, lessons giữa các game
├── Tầng nhanh, theo thứ tự ưu tiên
│   1. controller `control(s)` do coach viết (chạy 5 Hz, sandbox, chạy thử trước khi bật)
│   2. MODE turns: chỉ chạy ACT của coach rồi chờ màn hình ổn định
│   3. commit: để phần có hẹn giờ của chương trình đang chạy chạy hết
│   4. probe đầu game: thử từng phím trong brief để coach biết mỗi phím làm gì
│   5. unstick chung khi màn hình đứng yên (menu, game over)
│   6. actor LLM: 1 ảnh → 1 dòng lệnh (chạy nền; trong lúc chờ, phím đang giữ vẫn chạy)
└── Tầng chậm: coach LLM chạy nền, hội thoại stateful (tái dùng prefix cache)
    → SCREEN / SCORE / LEARNED / PLAN / MODE / ACT / CODE / QUERY / LESSON
```

| Thư mục / file | Nội dung |
|---|---|
| `gga_harness/agent.py` | `HarnessAgent`: vòng lặp chính, ưu tiên các tầng, coach và actor chạy nền |
| `gga_harness/commands.py` | Ngôn ngữ lệnh gọn (`hold ArrowRight 500; tap Space`) và bộ biên dịch sang tool GGA (`sequence`, `click`, ...) |
| `gga_harness/controller.py` | Controller do model viết: API `s.find / s.moving / s.me / s.lead ...` |
| `gga_harness/memory.py` | Programmatic memory và `QUERY:` để truy vấn log bằng Python |
| `gga_harness/perception.py` | Crop, ảnh CHANGES, palette/blob dạng chữ, tracker |
| `gga_harness/sandbox.py` | Sandbox cho code của model (AST check, giới hạn số dòng) |
| `gga_harness/llm.py` | Client OpenAI-compatible chỉ dùng stdlib (chạy offline trên Kaggle) |
| `gga_harness/serving/flashnext.py` | Khởi động Qwen3.8-Flash-Next + MTP drafter trên SGLang (Pennyroyal) cho Kaggle |
| `agent.py` | Entry point cho `gga.game` và Kaggle |
| `notebooks/gga-harness-submission.ipynb` | Notebook nộp bài, tự chứa (sinh từ `scripts/build_kaggle_notebook.py`) |
| `tests/` | Môi trường giả lập thời gian thực, server LLM giả và các test |

## 1. Chạy với OpenAI API

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=sk-...
export GGA_PRESET=openai
# Tuỳ chọn: chọn model (mặc định actor = gpt-5.4-mini, coach = gpt-5.4)
export GGA_ACTOR_MODEL=gpt-5.4-mini
export GGA_COACH_MODEL=gpt-5.4
```

Thử nhanh trên game giả lập (không cần dataset):

```bash
python scripts/play_mock.py --seconds 60
python scripts/play_mock.py --mock          # không cần key, dùng model giả
```

Chơi game mẫu của cuộc thi bằng harness chính thức (tải data cuộc thi trước):

```bash
pip install playwright==1.60.0 && playwright install chromium
GGA_DATA=/path/to/generalist-gaming-agent scripts/run_gga_local.sh off_line 2
```

Trace JSONL của từng game được ghi vào `runs/<game>/game_XX.jsonl`, gồm input, lời coach, query và sự kiện.

Với API, mỗi lần trả lời mất vài giây. Preset `openai` vì vậy giữ phím lâu hơn (`trail_hold_ms=3000`) và để
controller gánh phần phản xạ nhanh. Nên dùng model nhỏ, `reasoning_effort` thấp cho actor và model mạnh hơn cho coach.

## 2. Nộp lên Kaggle

1. Tạo notebook mới trong cuộc thi rồi import `notebooks/gga-harness-submission.ipynb`
   (File → Import Notebook).
2. **Add Input**:
   * Competition *Generalist Gaming Agent*
   * Dataset `dfranzen/pennyroyal-v253`
   * Model `dfranzen/intel-qwen3.8-flash-next-w4a16-autoround`
   * Model `dfranzen/albucino-qwen3-8-flash-next-drafter` (không bắt buộc, giải mã nhanh 2–3 lần)
   * Không bắt buộc: output của notebook `ozertuu/gga-sglang-cache-builder` (`sgl-intel-prebuilt.tar*`) để khởi động nhanh hơn
3. Accelerator **GPU RTX Pro 6000**, Internet **off**.
4. Save & Run All, sau đó Submit từ trình xem version.

Notebook cài và khởi động server ở chế độ nền. Ô cuối luôn gọi `GGAInferenceServer().run()` trước mốc
13,5 phút (giới hạn khởi động là 15 phút). Nếu model chưa sẵn sàng, agent chơi các probe chung cho tới khi model trả lời.

Sau khi sửa code trong `gga_harness/`, sinh lại notebook:

```bash
python scripts/build_kaggle_notebook.py
```

## 3. Cấu hình

Mọi trường trong `HarnessConfig` đều đặt được qua biến môi trường `GGA_<TÊN_TRƯỜNG>`. Riêng actor và coach
dùng tiền tố `GGA_ACTOR_<...>` và `GGA_COACH_<...>`. Ví dụ:

| Biến | Ý nghĩa |
|---|---|
| `GGA_PRESET` | `openai` hoặc `kaggle` |
| `GGA_ACTOR_MODEL`, `GGA_COACH_MODEL` | tên model |
| `GGA_ACTOR_REASONING_EFFORT`, `GGA_COACH_REASONING_EFFORT` | `minimal` / `low` / `medium` / `high` / `none` |
| `GGA_BASE_URL` / `OPENAI_BASE_URL` | endpoint OpenAI-compatible khác (vLLM, SGLang, proxy) |
| `GGA_COACH_EVERY_S` | chu kỳ gọi coach (giây game) |
| `GGA_TRAIL_HOLD_MS` | thời gian giữ phím cuối chương trình |
| `GGA_CONTROLLER_ENABLED`, `GGA_PROBE_ENABLED`, `GGA_ACTOR_ENABLED` | bật/tắt từng tầng (để ablation) |
| `GGA_LOG_DIR`, `GGA_VERBOSE` | ghi trace, in log |

## 4. Kiểm thử

```bash
python -m pytest -q tests
```

Test dùng một game giả lập thời gian thực (màn hình tiêu đề, rồi điều khiển ô vuông nhặt xu) và một server
OpenAI-compatible giả. Chúng chỉ kiểm tra phần plumbing: probe, coach, controller, query, actor, tham số OpenAI.
Test không đo điểm trên game thật.

## Trạng thái

* Đã kiểm: toàn bộ test offline. Notebook đã kiểm cú pháp, và `agent.py` của notebook đã chạy với server giả.
* **Chưa kiểm** (môi trường phát triển không có GPU, không vào được Kaggle hay OpenAI): một lần Save & Run All
  thật trên Kaggle và một lần chạy thật với OpenAI API. Nên chạy thử như vậy trước khi nộp.

## Ghi công

Thiết kế dựa trên các write-up công khai: Tufa Labs (Duck/Seal harness), NVIDIA NVARC3, Daniel Franzen,
xz, Grigoriy Zatravkin và cộng sự, PRO-LONG (Fox et al.), OPINE-World (Courtis et al.). Ngôn ngữ lệnh, cơ chế
coach/actor/controller và game-area crop kế thừa ý tưởng từ chuỗi notebook GGA công khai (nihilisticneuralnet,
lightningv08, kozykappa, kindasomethin, ozertuu; Apache-2.0). Stack serving là của dfranzen.
