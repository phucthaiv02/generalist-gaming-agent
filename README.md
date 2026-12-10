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
├── Màn hình đã biết: màn xuất hiện sau một lần đổi cảnh và đứng yên (menu, game over, qua màn)
│   được nhớ cùng input đã thoát khỏi nó; khi gặp lại, harness bấm lại ngay không chờ model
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
| `gga_harness/strategy.py` | Màn hình đã biết (`EscapeMemory`), các phiên bản controller và điểm đọc được khi mỗi bản chạy (`ControllerLibrary`), đọc số từ SCORE |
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

Log chi tiết được ghi vào `runs/<game>/` (xem mục **Logs** bên dưới).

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
4. Save & Run All. Ở lần chạy commit (không phải lúc chấm), với `LOCAL_EVAL = 'local'`, notebook dùng trực tiếp
   harness `gga` (không dùng server chấm của Kaggle) để chơi lần lượt 4 game mẫu bằng chính agent tổng quát.
   Mỗi game chơi trọn 10 phút, một instance Agent cho cả 4 game, mỗi quyết định tối đa 90 giây, và điểm lấy từ
   `game.get_score()`. Kết quả nằm trong `/kaggle/working/local_eval.json`, cùng báo cáo log và `runs.zip`.
   Lưu ý: harness cục bộ **không trả điểm** (`score` là `null`, báo là `n/a`). Số tham khảo duy nhất là điểm coach
   đọc trên màn hình (`coach_score_readings`); điểm thật chỉ có sau khi Submit.
   Lần chạy commit chờ model tối đa `LOCAL_WAIT_S` (45 phút); giới hạn khởi động 15 phút chỉ áp dụng lúc chấm.
5. Muốn nộp bài thì đặt `MAKE_SUBMITTABLE = True`, chạy lại, rồi Submit từ trình xem version. Lúc chấm, notebook
   luôn khởi động `GGAInferenceServer`.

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
| `GGA_CONTROLLER_ENABLED`, `GGA_PROBE_ENABLED`, `GGA_ACTOR_ENABLED`, `GGA_ESCAPE_ENABLED` | bật/tắt từng tầng (để ablation) |
| `GGA_COACH_LIVE_BUDGET` | số token suy nghĩ của coach khi controller đang chơi (Kaggle: 800, 0 = như thường) |
| `GGA_CTL_REVERT`, `GGA_CTL_REVERT_S` | controller mới hỏng ngay (< 15 s) thì quay về bản có điểm đọc cao nhất |
| `GGA_LOG_DIR`, `GGA_LOG_IMAGES`, `GGA_LOG_FRAME_EVERY_S`, `GGA_LOG_STEPS`, `GGA_VERBOSE` | log (xem mục 4) |

## 4. Logs để phân tích lại

Đặt `GGA_LOG_DIR=<thư mục>` (script local và smoke test trên Kaggle tự đặt sẵn). Mỗi lần chạy sinh ra:

```
<thư mục>/
  run.json                 cấu hình (đã che API key), phiên bản, thời điểm
  run_summary.json         một dòng tổng kết cho mỗi game, ghi lại sau mỗi game
  game_00/
    trace.jsonl            mọi bản ghi của game, mỗi dòng là một JSON
    summary.json           tổng kết game
    images/                ảnh đúng như đã gửi cho coach (và cho actor nếu GGA_LOG_IMAGES=all), cộng frame gốc mỗi 2 s
```

Bản ghi nào cũng có `kind`, `t` (giây game), `wall` (giây thực từ đầu game) và `seq` (thứ tự).

| `kind` | Nội dung |
|---|---|
| `game_start` | brief, controls, kích thước viewport, các tool, model đang dùng, lessons mang từ game trước |
| `step` | mỗi điểm quyết định (200 ms): độ thay đổi màn hình, vùng crop, mode được chọn, tool gửi đi, thời gian tính toán, độ trễ ước lượng, actor/coach có đang bận không |
| `input` | chương trình input đã gửi: id, nguồn (`probe`/`actor`/`coach`/`ctl`/`unstick`), dòng lệnh, tool, số bước, thời gian commit |
| `input_result` | hiệu ứng của input đó sau khi chạy xong: change, active, bị từ chối, đổi cảnh, thời gian chạy |
| `llm` | mỗi lần gọi model: vai trò, model, độ trễ, token, finish reason, **toàn bộ prompt**, file ảnh, **toàn bộ phản hồi và reasoning**, lỗi, phản hồi có được dùng không (hay bị bỏ vì cũ hoặc đã sang game khác) |
| `coach_apply` | các trường coach trả về và harness đã làm gì với chúng (ghi chú cho actor, MODE, controller, query) |
| `controller` | start / stop / reject / resume kèm mã nguồn và lý do; mỗi lần gọi controller (lệnh trả về, ms, lỗi, số đối tượng tìm thấy) |
| `query` | biểu thức QUERY và kết quả |
| `frame` | frame gốc được lấy mẫu (file trong `images/`) |
| `event` | đổi cảnh, trim hội thoại, unstick, lỗi model, lỗi agent kèm traceback |
| `game_end` | toàn bộ số liệu của game (giống `summary.json`) |

Đọc lại:

```bash
python -m gga_harness.report runs/off_line              # tổng kết mỗi game
python -m gga_harness.report runs/off_line --timeline 0 # dòng thời gian: input, hiệu ứng, coach, controller, query
python -m gga_harness.report runs/off_line --llm 0 --role coach   # mọi prompt và phản hồi của coach
```

Hoặc đưa vào pandas: `pd.DataFrame(gga_harness.report.load("runs/.../trace.jsonl"))`.
Đặt `GGA_VERBOSE=1` để in thêm log dễ đọc ra console (game bắt đầu/kết thúc, mỗi lời coach, controller, lỗi).
Trên Kaggle, lần chạy commit đóng gói toàn bộ log thành `/kaggle/working/runs.zip` (tải ở tab Output).
Trong lần chạy chấm điểm (rerun), log bị tắt vì không ai xem được output của lần đó.

### Điểm ước lượng khi chạy local

`gga.game` local không trả điểm (reader bị giữ lại), nên `local_eval` tính thêm `proxy_score`: số lớn nhất coach
đọc được trên màn hình, chuẩn hoá bằng `reference`/`floor` trong `games.json` (cùng công thức của cuộc thi).
Đây chỉ là ước lượng (coach có thể đọc sai hoặc đọc nhầm con số khác). `evaluate(..., repeats=N)` (notebook:
`LOCAL_REPEATS`) chơi mỗi game N lần với seed khác nhau vì một lần chạy rất nhiễu.

`games.json` chỉ dùng để **đo**; agent không bao giờ đọc nó. 4 game mẫu là để kiểm tra vòng lặp chung có
chạy đúng không, không phải mục tiêu để tối ưu: mọi thay đổi trong harness phải là cơ chế chung, không dựa vào
tên, luật hay hình ảnh của một game cụ thể.

## 5. Kiểm thử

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
