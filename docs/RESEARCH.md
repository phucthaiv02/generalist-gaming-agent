# Chuyển giao harness ARC-AGI-3 sang Generalist Gaming Agent (GGA)

Tài liệu này tóm tắt những gì đọc được từ các write-up ARC-AGI-3 (ARC Prize 2026) và các notebook
public của GGA, rồi chỉ ra phần nào chuyển được sang GGA **mà không cần training** và **không viết
solver riêng cho game nào** (kể cả 4 game mẫu).

## 1. Nguồn đã đọc

| Nguồn | Điểm | Ý chính dùng được |
|---|---|---|
| ARC Prize 2026 Results & Analysis (Mike Knoop) | – | Năm 2026 là "năm của symbolic modeling": agent tự viết mô hình/ngôn ngữ nhỏ cho môi trường, học nằm ngoài trọng số |
| Tufa Labs, "General approaches now beat domain-specific tricks" (hạng 1 ARC-AGI-3, 72.56%) | Private 72.56 | Harness *descriptive, powerful, flexible*; REPL Python bền vững; world model **tùy chọn**; compaction + level reflection; RL không giúp với Qwen3.8-Flash-Next |
| NVIDIA (NVARC3, hạng 3, 59.30%) | Private 59.30 | Level notes + trim summary là thay đổi prompt duy nhất có lợi rõ; Python bền vững; force-act khi reasoning bị cắt; guard chống lặp code thất bại; phần còn lại là serving |
| Daniel Franzen, "Efficient Long Context for ARC-AGI-3" (Milestone 2) | 27.89 public | Ngữ cảnh dài là yếu tố mạnh nhất (64K → 128K: +18.7 điểm); giữ prefix cache; scheduler; animation/diff image; không fine-tune |
| xz, "The Price of a Faster Token" (hạng 4) | 57.97–58.59 | Không training; persistent session; in-level notes + refresh ở 200K token; level-up summary; chất lượng số học quan trọng hơn tốc độ |
| Zatravkin & co, "Let the model tell you where the compute goes" (hạng 5) | 54.55 | Model đọc **ghi chú, reasoning và tool output của chính nó** nhiều hơn ảnh; "Let me reconsider" khi kẹt; số tham khảo thực tế cho throughput |
| PRO-LONG (Fox et al., paper hạng 1) | +18 điểm | **Programmatic memory**: giữ log tương tác đầy đủ, có cấu trúc, cho agent viết code để truy vấn; ít token hơn 4–6 lần |
| OPINE-World (paper hạng 3) | – | World model dạng chương trình + giả thuyết tạm thời; khám phá ưu tiên chỗ mô hình sai |
| GGA Overview/Data (Kaggle) | – | 32 game, 10 thể loại, 10 phút/game, 20 fps, điểm quyết định mỗi 200 ms; JPEG + brief; 11 tool; `sequence` chạy trong lúc model nghĩ |
| Notebook public "GGA Agent 0.429+" (và chuỗi notebook nó kế thừa) | 0.429 public | Coach chậm + actor nhanh + controller Python 5 Hz do coach viết; game-area crop; program commit; gán hiệu ứng đúng lệnh; MODE live/turns. **Lưu ý:** 0.429 có solver viết tay cho 4 game mẫu; chính tác giả ghi rằng solver không giúp gì cho private LB |

## 2. Khác biệt cốt lõi giữa hai bài toán

| | ARC-AGI-3 | GGA |
|---|---|---|
| Thời gian | Theo lượt; game chờ model | Thời gian thực; game chạy trong lúc model nghĩ |
| Điểm | Hiệu quả action (bình phương) | Tiến độ của từng game so với người, cap 1 |
| Quan sát | Lưới 64×64, 16 màu | JPEG kích thước viewport, có frames trung gian |
| Song song | ~110 game cùng lúc → tối ưu throughput | 1 game tại một thời điểm → tối ưu **độ trễ** |
| Token | Miễn phí so với action | Mỗi giây suy nghĩ là một giây game trôi qua |

Hệ quả: những gì ARC-AGI-3 dồn vào serving (KV offload, 96–110 session, pruning expert) gần như
không còn giá trị. Phần giá trị là **thiết kế harness** và **quản lý bộ nhớ/ngữ cảnh**.
Một số liệu đo trong notebook 0.429 rất quan trọng: một người chơi scripted hoàn hảo cho
`off_line` đạt 0.825 khi trễ 0 s, 0.259 khi trễ 0.4 s, 0.118 khi trễ 1.25 s. Độ trễ ăn gần hết điểm.

## 3. Bảng chuyển giao (training-free)

| Thành phần ARC-AGI-3 | Bằng chứng | Phiên bản GGA trong repo này |
|---|---|---|
| Harness mô tả rõ nhiệm vụ, ưu tiên, mục tiêu hiệu quả (Tufa: −1.9 điểm nếu bỏ) | Tufa ablation | `prompts.py`: mô tả thời gian thực, cách tính điểm, chiến thuật theo thể loại, luật "level nào cũng thắng được" |
| REPL Python + công cụ mạnh, nhưng **không ép** dùng (Tufa: bắt buộc world model −3.5) | Tufa | Coach có thể (không bắt buộc) viết `control(s)` chạy 5 Hz và `QUERY` để truy vấn log |
| World model tự viết + dừng khi dự đoán sai | Tufa, OPINE-World | Controller tự dừng khi màn hình đứng yên, đổi cảnh, lỗi, hoặc không được gia hạn; coach thấy trace của controller và sửa |
| Programmatic memory (PRO-LONG) | +18 điểm | `memory.py`: log đầy đủ từng input/hiệu ứng/điểm; coach gửi `QUERY:` (biểu thức Python sandbox) để tìm lại lịch sử |
| Level notes, trim summary (NVIDIA), level-up summary (xz) | NVIDIA: gain rõ nhất | Journal (ghi chú coach có tuổi), tóm tắt khi trim hội thoại, bài học cuối game chuyển sang game sau |
| Ngữ cảnh dài + prefix cache (Franzen) | +18.7 điểm | Hội thoại coach stateful, chỉ append để server tái dùng prefix; trim theo khối lớn |
| Frame diff/animation mô tả bằng code (Tufa, Franzen) | nhỏ nhưng dương | Ảnh CHANGES, palette/blob bằng chữ, tracker tìm "player" bằng tương quan chuyển động–phím |
| Guard chống no-op/lặp (NVIDIA, Franzen) | giảm token phí | Nhớ input không làm gì trên từng màn, phát hiện lặp, cảnh báo actor |
| "Let me reconsider" / strategy audit khi kẹt | trung tính–dương | Khi điểm/scene đứng yên lâu: coach nhận lời nhắc liệt kê giả định và thử cái chưa kiểm |
| End-of-level reflection (Tufa) | trung tính | Cuối game (còn < 25 s) coach viết `LESSON` chung, không gắn game cụ thể |
| Không RL, không fine-tune | Tufa/NVIDIA: RL không giúp trên Flash-Next | Không có bước training nào; chỉ dùng model public |

## 4. Kiến trúc chọn cho GGA

```
step() mỗi 200 ms (không bao giờ chặn chờ LLM)
├── Perception: crop vùng game, đo thay đổi, gán hiệu ứng cho lệnh đã chạy, tracker đối tượng
├── Memory: log đầy đủ (PRO-LONG), journal, lessons
├── Tầng nhanh (ưu tiên theo thứ tự)
│   1. Controller Python do coach viết (5 Hz, sandbox, dry-run trước khi chạy)
│   2. MODE turns: chỉ chạy ACT của coach, chờ màn hình ổn định
│   3. Commit: để chương trình đang chạy chạy hết (≤ 1.5 s)
│   4. Actor LLM (1 ảnh, 1 dòng lệnh, chạy nền; trong lúc chờ thì hold vẫn chạy)
│   5. Probe khởi đầu / unstick chung (không theo game)
└── Tầng chậm: Coach LLM chạy nền, hội thoại stateful
    → SCREEN / SCORE / LEARNED / PLAN / MODE / ACT / CODE / QUERY / LESSON
```

## 5. Những gì cố ý không làm

* Không solver theo game, không định tuyến theo `game_id`/tiêu đề (4 game mẫu được chơi y hệt game ẩn).
  Như vậy điểm public phản ánh đúng năng lực trên game mới.
* Không fine-tune, RL, distillation hay drafter tự train. Trên Kaggle chỉ dùng checkpoint public
  (Qwen3.8-Flash-Next W4A16 AutoRound + MTP drafter albucino, qua stack Pennyroyal SGLang của dfranzen).
* Không tối ưu throughput đa session (không còn ý nghĩa khi chỉ có 1 game chạy).

## 6. Rủi ro và việc nên đo tiếp

* Độ trễ OpenAI API (1–5 s) lớn hơn nhiều so với model local (~0.3 s actor). Với API nên dùng model nhỏ
  cho actor, model mạnh hơn cho coach, và để controller gánh game hành động.
* Notebook Kaggle chưa chạy thử trên phần cứng thật trong phiên này: cần một lần Save & Run All để kiểm
  thời gian khởi động (< 15 phút) và bộ nhớ.
* Nên dựng bộ đánh giá cục bộ trên các game "jam" tự tìm (không phải 4 game mẫu) để đo thay đổi, vì
  public LB lệch ±0.01 giữa các lần chạy.
