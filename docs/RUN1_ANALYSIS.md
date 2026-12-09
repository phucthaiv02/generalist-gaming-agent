# Phân tích lần chạy 1 (Kaggle, Version 3, 4 game mẫu × 10 phút)

Nguồn: `runs_1.zip` (trace của 4 game) và `local_eval.json`. Trong `local_eval.json`, `score` của cả 4 game là `null`:
harness `gga` chạy cục bộ không đọc điểm ("Local runs report no score"; bộ đọc điểm chỉ có trong container chấm của
Kaggle). Bản cũ của `local_eval.py` ghi nhầm `null` thành `0.0`; giờ nó báo `n/a` và lưu kèm số coach đọc được trên
màn hình (`coach_score_readings`). Điểm trong bảng dưới là số coach đọc, không phải điểm chính thức. Muốn có điểm
thật thì phải Submit; điểm public là trung bình của 4 game mẫu và 12 game ẩn.

## Tổng quan

| Game (thứ tự chạy) | Thể loại | Ai chơi chủ yếu | Điểm coach đọc được (tốt nhất) | Ghi chú |
|---|---|---|---|---|
| 0: Cavebots | Strategy | controller (2110 lần gọi), actor 67 | sống sót 484 s trong một trận | controller bị viết lại 26 lần |
| 1: Asteroid Capitalist | Action | controller (2575 lần gọi) | $1130 | 2 controller bị từ chối (`type`, quá 3000 ký tự) |
| 2: Off Line | Racing | **chỉ actor** (357 lần trả lời) | 93 (giây trên đường) | **lỗi: 39 controller bị bỏ qua** |
| 3: Blarglike | Adventure (theo lượt) | controller (1390), actor 143 | 2 | **controller bấm R (restart) khoảng 550 lần** |

Độ trễ: actor p50 0,41–0,47 s, p90 < 1 s; coach p50 4–7,6 s, p90 khoảng 14 s. Mỗi `step()` mất 27–70 ms
(dưới mức 200 ms). Model chạy suốt, không có lỗi gọi LLM nào, và không có lỗi agent.

## Lỗi đã sửa

1. **Controller không có nhãn `CODE:` bị bỏ qua.** Ở Off Line, coach viết controller dưới dạng khối ```` ```python ````
   ngay sau `ACT:` mà không có dòng `CODE:`. Harness chỉ đọc code sau `CODE:`, nên cả 39 controller bị bỏ qua.
   Game được chơi bằng actor phản ứng khoảng 1,7 s một lần, trong khi coach vẫn tin controller đang chạy.
   Giờ harness nhận khối `def control` ở bất kỳ đâu trong câu trả lời.
2. **Phím restart bị bấm liên tục.** Ở Blarglike, bộ phát hiện "chết" của controller nhầm dòng chữ "Oof!" thành
   màn hình kết thúc, rồi bấm R khoảng 550 lần, làm mất tiến độ nhiều lần. Giờ harness đọc từ brief những phím
   được mô tả là restart/reset (phân tích chữ chung, không gắn với game nào). Controller và actor chỉ được gửi phím
   đó tối đa một lần mỗi 20 s; coach thì không bị giới hạn. Coach được báo khi phím bị chặn.
3. **Sandbox quá chặt.** `type()` bị cấm và giới hạn 3000 ký tự làm 3 controller bị từ chối. Giờ cho phép `type`
   và nâng giới hạn lên 6000 ký tự.

## Quan sát để cải thiện tiếp

* Coach viết lại controller gần như mỗi lần trả lời (26–28 lần mỗi game), và mỗi lần như vậy `s.mem` bị reset.
  Nên khuyến khích `CODE: keep` khi controller đang chạy tốt, hoặc giữ `s.mem` khi code mới chỉ là bản sửa.
* Ở game theo lượt (Blarglike), coach chuyển qua lại giữa `turns` và `live`, rồi dùng controller để đi trong mê
  cung. 58% lệnh của controller không gây thay đổi nào trên màn hình.
* Khoảng 15 s đầu của game đầu tiên được dùng cho probe và lần gọi coach đầu tiên (gồm cả warm-up).
* Lessons mang sang game sau là các thói quen chung (thử ngay các thao tác chính, tự bấm Start khi gặp menu, kiểm
  tra bộ phát hiện trước khi tin nó), không có lesson nào gắn với một game cụ thể.
