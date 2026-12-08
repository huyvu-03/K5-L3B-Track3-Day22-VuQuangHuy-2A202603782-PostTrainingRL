# Báo cáo Day 22

| Mục | Nội dung (kèm tệp, step hoặc ID làm nguồn) |
|---|---|
| 1 · Môi trường: link fork, commit, GPU (hoặc chỉ CPU), phiên bản Python và TRL | _(điền)_ |
| 2 · Dữ liệu và calibration (240 ID, dự đoán zero-std) | Seed 22. Dev có 160 bài (40 bài mỗi họ trong 4 họ train/dev). Held-out có 200 bài thuộc hai họ riêng: `two_channels` và `two_sites` (100 bài mỗi họ). Loại trùng trên cả ba split theo ID, SHA-256 của prompt và fingerprint biểu thức. Mỗi tập train có 240 bài. DAPO chọn 60 bài mỗi họ theo vòng luân phiên, giới hạn 1 ≤ c ≤ 7 và ưu tiên c gần 4, với c là số lần đúng trên 8 mẫu của base. Với G = 8, trung bình xác suất p⁸ + (1 − p)⁸ trên 240 bài mỗi tập là **42,27% cho GRPO** và **2,77% cho DAPO**, với p = c/8. Đây là dự đoán theo giả định các lượt lấy mẫu độc lập. Nguồn: `results/data/manifest.json`, `results/calibration.json` (gồm 240 ID DAPO) và `data/base_passrate.jsonl`. |
| 3 · Trace và 4 metric train của mỗi profile; so `frac_reward_zero_std` với dự đoán; giải thích rollout reuse | _(điền)_ |
| 4 · Dev và threshold đã chọn; bảng ba checkpoint (base, GRPO, DAPO); CI; quyết định; một lỗi cụ thể theo ID; giới hạn của CI; giới hạn khi hai model khác nhau nhiều thứ cùng lúc | _(điền)_ |
| 5 · FPR, score inflation, exploit mới, cách vá (mô tả ở đây, không sửa `rlvr/verifiers.py` sau khi lock protocol), và ví dụ câu trả lời đúng vẫn được chấm đúng | **CP2:** Trong 8 ca âm được chọn cho bộ test hồi quy, verifier yếu chấp nhận 8/8, C1 chấp nhận 0/8. Ví dụ với đáp án `12`, verifier yếu nhận nhầm số trong `Mã phiếu: 12`, còn C1 chấp nhận dòng `Đáp số: 12` khi completion không bị cắt. Nguồn: `student_tests/test_reward_regression.py` và `tests/test_cp2_verifiers.py`. FPR và score inflation trên held-out: CHƯA ĐO vì chưa có completion GPU. Exploit mới và cách vá sẽ bổ sung ở CP5. |
| 6 · Bonus (S1–S4) đã làm, hoặc ghi không làm | _(điền)_ |

Nếu chưa có run GPU, ghi `CHƯA ĐO` ở các mục cần số liệu và nêu lý do. Với mỗi kết quả định lượng, chỉ rõ nguồn, đơn vị và mẫu số.
