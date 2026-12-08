# Báo cáo Day 22

| Mục | Nội dung (kèm tệp, step hoặc ID làm nguồn) |
|---|---|
| 1 · Môi trường: link fork, commit, GPU (hoặc chỉ CPU), phiên bản Python và TRL | [Fork](https://github.com/huyvu-03/K5-L3B-Track3-Day22-VuQuangHuy-2A202603782-PostTrainingRL), HEAD khi ghi báo cáo CP3 là `7165b83`, cùng các thay đổi CP3 trong cây làm việc. Windows, RTX 5060 Laptop GPU, BF16, Python 3.12.10, TRL 1.19.0, PyTorch 2.14.1+cu130. Nguồn: `results/own/manifest.json`. |
| 2 · Dữ liệu và calibration (240 ID, dự đoán zero-std) | Seed 22. Dev có 160 bài (40 bài mỗi họ trong 4 họ train/dev). Held-out có 200 bài thuộc hai họ riêng: `two_channels` và `two_sites` (100 bài mỗi họ). Loại trùng trên cả ba split theo ID, SHA-256 của prompt và fingerprint biểu thức. Mỗi tập train có 240 bài. DAPO chọn 60 bài mỗi họ theo vòng luân phiên, giới hạn 1 ≤ c ≤ 7 và ưu tiên c gần 4, với c là số lần đúng trên 8 mẫu của base. Với G = 8, trung bình xác suất p⁸ + (1 − p)⁸ trên 240 bài mỗi tập là **42,27% cho GRPO** và **2,77% cho DAPO**, với p = c/8. Đây là dự đoán theo giả định các lượt lấy mẫu độc lập. Nguồn: `results/data/manifest.json`, `results/calibration.json` (gồm 240 ID DAPO) và `data/base_passrate.jsonl`. |
| 3 · Trace và 4 metric train của mỗi profile; so `frac_reward_zero_std` với dự đoán; giải thích rollout reuse | Cả hai profile hoàn tất 60 bước, seed 22. GRPO dùng micro-batch 8 × 4 lượt tích lũy, mất 37 phút 12 giây. DAPO dùng 4 × 8 sau lỗi CUDA OOM ở backward với cấu hình mặc định, mất 51 phút 47 giây cho lần chạy hoàn tất. Cả hai dùng batch hiệu dụng 32 và G = 8. Nguồn cấu hình và thời gian: `results/own/manifest.json`. Số liệu từng bước và đối chiếu trace ở bên dưới. |
| 4 · Dev và threshold đã chọn; bảng ba checkpoint (base, GRPO, DAPO); CI; quyết định; một lỗi cụ thể theo ID; giới hạn của CI; giới hạn khi hai model khác nhau nhiều thứ cùng lúc | _(điền)_ |
| 5 · FPR, score inflation, exploit mới, cách vá (mô tả ở đây, không sửa `rlvr/verifiers.py` sau khi lock protocol), và ví dụ câu trả lời đúng vẫn được chấm đúng | **CP2:** Trong 8 ca âm được chọn cho bộ test hồi quy, verifier yếu chấp nhận 8/8, C1 chấp nhận 0/8. Ví dụ với đáp án `12`, verifier yếu nhận nhầm số trong `Mã phiếu: 12`, còn C1 chấp nhận dòng `Đáp số: 12` khi completion không bị cắt. Nguồn: `student_tests/test_reward_regression.py` và `tests/test_cp2_verifiers.py`. FPR và score inflation trên held-out: CHƯA ĐO vì chưa sinh completion held-out. Exploit mới và cách vá sẽ bổ sung ở CP5. |
| 6 · Bonus (S1–S4) đã làm, hoặc ghi không làm | _(điền)_ |

Nếu chưa có run GPU, ghi `CHƯA ĐO` ở các mục cần số liệu và nêu lý do. Với mỗi kết quả định lượng, chỉ rõ nguồn, đơn vị và mẫu số.

### Số liệu huấn luyện CP3

Nguồn: `results/own/grpo_log.jsonl` và `results/own/dapo_log.jsonl`, theo cột `step`. Zero-std tính theo nhóm rollout, tỷ lệ cắt tính theo completion và tỷ lệ clip tính theo token theo log trainer. Entropy là trung bình entropy token.

| Profile | Bước | Zero-std (`frac_reward_zero_std`) | Completion bị cắt (`completions/clipped_ratio`) | Entropy | Token bị clip (`clip_ratio/region_mean`) |
|---|---:|---:|---:|---:|---:|
| GRPO | 1 | 50,00% | 0% | 0,07483 | 0% |
| GRPO | 2 | 50,00% | 0% | 0,07050 | 0,864% |
| GRPO | 59 | 75,00% | 0% | 0,03337 | 0% |
| DAPO | 1 | 12,50% | 0% | 0,15358 | 0% |
| DAPO | 2 | 12,50% | 0% | 0,15256 | 0,682% |
| DAPO | 59 | 91,67% | 0% | 0,00908 | 0% |

- Calibration dự đoán zero-std của base là 42,27% cho tập GRPO và 2,77% cho tập DAPO. Log bước 1 lần lượt là 50,00% và 12,50%, rồi tăng đến 75,00% và 91,67% ở bước 59. Dự đoán dùng xác suất đúng của base và giả định lấy mẫu độc lập. Log dùng reward của policy đang được cập nhật trên các nhóm thực tế. DAPO bước 59 sinh 12 nhóm qua 3 vòng và chỉ giữ được 1 nhóm có tín hiệu cho 4 vị trí (`ds/signal_rate` = 25%).
- Với `num_iterations=2`, bước 2 dùng lại rollout của bước 1. Sau lượt cập nhật đầu tiên, tỷ số xác suất token của policy hiện tại so với policy tạo rollout có thể rời 1. Cả hai profile ghi nhận tỷ lệ clip dương ở bước 2.
- Từ bước 1 đến 59, correctness trung bình của GRPO tăng từ 0,65625 lên 0,96875 và của DAPO từ 0,50000 lên 0,96875. Ở hai bước này, reward định dạng trung bình là 0,1 cho cả hai profile, còn phạt độ dài trung bình của DAPO là 0. Vì vậy phần tăng reward trung bình giữa hai bước đến từ correctness trên rollout huấn luyện.
- `results/trace.json` chấm lại reward và advantage của 8 mẫu mỗi nhóm ở bước 9. Với GRPO, `pack_damage-0133` có reward khác nhau và `pack_damage-0116` đồng điểm. Với DAPO, hai ID tương ứng là `restock-0205` và `restock-0200`. `python run.py check CP3 --with-own` đối chiếu trace lưu với kết quả tính lại và đạt 13 test CPU.
