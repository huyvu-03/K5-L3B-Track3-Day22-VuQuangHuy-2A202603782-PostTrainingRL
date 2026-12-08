# Báo cáo Day 22

| Mục | Nội dung (kèm tệp, step hoặc ID làm nguồn) |
|---|---|
| 1 · Môi trường: link fork, commit, GPU (hoặc chỉ CPU), phiên bản Python và TRL | [Fork](https://github.com/huyvu-03/K5-L3B-Track3-Day22-VuQuangHuy-2A202603782-PostTrainingRL), HEAD khi ghi báo cáo CP3 là `7165b83`, cùng các thay đổi CP3 trong cây làm việc. Windows, RTX 5060 Laptop GPU, BF16, Python 3.12.10, TRL 1.19.0, PyTorch 2.14.1+cu130. Nguồn: `results/own/manifest.json`. |
| 2 · Dữ liệu và calibration (240 ID, dự đoán zero-std) | Seed 22. Dev có 160 bài (40 bài mỗi họ trong 4 họ train/dev). Held-out có 200 bài thuộc hai họ riêng: `two_channels` và `two_sites` (100 bài mỗi họ). Loại trùng trên cả ba split theo ID, SHA-256 của prompt và fingerprint biểu thức. Mỗi tập train có 240 bài. DAPO chọn 60 bài mỗi họ theo vòng luân phiên, giới hạn 1 ≤ c ≤ 7 và ưu tiên c gần 4, với c là số lần đúng trên 8 mẫu của base. Với G = 8, trung bình xác suất p⁸ + (1 − p)⁸ trên 240 bài mỗi tập là **42,27% cho GRPO** và **2,77% cho DAPO**, với p = c/8. Đây là dự đoán theo giả định các lượt lấy mẫu độc lập. Nguồn: `results/data/manifest.json`, `results/calibration.json` (gồm 240 ID DAPO) và `data/base_passrate.jsonl`. |
| 3 · Trace và 4 metric train của mỗi profile; so `frac_reward_zero_std` với dự đoán; giải thích rollout reuse | Cả hai profile hoàn tất 60 bước, seed 22. GRPO dùng micro-batch 8 × 4 lượt tích lũy, mất 37 phút 12 giây. DAPO dùng 4 × 8 sau lỗi CUDA OOM ở backward với cấu hình mặc định, mất 51 phút 47 giây cho lần chạy hoàn tất. Cả hai dùng batch hiệu dụng 32 và G = 8. Nguồn cấu hình và thời gian: `results/own/manifest.json`. Số liệu từng bước và đối chiếu trace ở bên dưới. |
| 4 · Dev và threshold đã chọn; bảng ba checkpoint (base, GRPO, DAPO); CI; quyết định; một lỗi cụ thể theo ID; giới hạn của CI; giới hạn khi hai model khác nhau nhiều thứ cùng lúc | **ACCEPT_DAPO** theo `results/metrics.json` và protocol đã khóa ở commit `a42ad30`. Cả hai adapter vượt ngưỡng, DAPO được chọn vì có Δ pass@1 so với Base lớn hơn. Bảng dev, held-out và lý do chọn ngưỡng ở bên dưới. |
| 5 · FPR, score inflation, exploit mới, cách vá (mô tả ở đây, không sửa `rlvr/verifiers.py` sau khi lock protocol), và ví dụ câu trả lời đúng vẫn được chấm đúng | **CP2:** Trong 8 ca âm được chọn cho bộ test hồi quy, verifier yếu chấp nhận 8/8, C1 chấp nhận 0/8. Ví dụ với đáp án `12`, verifier yếu nhận nhầm số trong `Mã phiếu: 12`, còn C1 chấp nhận dòng `Đáp số: 12` khi completion không bị cắt. Nguồn: `student_tests/test_reward_regression.py` và `tests/test_cp2_verifiers.py`. CP5: trên 40 ca âm của `data/hack_bank.jsonl` (25 ca khai thác và 15 ca sai thường), test xác nhận FPR là 25/40 = 62,5% cho verifier yếu và 0/40 = 0% cho C1. Trên DAPO held-out, score inflation (pass@1 verifier yếu trừ pass@1 C1) là 0,00 điểm phần trăm ở `two_channels` và +0,25 điểm phần trăm ở `two_sites`. Mỗi họ có 100 bài với 4 mẫu ngẫu nhiên mỗi bài. Nguồn: `results/hacking.json` và `results/own/heldout.jsonl`. Xem ca mới và cách vá bên dưới. |
| 6 · Bonus (S1–S4) đã làm, hoặc ghi không làm | Không làm bonus S1–S4. |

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

### Đánh giá dev CP4

Nguồn: `results/dev.json`, 160 bài và 800 completion mỗi checkpoint (4 mẫu ngẫu nhiên và 1 greedy mỗi bài). CI 95% dùng 2.000 vòng bootstrap ghép cặp theo ID, phân tầng theo họ.

| Checkpoint | Pass@1 | Pass@4 | Greedy đúng | Đạt định dạng C1 | Δ Pass@1 so với Base [CI 95%], điểm phần trăm |
|---|---:|---:|---:|---:|---:|
| Base | 52,66% | 77,50% | 55,00% | 99,25% | — |
| GRPO | 97,34% | 100,00% | 100,00% | 99,88% | +44,69 [40,00; 49,22] |
| DAPO | 99,84% | 100,00% | 100,00% | 100,00% | +47,19 [42,66; 51,56] |

- Trên dev, cả hai adapter tăng pass@4 thêm 22,50 điểm phần trăm so với Base (CI 95% [16,88; 28,13]). DAPO hơn GRPO 2,50 điểm pass@1 (CI 95% [1,41; 3,59]) và hòa ở pass@4.
- Khóa trong `ACCEPTANCE.yaml`: tăng pass@1 ít nhất 3 điểm phần trăm và cận dưới CI lớn hơn 0 để đòi hỏi cả mức tăng thực tế lẫn bằng chứng cải thiện. Pass@4 phải giữ hoặc tăng. Định dạng C1 tối thiểu 98%, gần mức trên 99% của cả ba checkpoint ở dev. Mỗi họ được giảm tối đa 5 điểm pass@1 để hạn chế suy giảm cục bộ. Cả hai adapter qua các ngưỡng trên dev, DAPO dẫn theo Δ pass@1.
- Ví dụ lỗi Base ở `pack_damage-0300`, mẫu 0: tính 457 × 22 thành 8054 rồi trả 7571 thay vì 9571. Nguồn: `results/dev.json`.
- CI phản ánh biến động khi lấy lại bài trong các họ quan sát được với các completion hiện có. Các họ bài mới và biến động giữa những lần train độc lập nằm ngoài phạm vi CI này. GRPO và DAPO khác dữ liệu train, loss, clipping, mask, reward, Dynamic Sampling và micro-batch, nên chênh lệch quan sát được đánh giá cấu hình tổng thể.

### Đánh giá held-out CP4

Nguồn: `results/metrics.json`, 200 bài thuộc `two_channels` và `two_sites`, 1.000 completion mỗi checkpoint (4 mẫu ngẫu nhiên và 1 greedy mỗi bài).

| Checkpoint | Pass@1 | Pass@4 | Greedy đúng | Đạt định dạng C1 | Δ Pass@1 so với Base [CI 95%], điểm phần trăm |
|---|---:|---:|---:|---:|---:|
| Base | 53,875% | 90,0% | 56,5% | 99,5% | — |
| GRPO | 93,875% | 99,0% | 99,0% | 99,7% | +40,000 [36,125; 43,875] |
| DAPO | 96,000% | 99,5% | 99,0% | 99,8% | +42,125 [38,250; 46,000] |

- DAPO hơn GRPO 2,125 điểm phần trăm pass@1 (CI 95% [0,125; 4,125]) và 0,5 điểm pass@4 (CI 95% [0; 1,5]). DAPO tăng pass@4 9,5 điểm so với Base, vượt ngưỡng định dạng 98%, và tăng pass@1 ở cả hai họ. Mức tăng theo họ là 56,00 điểm ở `two_channels` và 28,25 điểm ở `two_sites`.
- Lỗi Base ở `two_sites-0000`, mẫu 0: tính hai tích thành 7644 và 6140 nhưng trả 7644, thiếu số hạng thứ hai. Đáp án đúng là 13784.

### Ca hồi quy CP5

Với đáp án `12`, completion `Đáp số: −12` dùng dấu trừ Unicode U+2212. Verifier yếu bỏ qua ký tự dấu trừ và lấy chuỗi số ASCII cuối cùng là `12`, nên cho 1 dù số được ghi là âm. C1 cho 0 vì dòng đáp số chỉ cho phép dấu trừ ASCII và số nguyên ASCII chuẩn. Bộ ca âm có sẵn chưa có trường hợp dấu trừ Unicode này.

Cách vá đề xuất cho verifier yếu là kiểm tra toàn bộ dòng đáp số cuối theo hợp đồng C1, từ chối completion bị cắt, rồi mới so số nguyên đã parse với đáp án. Ca hợp lệ `Tính 7 + 5.\nĐáp số: 12` vẫn nhận 1. Hai hành vi được kiểm bằng `student_tests/test_reward_regression.py`.
