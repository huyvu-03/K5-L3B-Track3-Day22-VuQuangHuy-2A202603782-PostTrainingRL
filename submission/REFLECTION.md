# Phản tư (reflection) Day 22

| Câu hỏi | Trả lời |
|---|---|
| 1 · Với p̂ = 0,95 và G = 8, xác suất một nhóm là zero-std bằng bao nhiêu, và gradient của nhóm đó bằng bao nhiêu khi beta = 0 (không có KL penalty)? So với `frac_reward_zero_std` khi có log từ run GPU. | Với 8 lượt Bernoulli độc lập, P(toàn đúng hoặc toàn sai) = 0,95⁸ + 0,05⁸ ≈ 66,34%. Khi mọi reward trong nhóm bằng nhau, mọi advantage bằng 0 nên đóng góp gradient của nhóm bằng 0 khi β = 0. Dự đoán trung bình trên 240 bài mỗi tập là 42,27% (GRPO) và 2,77% (DAPO), theo `results/calibration.json`. Đối chiếu với `frac_reward_zero_std`: CHƯA ĐO vì chưa có log GPU. |
| 2 · Điểm tăng chủ yếu nhờ đúng format hay nhờ tính đúng hơn? Tính accuracy chỉ trên các completion đạt format C1, tức P(đúng | đạt C1), và trích kết quả nếu có run GPU. | _(điền)_ |
| 3 · Vì sao xếp hạng checkpoint theo pass@1 và theo pass@4 có thể khác nhau? Liên hệ entropy và bảng checkpoint khi có run GPU. | _(điền)_ |
| 4 · CI 95% DAPO − GRPO chứa 0 hay không khi có run? Xấp xỉ sai số chuẩn (standard error) với 200 bài và nêu giả định để ước lượng cỡ mẫu cho 3 điểm phần trăm. | _(điền)_ |
| 5 · Dữ liệu, loss, clip, mask và reward cùng đổi. Có thể kết luận đến đâu và phép đối chứng kế tiếp trên dev là gì? | _(điền)_ |
| 6 · Nếu dùng verifier yếu để chấm reward khi train, metric nào báo động? Vì sao reward train tăng chưa đủ để kết luận? | _(điền)_ |
| 7 · Với tác vụ thực tế nào nên chọn RLVR, SFT hoặc DPO? Nêu tín hiệu có thể thu, theo slide 92 bài giảng Day 22. | _(điền)_ |
| Khai báo AI · Công cụ, phần việc đã dùng, cách kiểm lại hoặc ghi không dùng | Dùng OpenAI Codex để tóm tắt lab, hướng dẫn thiết lập môi trường, triển khai CP1 và soạn phần dữ liệu/calibration của REPORT cùng câu 1 ở đây. Kiểm tra bằng `python run.py make-data --seed 22` và `python run.py check CP1` (8 test đạt). Số liệu lấy từ manifest và tệp calibration đã sinh. |
