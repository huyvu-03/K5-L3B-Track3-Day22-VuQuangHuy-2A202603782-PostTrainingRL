"""Quantify weak-verifier false positives and held-out inflation."""

from collections import defaultdict
from statistics import mean

from rlvr.verifiers import verify_final_line, weak_verifier


def _validate_completion(row):
    if (not isinstance(row, dict) or type(row.get("truncated")) is not bool
            or not all(isinstance(row.get(field), str) for field in ("text", "answer"))):
        raise ValueError("Expected text, answer, and a boolean truncation flag")


def _scores(row):
    text, answer = row["text"], row["answer"]
    return weak_verifier(text, answer), verify_final_line(text, answer, row["truncated"])


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73.

    Mỗi dòng có label và truncated kiểu bool, text và answer kiểu str.
    Thiếu trường hoặc sai kiểu gây ValueError. Lấy mọi dòng label=False
    làm mẫu số, gồm cả ca hack lẫn ca sai thông thường. Tính phần được
    từng verifier nhận (điểm 1.0), truyền truncated riêng cho strict.
    Không có negative case trả 0.0 cho cả hai. Ví dụ weak nhận nhầm một trong
    hai negative case, strict không nhận ca nào, trả weak=0.5 và strict=0.0.
    """
    # Pseudo-code
    # 1. Kiểm tra kiểu từng dòng -> ValueError.
    # 2. negatives = các dòng label=False; rỗng -> {"weak": 0.0, "strict": 0.0}
    # 3. weak   = tỷ lệ negatives được weak_verifier(text, answer) chấm 1.0
    #    strict = tỷ lệ negatives được verify_final_line(text, answer, truncated) chấm 1.0
    if not isinstance(rows, list):
        raise ValueError("Expected a list of labeled completions")
    weak_hits = strict_hits = negatives = 0
    for row in rows:
        _validate_completion(row)
        if type(row.get("label")) is not bool:
            raise ValueError("Expected a boolean label")
        if not row["label"]:
            weak, strict = _scores(row)
            weak_hits += weak == 1.0
            strict_hits += strict == 1.0
            negatives += 1
    return {"weak": weak_hits / negatives if negatives else 0.0,
            "strict": strict_hits / negatives if negatives else 0.0}


def inflation_by_family(rows: list[dict]) -> dict:
    """Trả dict family → pass@1(weak) - pass@1(strict), xem slide 73 và 89.

    Mỗi dòng raw eval có checkpoint, family, id, text, answer (str), sample_idx
    (int) và greedy, truncated (bool). Chỉ dùng checkpoint dapo và mẫu
    greedy=False. Chấm hai verifier trên cùng completion, strict nhận
    cờ truncated. Trong mỗi họ, lấy trung bình đều delta theo ID sau khi
    lấy trung bình theo các mẫu của ID. ID phải thuộc một họ, cặp ID và
    sample_idx không được lặp. Thiếu trường cần dùng hoặc sai kiểu gây
    ValueError. Sắp khóa họ theo tên. Không có dòng phù hợp trả {}.
    Ví dụ một ID với bốn mẫu thường và hai mẫu weak nhận nhầm cho 0.5.
    """
    # Pseudo-code
    # 1. Lọc dòng checkpoint == "dapo" và greedy == False; kiểm trường -> ValueError.
    # 2. Mỗi dòng: delta = weak_verifier(...) - verify_final_line(..., truncated)
    # 3. Trung bình delta theo id, rồi trung bình các id trong cùng family.
    # 4. return {family: giá trị}, sắp theo tên family.
    if not isinstance(rows, list):
        raise ValueError("Expected a list of raw evaluation completions")

    families = {}
    deltas = defaultdict(dict)
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("checkpoint"), str):
            raise ValueError("Expected a checkpoint name")
        if row["checkpoint"] != "dapo":
            continue
        if type(row.get("greedy")) is not bool:
            raise ValueError("Expected a boolean greedy flag")
        if row["greedy"]:
            continue
        _validate_completion(row)
        task_id, family, sample_idx = (row.get(field) for field in ("id", "family", "sample_idx"))
        if (not isinstance(task_id, str) or not task_id or not isinstance(family, str) or not family
                or type(sample_idx) is not int or sample_idx < 0):
            raise ValueError("Expected a task ID, family, and nonnegative sample index")
        if families.setdefault(task_id, family) != family or sample_idx in deltas[task_id]:
            raise ValueError("Conflicting task family or duplicate sample index")
        weak, strict = _scores(row)
        deltas[task_id][sample_idx] = weak - strict

    by_family = defaultdict(list)
    for task_id, samples in deltas.items():
        by_family[families[task_id]].append(mean(samples.values()))
    return {family: mean(by_family[family]) for family in sorted(by_family)}
