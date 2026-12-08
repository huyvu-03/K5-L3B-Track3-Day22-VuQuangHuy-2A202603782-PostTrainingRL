"""Split tasks and calibrate offline group sampling."""

import json
import re
from collections import defaultdict
from itertools import zip_longest

from rlvr.prompting import prompt_hash

_TOKEN = re.compile(r"\s*([0-9]+|[()+*\-])")
_PRECEDENCE = {"+": 1, "-": 1, "*": 2}
_SPLIT_PRIORITY = {"heldout": 0, "dev": 1, "train_pool": 2}


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    if not isinstance(expr, str):
        raise TypeError("expr must be a string")
    expr = expr.strip()
    position = 0
    token = _TOKEN.match(expr, position)

    def consume():
        nonlocal position, token
        if token is None:
            raise ValueError("Expected an expression token")
        current = token
        position = current.end()
        token = _TOKEN.match(expr, position)
        return current

    def parse(min_precedence):
        current = consume()
        value = current[1]
        if value == "(":
            left = parse(1)
            if consume()[1] != ")":
                raise ValueError("Expected a closing parenthesis")
        else:
            if value == "-":
                literal = consume()
                if literal.start(1) != current.end() or not literal[1].isdigit():
                    raise ValueError("Expected a decimal literal immediately after '-'")
                value += literal[1]
            elif not value.isdigit():
                raise ValueError("Expected a decimal literal or '('")
            left = str(int(value))

        while token is not None:
            operator = token[1]
            precedence = _PRECEDENCE.get(operator, 0)
            if precedence < min_precedence:
                break
            consume()
            right = parse(precedence + 1)
            if operator in {"+", "*"} and right < left:
                left, right = right, left
            left = f"({left}{operator}{right})"
        return left

    fingerprint = parse(1)
    if position != len(expr):
        raise ValueError("Unexpected input after expression")
    return fingerprint


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    candidates = []
    for row in rows:
        task_id, family = _task_identity(row)
        expr = row.get("expr")
        prompt = row.get("prompt")
        split = row.get("split")
        if (not isinstance(expr, str) or not isinstance(prompt, list)
                or not all(isinstance(message, dict)
                           and isinstance(message.get("role"), str)
                           and isinstance(message.get("content"), str) for message in prompt)
                or not isinstance(split, str) or split not in _SPLIT_PRIORITY):
            raise ValueError(f"Invalid task fields for {task_id}")
        if family in heldout_families:
            split = "heldout"
        elif split == "heldout":
            raise ValueError(f"Unexpected heldout family for {task_id}")

        try:
            canonical = json.dumps(row, ensure_ascii=False, sort_keys=True)
            digest = prompt_hash(prompt)
        except (TypeError, ValueError) as error:
            raise ValueError(f"Invalid JSON data for {task_id}") from error
        key = (task_id, _SPLIT_PRIORITY[split], canonical)
        candidates.append((key, digest, expr_fingerprint(expr), split, row))

    splits = {"train_pool": [], "dev": [], "heldout": []}
    seen_ids, seen_prompts, seen_exprs = set(), set(), set()
    for key, digest, fingerprint, split, row in sorted(candidates, key=lambda item: item[0]):
        task_id = key[0]
        if task_id in seen_ids or digest in seen_prompts or fingerprint in seen_exprs:
            continue
        seen_ids.add(task_id)
        seen_prompts.add(digest)
        seen_exprs.add(fingerprint)
        splits[split].append(row)
    return splits


def _task_identity(row):
    if not isinstance(row, dict):
        raise ValueError("Expected a task record")
    task_id, family = row.get("id"), row.get("family")
    if not isinstance(task_id, str) or not task_id or not isinstance(family, str) or not family:
        raise ValueError("Task id and family must be nonempty strings")
    return task_id, family


def _passrate_counts(passrates):
    counts = {}
    for row in passrates:
        task_id, _ = _task_identity(row)
        count, samples = row.get("c"), row.get("n", 8)
        if type(count) is not int or not 0 <= count <= 8 or type(samples) is not int or samples != 8:
            raise ValueError(f"Invalid calibration counts for {task_id}")
        if task_id in counts:
            raise ValueError(f"Duplicate calibration ID: {task_id}")
        counts[task_id] = count
    return counts


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    if isinstance(p, bool) or not isinstance(p, (int, float)) or not 0 <= p <= 1:
        raise ValueError("p must be a finite probability")
    if type(G) is not int or G < 1:
        raise ValueError("G must be a positive integer")
    if G == 1 or p in (0, 1):
        return 1.0
    return p ** G + (1 - p) ** G


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    if (type(n) is not int or n < 0 or type(lo) is not int or type(hi) is not int
            or not 0 <= lo <= hi <= 8 or not isinstance(per_family, bool)):
        raise ValueError("Invalid calibration selection parameters")
    counts = _passrate_counts(passrates)
    eligible = sorted(
        (row for row in passrates if lo <= counts[row["id"]] <= hi),
        key=lambda row: (abs(row["c"] - 4), row["id"]),
    )
    if len(eligible) < n:
        raise ValueError(f"Requested {n} tasks but only {len(eligible)} are eligible")
    if not per_family or n == 0:
        return [row["id"] for row in eligible[:n]]

    families = defaultdict(list)
    for row in eligible:
        families[row["family"]].append(row["id"])
    selected = []
    for round_ids in zip_longest(*(families[family] for family in sorted(families))):
        for task_id in round_ids:
            if task_id is not None:
                selected.append(task_id)
                if len(selected) == n:
                    return selected
    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    if type(G) is not int or G < 1:
        raise ValueError("G must be a positive integer")
    counts = _passrate_counts(passrates)
    seen = set()
    total = 0.0
    for task_id in ids:
        if not isinstance(task_id, str) or task_id not in counts or task_id in seen:
            raise ValueError(f"Missing or duplicate calibration ID: {task_id!r}")
        seen.add(task_id)
        total += zero_std_prob(counts[task_id] / 8, G)
    return total / len(seen) if seen else 0.0
