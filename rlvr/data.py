"""Split tasks and calibrate offline group sampling."""

import json
import math
import re

from rlvr.prompting import prompt_hash

_TOKEN = re.compile(r"([0-9]+)|([-+*()])")


def _tokenize(expr: str) -> list[str]:
    """Tách chuỗi thành literal số nguyên ASCII và ký hiệu + - * ( )."""
    tokens, pos = [], 0
    while pos < len(expr):
        if expr[pos] in " \t\n\r":
            pos += 1
            continue
        match = _TOKEN.match(expr, pos)
        if not match:
            raise ValueError(f"Ký tự không hợp lệ tại vị trí {pos}: {expr[pos]!r}")
        tokens.append(match.group(0))
        pos = match.end()
    return tokens


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _check_p_G(p, G) -> None:
    if isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p) or not 0 <= p <= 1:
        raise ValueError("p phải là số hữu hạn trong [0, 1].")
    if not _is_int(G) or G < 1:
        raise ValueError("G phải là int >= 1.")


def _check_passrates(passrates) -> list[dict]:
    if not isinstance(passrates, list):
        raise ValueError("passrates phải là list.")
    seen = set()
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng passrates phải là dict.")
        for key in ("id", "family"):
            if not isinstance(row.get(key), str) or not row[key]:
                raise ValueError(f"Trường {key} phải là str khác rỗng.")
        if not _is_int(row.get("c")) or not 0 <= row["c"] <= 8:
            raise ValueError("Trường c phải là int từ 0 đến 8.")
        if "n" in row and (not _is_int(row["n"]) or row["n"] != 8):
            raise ValueError("Trường n, nếu có, phải bằng 8.")
        if row["id"] in seen:
            raise ValueError(f"ID bị trùng: {row['id']}")
        seen.add(row["id"])
    return passrates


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
    # Pseudo-code
    # 1. Kiểm tra kiểu: không phải str -> TypeError.
    # 2. Parse expr thành cây (tự viết parser, hoặc dùng ast.parse(mode="eval") rồi
    #    chỉ cho phép: số nguyên, dấu trừ một ngôi trước số, +, -, *). Sai -> ValueError.
    # 3. canonical(node):
    #        lá số   -> str(int(giá trị))
    #        nút op  -> left, right = canonical(con trái), canonical(con phải)
    #                   nếu op là + hoặc *: sắp (left, right) theo thứ tự từ điển
    #                   trả "(" + left + op + right + ")"
    # 4. return canonical(gốc)
    if not isinstance(expr, str):
        raise TypeError("expr phải là str.")
    tokens = _tokenize(expr)
    pos = 0

    def peek():
        return tokens[pos] if pos < len(tokens) else None

    def take():
        nonlocal pos
        token = tokens[pos]
        pos += 1
        return token

    def parse_expr():
        node = parse_term()
        while peek() in ("+", "-"):
            op = take()
            node = (op, node, parse_term())
        return node

    def parse_term():
        node = parse_factor()
        while peek() == "*":
            take()
            node = ("*", node, parse_factor())
        return node

    def parse_factor():
        token = peek()
        if token is None:
            raise ValueError("Biểu thức kết thúc sớm.")
        if token == "(":
            take()
            node = parse_expr()
            if peek() != ")":
                raise ValueError("Thiếu dấu đóng ngoặc.")
            take()
            return node
        if token == "-":
            take()
            number = peek()
            if number is None or not number[0].isdigit():
                raise ValueError("Dấu âm phải đứng liền trước một số nguyên.")
            return ("num", -int(take()))
        if token[0].isdigit():
            return ("num", int(take()))
        raise ValueError(f"Token không hợp lệ: {token!r}")

    def canonical(node):
        if node[0] == "num":
            return str(node[1])
        op = node[0]
        left, right = canonical(node[1]), canonical(node[2])
        if op in ("+", "*"):
            left, right = sorted((left, right))
        return "(" + left + op + right + ")"

    tree = parse_expr()
    if pos != len(tokens):
        raise ValueError("Còn token thừa sau biểu thức.")
    return canonical(tree)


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
    # Pseudo-code
    # 1. Kiểm tra từng dòng (id, family, expr, prompt, split) -> ValueError nếu sai.
    # 2. Duyệt rows theo id tăng dần (quy tắc tie-break khi trùng id: xem docstring).
    # 3. Giữ ba tập đã thấy: id, prompt_hash(prompt) (import từ rlvr.prompting),
    #    expr_fingerprint(expr). Trùng bất kỳ tập nào -> bỏ dòng.
    # 4. split = "heldout" nếu family thuộc heldout_families, ngược lại dùng split
    #    gốc (phải là train_pool hoặc dev).
    # 5. return {"train_pool": [...], "dev": [...], "heldout": [...]}
    heldout_families = tuple(heldout_families)
    if not all(isinstance(name, str) and name for name in heldout_families):
        raise ValueError("heldout_families phải gồm các str khác rỗng.")
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    priority = {"heldout": 0, "dev": 1, "train_pool": 2}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")
        for key in ("id", "family", "expr"):
            if not isinstance(row.get(key), str) or not row[key]:
                raise ValueError(f"Trường {key} phải là str khác rỗng.")
        if not isinstance(row.get("prompt"), list):
            raise ValueError("Trường prompt phải là list message.")
        if row.get("split") not in priority:
            raise ValueError("split phải thuộc train_pool, dev, heldout.")
        if row["family"] not in heldout_families and row["split"] == "heldout":
            raise ValueError("Họ ngoài heldout_families không được có split heldout.")

    def sort_key(row):
        canonical_row = json.dumps(row, ensure_ascii=False, sort_keys=True)
        return (row["id"], priority[row["split"]], canonical_row)

    result = {"train_pool": [], "dev": [], "heldout": []}
    seen_ids, seen_prompts, seen_prints = set(), set(), set()
    for row in sorted(rows, key=sort_key):
        try:
            digest = prompt_hash(row["prompt"])
        except (TypeError, ValueError) as error:
            raise ValueError(f"Prompt không hợp lệ: {error}") from error
        fingerprint = expr_fingerprint(row["expr"])
        if row["id"] in seen_ids or digest in seen_prompts or fingerprint in seen_prints:
            continue
        seen_ids.add(row["id"])
        seen_prompts.add(digest)
        seen_prints.add(fingerprint)
        split = "heldout" if row["family"] in heldout_families else row["split"]
        result[split].append(dict(row))
    return result


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    # Pseudo-code
    # 1. Kiểm tra miền của p và G -> ValueError.
    # 2. return P(cả G mẫu đúng) + P(cả G mẫu sai)
    _check_p_G(p, G)
    if p == 0 or p == 1 or G == 1:
        return 1.0
    return float(p ** G + (1 - p) ** G)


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
    # Pseudo-code
    # 1. Kiểm tra miền tham số và từng dòng -> ValueError.
    # 2. eligible = các dòng có lo <= c <= hi, sắp theo (abs(c - 4), id).
    #    Ít hơn n dòng -> ValueError.
    # 3. Nếu per_family=False: lấy n id đầu của eligible.
    # 4. Ngược lại: gom eligible theo family; mỗi vòng duyệt family theo tên,
    #    lấy id kế tiếp của family đó (bỏ family đã hết), đến khi đủ n.
    if not _is_int(n) or n < 0:
        raise ValueError("n phải là int không âm.")
    if not (_is_int(lo) and _is_int(hi) and 0 <= lo <= hi <= 8):
        raise ValueError("lo và hi phải là int thỏa 0 <= lo <= hi <= 8.")
    if not isinstance(per_family, bool):
        raise ValueError("per_family phải là bool.")
    rows = _check_passrates(passrates)
    eligible = sorted((row for row in rows if lo <= row["c"] <= hi),
                      key=lambda row: (abs(row["c"] - 4), row["id"]))
    if len(eligible) < n:
        raise ValueError(f"Chỉ có {len(eligible)} bài đủ điều kiện, cần {n}.")
    if not per_family:
        return [row["id"] for row in eligible[:n]]
    queues = {}
    for row in eligible:
        queues.setdefault(row["family"], []).append(row["id"])
    families = sorted(queues)
    cursor = {family: 0 for family in families}
    chosen = []
    while len(chosen) < n:
        for family in families:
            if len(chosen) == n:
                break
            if cursor[family] < len(queues[family]):
                chosen.append(queues[family][cursor[family]])
                cursor[family] += 1
    return chosen


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    # Pseudo-code
    # 1. Tạo dict id -> c, kiểm id thiếu hoặc lặp -> ValueError.
    # 2. Với mỗi id trong ids: p = c / 8, tính zero_std_prob(p, G).
    # 3. return trung bình (ids rỗng -> 0.0)
    rows = _check_passrates(passrates)
    if not isinstance(ids, list) or not all(isinstance(task_id, str) for task_id in ids):
        raise ValueError("ids phải là list các str.")
    if len(set(ids)) != len(ids):
        raise ValueError("ids bị lặp.")
    _check_p_G(0.5, G)
    by_id = {row["id"]: row["c"] for row in rows}
    missing = [task_id for task_id in ids if task_id not in by_id]
    if missing:
        raise ValueError(f"Thiếu ID trong passrates: {missing[0]}")
    if not ids:
        return 0.0
    return sum(zero_std_prob(by_id[task_id] / 8, G) for task_id in ids) / len(ids)
