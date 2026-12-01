"""《类林》刻本真实竖排列：图来自《俄藏黑水城文献》第 11 册图版，真值来自 Jacques 的 Leilin database
（tinbreaker/tangut-text 整理的 类林_lèi lín.csv，按 卷.叶面.行 记录每个字）。

做法：每页用 PP-OCRv6 检测模型（与网站同一个）找出各列（同一列被切成上下两段的并回去），用带竖排分支的模型读一遍，
再到同一卷的全部录文行里找最像的一行：相似度够高、而且明显比第二像的行高，才把这一列配上那一行的录文。
标签是人工录文，不是模型读出的字；模型只用来找对应的行。

卷三、卷四、卷六作训练（data/real/leilin_cols.jsonl），卷五留作测试（data/eval/leilin_v.pkl，加 --write-test 才写，
建好后固定不再重建；测试卷的配对门槛放宽到相似度 0.4、领先 0.1，少漏掉读得差的列）。
数据库里卷七只有一叶，不用。

Jacques 数据库的 CSV 在 MIXOCR_EXTERNAL_RAW/gh_tangut-text/ 下，《俄藏》第 11 册 PDF 在 MIXOCR_EZANG_DIR 下。

  python mixocr/run/build_leilin.py --model mixocr/runs/v3a/best.pt
"""
import argparse
import csv
import difflib
import json
import pickle
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
import torch

from core import config as C
from core.columns import detect_boxes, merge_columns
from core.glyphs import ezang_pdf, page_gray, raw
from core.model import greedy_decode, load
from core.preprocess import batch_v, ink_map, to_input_v

PAGES = {3: (222, 240), 4: (241, 258), 5: (259, 264), 6: (265, 283)}    # 第 11 册印刷页码；PDF 页 = 印刷页 + 24
PDF_OFFSET = 24
TEST_JUAN = (5,)
# 测试列里人工看过、图与录文行对不上的（检测框把列头切掉了）：不进测试集
TEST_BAD = {"17B.6", "18A.2", "23B.7"}
OUT_DIR = C.DATA / "real" / "leilin"


def lines():
    by = defaultdict(list)
    for r in csv.DictReader(open(raw("gh_tangut-text", "类林_lèi lín.csv"), encoding="utf-8")):
        juan, rest = r["page number"].split(".", 1)
        leaf_side, line = rest.split(".")
        by[(int(juan), leaf_side, int(line))].append((int(r["character number"]), r["character"]))
    return {k: "".join(c for _, c in sorted(v)) for k, v in by.items()}


def detect_columns(gray):
    """整页 → 竖排列框（已合并、按自右向左）。只留高大于宽 2.5 倍、高过页高 6% 的框。"""
    boxes = detect_boxes(gray)
    tall = [b for b in boxes if b[3] - b[1] > 1.5 * (b[2] - b[0])]
    cols = [b for b in merge_columns(tall) if b[3] - b[1] > 2.5 * (b[2] - b[0]) and b[3] - b[1] > 0.06 * gray.shape[0]]
    return sorted(cols, key=lambda b: -(b[0] + b[2]))


def crop_column(gray, b):
    x0, y0, x1, y1 = b
    m = max(2, (x1 - x0) // 12)
    return gray[max(0, y0 - m): y1 + m, max(0, x0 - m): x1 + m]


@torch.no_grad()
def read_columns(model, charset, crops, dev):
    xs = [to_input_v(ink_map(c)) for c in crops]
    out = []
    for k in range(0, len(xs), 16):
        part = xs[k: k + 16]
        t, hs = batch_v([x for x, _ in part])
        lg, ln = model(t.to(dev), hs, vertical=True)
        out += greedy_decode(lg, ln, charset)
    return out


def best_match(pred, cands):
    """pred 与候选行逐一比较：返回 (最佳行键, 相似度, 第二名相似度)。"""
    scored = sorted(((difflib.SequenceMatcher(None, pred, t, autojunk=False).ratio(), k) for k, t in cands.items()),
                    reverse=True)
    if not scored:
        return None, 0.0, 0.0
    return scored[0][1], scored[0][0], scored[1][0] if len(scored) > 1 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--min-sim", type=float, default=0.6)
    ap.add_argument("--min-margin", type=float, default=0.15)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--write-test", action="store_true", help="写测试集 data/eval/leilin_v.pkl（只在最终建一次，之后固定）")
    args = ap.parse_args()
    dev = "cpu" if args.cpu else "cuda"
    model, charset = load(args.model)
    model = model.to(dev).eval()
    L = lines()
    import pymupdf
    doc = pymupdf.open(ezang_pdf(11))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train, test, test_rows, stats = [], [], [], defaultdict(int)
    used = set()
    for juan, (a, b) in PAGES.items():
        cands = {k: t for k, t in L.items() if k[0] == juan}
        for printed in range(a, b + 1):
            g = page_gray(doc, printed + PDF_OFFSET)
            cols = detect_columns(g)
            crops = [crop_column(g, c) for c in cols]
            preds = read_columns(model, charset, crops, dev) if crops else []
            for box, crop, pred in zip(cols, crops, preds):
                stats["columns"] += 1
                if len(pred) < 3:
                    stats["too_short"] += 1
                    continue
                key, sim, second = best_match(pred, cands)
                ref = cands.get(key, "")
                # 测试卷放宽门槛，少漏掉模型读得差的列（否则测试集偏向模型本来就读得好的列）
                min_sim, min_margin = (0.4, 0.1) if juan in TEST_JUAN else (args.min_sim, args.min_margin)
                ok = (len(ref) >= 4 and sim >= min_sim and sim - second >= min_margin
                      and 0.75 <= len(pred) / max(1, len(ref)) <= 1.33)
                if not ok:
                    stats["rejected"] += 1
                    continue
                if key in used:
                    stats["duplicate"] += 1
                    continue
                used.add(key)
                stats["matched"] += 1
                name = f"j{juan}_{key[1]}_{key[2]:02d}.png"
                rec = {"path": f"leilin/{name}", "text": ref, "source": "leilin", "juan": juan, "where": f"{key[1]}.{key[2]}",
                       "page": printed, "box": box, "sim": round(sim, 3), "pred": pred}
                cv2.imencode(".png", crop)[1].tofile(str(OUT_DIR / name))
                if juan in TEST_JUAN and rec["where"] in TEST_BAD:
                    stats["test_bad"] += 1
                elif juan in TEST_JUAN:
                    x, h = to_input_v(ink_map(crop))
                    test.append((x, h, ref, "".join("1" for _ in ref)))
                    test_rows.append(rec)
                else:
                    train.append(rec)
            print(f"卷{juan} 第{printed}页：{len(cols)} 列，累计配上 {stats['matched']}", flush=True)
    # 训练列再过一遍字数检查（run/known_columns.refine）：双行小注、可能没切全的列不进训练；全部配上的列另存 _raw
    from known_columns import refine
    for name, rs in (("leilin_cols_raw.jsonl", train),
                     ("leilin_cols.jsonl", [{**r, "text": t, "transcript": r["text"]} for r in train
                                            if (t := refine(r["pred"], r["text"]))])):
        with open(C.DATA / "real" / name, "w", encoding="utf-8") as f:
            for r in rs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(C.DATA / "real" / "leilin_test.jsonl", "w", encoding="utf-8") as f:
        for r in test_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    if args.write_test:
        pickle.dump(test, open(C.DATA / "eval" / "leilin_v.pkl", "wb"))
    n_lines = {j: sum(1 for k in L if k[0] == j) for j in PAGES}
    print(json.dumps({**stats, "train_cols": len(train), "train_chars": sum(len(r["text"]) for r in train),
                      "test_cols": len(test), "test_chars": sum(len(t[2]) for t in test), "db_lines": n_lines},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
