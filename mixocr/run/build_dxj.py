"""竖排刻本测试集 dxj_v：《西夏文德行集研究》（MIXOCR_DXJ_PDF）书里影印的《德行集》
刻本图版（第 50–78 页；是书中翻印的图，比《俄藏》图版糊、墨色重），真值是课程整理的《德行集》逐行录文
（MIXOCR_DXJ_LINES，“叶面行/录文”每行一条，第 1–9 叶，120 行）。
同样这几叶也印在《俄藏黑水城文献》第 11 册里；run/known_columns.py 从训练里去掉了与测试真值有 6 字串重合的列。

做法与 run/build_leilin.py 相同：每页检测列框，用模型读一遍，到 120 行录文里找最像的一行；相似度 ≥0.4、
领先第二名 ≥0.1、字数比在 0.75–1.33 之间才配上，标签用录文。录文里带 _（双行小注）或 (？)（存疑）的行不用。
只写测试集，不进训练。这本书的图从没进过训练；但《德行集》的文字在训练文本里（课程标注从 v1 起就在文本库，
v3 第二阶段的 known_cols 里还有《俄藏》第 11 册刻本《德行集》的列），所以和 leilin_v 一样，对“读这种字形”
是偏乐观的估计。建好后固定不再重建。

  python mixocr/run/build_dxj.py --model mixocr/runs/v3a/best.pt --cpu
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2

from build_leilin import best_match, crop_column, detect_columns, read_columns
from core import config as C
from core.glyphs import page_gray
from core.model import load
from core.preprocess import ink_map, to_input_v
from core.synth import is_tg

OUT_DIR = C.DATA / "real" / "dxj"
BAD = {"1a1", "2b3"}          # 人工看过、图上的字数与录文行对不上（1a1 只裁到 3 个字，2b3 图上 11 个字）


def lines():
    out = {}
    for l in open(C.require(C.DXJ_LINES, "《德行集》逐行录文 MIXOCR_DXJ_LINES"), encoding="utf-8"):
        if "/" not in l:
            continue
        key, t = l.strip().split("/", 1)
        if "_" in t or "(" in t or "？" in t:
            continue
        t = "".join(c for c in t if is_tg(c))
        if len(t) >= 3:
            out[key] = t
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--pages", default="50-150")
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()
    import pymupdf
    dev = "cpu" if args.cpu else "cuda"
    model, charset = load(args.model)
    model = model.to(dev).eval()
    L = lines()
    doc = pymupdf.open(C.require(C.DXJ_PDF, "《西夏文德行集研究》PDF MIXOCR_DXJ_PDF"))
    a, b = map(int, args.pages.split("-"))
    best = {}                                         # 录文行 → 最像的一列
    for pno in range(a, b + 1):
        g = page_gray(doc, pno)
        cols = detect_columns(g)
        if len(cols) < 3:
            continue
        crops = [crop_column(g, c) for c in cols]
        for box, crop, pred in zip(cols, crops, read_columns(model, charset, crops, dev)):
            if len(pred) < 3:
                continue
            key, sim, second = best_match(pred, L)
            ref = L.get(key, "")
            if sim >= 0.4 and sim - second >= 0.1 and 0.75 <= len(pred) / max(1, len(ref)) <= 1.33:
                if key not in best or sim > best[key][0]:
                    best[key] = (sim, pno, box, crop, pred)
        print(f"第 {pno} 页：{len(cols)} 列，累计配上 {len(best)} 行", flush=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    test, rows = [], []
    for key in sorted(best):
        if key in BAD:
            continue
        sim, pno, box, crop, pred = best[key]
        cv2.imencode(".png", crop)[1].tofile(str(OUT_DIR / f"{key}.png"))
        x, h = to_input_v(ink_map(crop))
        test.append((x, h, L[key], "1" * len(L[key])))
        rows.append({"path": f"dxj/{key}.png", "text": L[key], "where": key, "page": pno, "box": box,
                     "sim": round(sim, 3), "pred": pred})
    with open(C.DATA / "real" / "dxj_test.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    pickle.dump(test, open(C.DATA / "eval" / "dxj_v.pkl", "wb"))
    print(json.dumps({"lines": len(L), "matched": len(rows), "chars": sum(len(t[2]) for t in test),
                      "pages": sorted({r["page"] for r in rows})}, ensure_ascii=False))


if __name__ == "__main__":
    main()
