"""用已有录文给古籍图版上的竖排列配真值（v3 起）。

run/pseudo_columns.py detect 检测出的各列（《俄藏黑水城文献》第 7–11 册、《中国藏西夏文献》），用带竖排分支的
模型读一遍，再到录文库（MIXOCR_TEXT_RECORDS）里找这一列：读出字串的 4 字串在录文里的命中按对角线投票，取票最多的几处，
在录文上对齐。对得上的那一段（相似度 ≥0.8，至少 6 个字）就用录文作标签——标签是录文，不是模型读出的字。
如果录文只覆盖这一列的一部分（词典引文常是半句），按 CTC 每个字所在的帧把列裁到对上的那一段。
配上的全部列写 known_cols_raw.jsonl；训练用的 known_cols.jsonl 只留字数与图对得上的列（见 refine，约九成）。

录文来源（MIXOCR_TEXT_RECORDS 指定的 records.jsonl）：人工录文（external、annotation）和词典例句里 OCR-A 级的段
（被引用两次以上、各份读法一致，投票得出）。不用《碎金》《妙法莲华心经》《同音》（评测集的文本）。
《类林》卷三至卷六的页、第 7 册《同音》图版不在检测范围里（见 pseudo_columns.SKIP）。

  python mixocr/run/known_columns.py --model mixocr/runs/v3a/best.pt
  python mixocr/run/known_columns.py --refine          # 只按 refine 重写 known_cols.jsonl，不重读图版
"""
import argparse
import difflib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
import torch

from core import config as C
from core.glyphs import page_gray
from core.model import load
from core.preprocess import batch_v, ink_map, to_input_v
from core.synth import is_tg
from pseudo_columns import BOXES, crop_column

EXCLUDE = {"新集掌上碎金", "妙法莲华心经", "同音"}
OUT = C.DATA / "real" / "known"
RAW_JSONL = C.DATA / "real" / "known_cols_raw.jsonl"


def text_pool():
    docs = []
    for line in open(C.require(C.TEXT_RECORDS, "录文库 MIXOCR_TEXT_RECORDS"), encoding="utf-8"):
        r = json.loads(line)
        if r.get("work") in EXCLUDE:
            continue
        if r["source"] in ("external", "annotation") or (r["source"] == "dict" and r["quality"] == "OCR-A"):
            t = "".join(c for c in (r.get("tg_best") or r.get("tg") or "") if is_tg(c))
            if len(t) >= 6:
                docs.append((r["work"], r["source"], t))
    idx = defaultdict(list)
    for d, (_, _, t) in enumerate(docs):
        for i in range(len(t) - 3):
            idx[t[i: i + 4]].append((d, i))
    idx = {k: v for k, v in idx.items() if len(v) <= 300}          # 太常见的套语不参与投票
    return docs, idx


@torch.no_grad()
def read_spans(model, charset, crops, dev, bs=16):
    """→ [(字串, [(首帧, 末帧)], 缩放比)]。缩放比是模型输入高与原列图高之比。"""
    xs = [to_input_v(ink_map(c)) for c in crops]
    out = []
    for k in range(0, len(xs), bs):
        part = xs[k: k + bs]
        t, hs = batch_v([x for x, _ in part])
        lg, ln = model(t.to(dev), hs, vertical=True)
        best = lg.argmax(-1).cpu().numpy()
        for b, n in enumerate(ln.tolist()):
            s, spans, prev = [], [], 0
            for f, c in enumerate(best[:n, b]):
                if c and c != prev:
                    s.append(charset[c])
                    spans.append([f, f])
                elif c and c == prev:
                    spans[-1][1] = f
                prev = c
            out.append(("".join(s), spans, part[b][1] / crops[k + b].shape[0]))
    return out


def match(pred, docs, idx):
    """→ (相似度, 读出串的起止 i0:i1, 录文段, 作品, 来源) 或 None。"""
    votes = Counter()
    for i in range(len(pred) - 3):
        for d, p in idx.get(pred[i: i + 4], ()):
            votes[(d, p - i)] += 1
    best = None
    for (d, off), v in votes.most_common(5):
        if v < 2:
            break
        work, src, t = docs[d]
        a = max(0, off - 4)
        T = t[a: off + len(pred) + 4]
        blocks = [b for b in difflib.SequenceMatcher(None, pred, T, autojunk=False).get_matching_blocks() if b.size]
        if not blocks:
            continue
        i0, j0 = blocks[0].a, blocks[0].b
        i1, j1 = blocks[-1].a + blocks[-1].size, blocks[-1].b + blocks[-1].size
        n = sum(b.size for b in blocks)
        sim = 2 * n / ((i1 - i0) + (j1 - j0))
        if sim >= 0.8 and j1 - j0 >= 6 and (best is None or n > best[0]):
            best = (n, sim, i0, i1, T[j0:j1], work, src)
    return best[1:] if best else None


def refine(pred, text):
    """录文的字数要与图上的字数对得上：模型读出的字与录文逐字对齐后，只允许等长的替换（录文改正模型读错的字），
    以及录文多出一个与相邻字相同的字（模型把叠字读成一个）。别的增删说明录文与这一列不是同一段文字
    （或者异文、残缺），整列不要。模型读出的标点（图上的圈点，录文里多半没有）按位置补进标签。→ 标签 或 None。"""
    pt = "".join(c for c in pred if is_tg(c))
    lab, lead = [""] * len(pt), ""
    for op, i0, i1, j0, j1 in difflib.SequenceMatcher(None, pt, text, autojunk=False).get_opcodes():
        if op in ("equal", "replace") and i1 - i0 == j1 - j0:
            for k in range(i1 - i0):
                lab[i0 + k] = text[j0 + k]
        elif op == "insert" and j1 - j0 == 1 and text[j0] in (text[j0 - 1: j0], text[j1: j1 + 1]):
            if i0:
                lab[i0 - 1] += text[j0]
            else:
                lead = text[j0]
        else:
            return None
    out, k = [], 0
    for c in pred:
        if is_tg(c):
            out.append((lead if k == 0 else "") + lab[k])
            k += 1
        else:
            out.append(c)
    return "".join(out)


def test_grams(n=6):
    """固定测试集（类林卷五、德行集图版）真值的全部 n 字串。同一叶书在别的图版里也可能出现（《德行集研究》
    书里影印的就是《俄藏》第 11 册那几叶），与这些字串重合的列一律不进训练。"""
    g = set()
    for name in ("leilin_test.jsonl", "dxj_test.jsonl"):
        p = C.DATA / "real" / name
        if p.exists():
            for r in map(json.loads, open(p, encoding="utf-8")):
                g |= {r["text"][i: i + n] for i in range(len(r["text"]) - n + 1)}
    return g


def write_refined():
    """known_cols_raw.jsonl（配上的全部列）→ known_cols.jsonl（字数对得上、与测试集不重合的列，训练用）。"""
    rows, out, grams, held = [json.loads(l) for l in open(RAW_JSONL, encoding="utf-8")], [], test_grams(), 0
    for r in rows:
        if any(r["text"][i: i + 6] in grams for i in range(len(r["text"]) - 5)):
            held += 1
            continue
        lab = refine(r["pred"], r["text"])
        if lab:
            out.append({**r, "text": lab, "transcript": r["text"]})
    print(f"与测试集重合、不进训练的 {held} 列")
    with open(C.DATA / "real" / "known_cols.jsonl", "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"字数对得上的 {len(out)}/{len(rows)} 列，{sum(len(r['transcript']) for r in out)} 字")


def sub_crop(crop, spans, scale, i0, i1):
    """按 CTC 帧把列裁到第 i0..i1-1 个字：上下边取相邻两字帧位的中点。"""
    def row(f):
        return (f * 8 + 4) / scale
    top = 0 if i0 == 0 else round(row((spans[i0 - 1][1] + spans[i0][0]) / 2))
    bot = crop.shape[0] if i1 == len(spans) else round(row((spans[i1 - 1][1] + spans[i1][0]) / 2))
    return crop[max(0, top): bot]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(C.WEIGHTS / "mixocr-v3.pt"))
    ap.add_argument("--only", default="", help="只做这些来源（逗号分隔，如 ezang11,zg1），调试用")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--refine", action="store_true", help="不重读，只从 known_cols_raw.jsonl 重写 known_cols.jsonl")
    args = ap.parse_args()
    if args.refine:
        return write_refined()
    import pymupdf
    dev = "cpu" if args.cpu else "cuda"
    model, charset = load(args.model)
    model = model.to(dev).eval()
    docs, idx = text_pool()
    print(f"录文 {len(docs)} 段，{sum(len(t) for *_, t in docs)} 字", flush=True)
    pages = defaultdict(list)
    for r in map(json.loads, open(BOXES, encoding="utf-8")):
        if r["cols"] and (not args.only or r["src"] in args.only.split(",")):
            pages[r["src"]].append(r)
    (OUT / "img").mkdir(parents=True, exist_ok=True)
    rows, stats, by_work = [], Counter(), Counter()
    for src, prs in pages.items():
        doc = pymupdf.open(prs[0]["pdf"])
        n0 = len(rows)
        for r in prs:
            g = page_gray(doc, r["page"])
            crops = [crop_column(g, b) for b in r["cols"]]
            for k, ((pred, spans, scale), crop) in enumerate(zip(read_spans(model, charset, crops, dev), crops)):
                stats["columns"] += 1
                if len(pred) < 6:
                    continue
                m = match(pred, docs, idx)
                if not m:
                    continue
                sim, i0, i1, text, work, tsrc = m
                part = crop if (i0 == 0 and i1 == len(pred)) else sub_crop(crop, spans, scale, i0, i1)
                if part.shape[0] < 2 * part.shape[1]:
                    continue
                stats["full" if part is crop else "partial"] += 1
                by_work[work] += len(text)
                name = f"{src}_p{r['page']:04d}_{k:02d}.png"
                cv2.imencode(".png", part)[1].tofile(str(OUT / "img" / name))
                rows.append({"path": f"known/img/{name}", "text": text, "source": "known", "work": work,
                             "text_source": tsrc, "src": src, "page": r["page"], "sim": round(sim, 3), "pred": pred[i0:i1]})
        print(f"{src}: 配上 {len(rows) - n0} 列", flush=True)
    with open(RAW_JSONL, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps({**stats, "kept": len(rows), "chars": sum(len(r["text"]) for r in rows),
                      "by_work": dict(by_work.most_common(20))}, ensure_ascii=False))
    write_refined()


if __name__ == "__main__":
    main()
