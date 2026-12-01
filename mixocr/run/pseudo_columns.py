"""未标注古籍图版的竖排列伪标签（v3 起）：《俄藏黑水城文献》第 7–11 册（MIXOCR_EZANG_DIR）、
《中国藏西夏文献》1–20 册（MIXOCR_ZG_DIR）。

  python mixocr/run/pseudo_columns.py detect [--every 3]                         # 检测列框（CPU），缓存到 data/real/pseudo/boxes.jsonl，可中断续跑
  python mixocr/run/pseudo_columns.py label --model mixocr/runs/v3a/best.pt      # 用模型读各列，只留高置信度的，写 data/real/pseudo_cols.jsonl

不用的页：第 7 册《同音》甲乙种本的图版（第 38–96 页，同音字头是评测集）、第 11 册《类林》卷三至卷六（已按录文
配好真值，卷五是测试集）。置信度：CTC 逐帧取最大概率，每个输出字取它那几帧里的最大值；一列的最低字置信度和
平均置信度都要过线。阈值用《类林》训练卷（有真值）校准，见 --calibrate。
"""
import argparse
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
import torch

from core import config as C
from core.columns import detect_boxes, merge_columns
from core.glyphs import ezang_pdf, page_gray
from core.model import load
from core.preprocess import batch_v, ink_map, to_input_v
from core.synth import is_tg

OUT = C.DATA / "real" / "pseudo"
BOXES = OUT / "boxes.jsonl"
SKIP = {"ezang7": range(38, 97), "ezang11": range(222 + 24, 284 + 24)}


def sources(every):
    for v in (7, 8, 9, 10, 11):
        yield f"ezang{v}", ezang_pdf(v), 1
    if not C.ZG_DIR:                                                 # 没有《中国藏西夏文献》就只做《俄藏》
        return
    for f in sorted(C.ZG_DIR.glob("*.pdf"), key=lambda f: int(re.findall(r"(\d+)\.pdf", f.name)[0])):
        yield "zg" + re.findall(r"(\d+)\.pdf", f.name)[0], f, every


def detect(args):
    import pymupdf
    done = set()
    if BOXES.exists():
        done = {(r["src"], r["page"]) for r in map(json.loads, open(BOXES, encoding="utf-8"))}
    OUT.mkdir(parents=True, exist_ok=True)
    fh = open(BOXES, "a", encoding="utf-8")
    for src, pdf, every in sources(args.every):
        doc = pymupdf.open(pdf)
        n = 0
        for pno in range(1, doc.page_count + 1, every):
            if (src, pno) in done or pno in SKIP.get(src, ()):
                continue
            try:
                g = page_gray(doc, pno)
            except Exception:                                        # 没有内嵌图像的页
                continue
            boxes = [b for b in detect_boxes(g, args.threads) if b[3] - b[1] > 1.5 * (b[2] - b[0])]
            cols = [b for b in merge_columns(boxes) if b[3] - b[1] > 2.5 * (b[2] - b[0]) and b[3] - b[1] > 0.05 * g.shape[0]]
            fh.write(json.dumps({"src": src, "pdf": str(pdf), "page": pno, "shape": g.shape, "cols": cols}) + "\n")
            fh.flush()
            n += 1
        print(f"{src}: {n} 页", flush=True)


@torch.no_grad()
def read_conf(model, charset, crops, dev, bs=16):
    """→ [(字串, [每字置信度])]。"""
    xs = [to_input_v(ink_map(c)) for c in crops]
    out = []
    for k in range(0, len(xs), bs):
        t, hs = batch_v([x for x, _ in xs[k: k + bs]])
        lg, ln = model(t.to(dev), hs, vertical=True)
        p = lg.float().softmax(-1).cpu().numpy()                    # T×B×C
        for b, n in enumerate(ln.tolist()):
            best = p[:n, b].argmax(-1)
            conf = p[:n, b].max(-1)
            s, c, prev = [], [], 0
            for t_, k_ in enumerate(best):
                if k_ and k_ != prev:
                    s.append(charset[k_])
                    c.append(conf[t_])
                elif k_ and k_ == prev:
                    c[-1] = max(c[-1], conf[t_])
                prev = k_
            out.append(("".join(s), c))
    return out


def crop_column(g, b):
    x0, y0, x1, y1 = b
    m = max(2, (x1 - x0) // 12)
    return g[max(0, y0 - m): y1 + m, max(0, x0 - m): x1 + m]


def keep(text, conf, args):
    if len(text) < args.min_len or not conf:
        return False
    if sum(is_tg(c) for c in text) < 0.9 * len(text):
        return False
    return min(conf) >= args.min_char and float(np.mean(conf)) >= args.min_mean


def label(args):
    import pymupdf
    dev = "cpu" if args.cpu else "cuda"
    model, charset = load(args.model)
    model = model.to(dev).eval()
    by_src = defaultdict(list)
    for r in map(json.loads, open(BOXES, encoding="utf-8")):
        if r["cols"]:
            by_src[r["src"]].append(r)
    (OUT / "img").mkdir(parents=True, exist_ok=True)
    rows, stats = [], defaultdict(int)
    rnd = random.Random(0)
    known = set()                                                    # 已按录文配好真值的列不再做伪标签
    kp = C.DATA / "real" / "known_cols_raw.jsonl"
    if kp.exists():
        for r in map(json.loads, open(kp, encoding="utf-8")):
            known.add(Path(r["path"]).stem)
    for src, pages in by_src.items():
        doc = pymupdf.open(pages[0]["pdf"])
        kept = []
        for r in pages:
            g = page_gray(doc, r["page"])
            crops = [crop_column(g, b) for b in r["cols"]]
            for k, ((text, conf), crop, b) in enumerate(zip(read_conf(model, charset, crops, dev), crops, r["cols"])):
                stats["columns"] += 1
                if f"{src}_p{r['page']:04d}_{k:02d}" in known:
                    stats["known"] += 1
                    continue
                if keep(text, conf, args):
                    kept.append((r["page"], k, text, crop, b, float(np.mean(conf))))
        rnd.shuffle(kept)
        for page, k, text, crop, b, mc in kept[: args.cap]:
            name = f"{src}_p{page:04d}_{k:02d}.png"
            cv2.imencode(".png", crop)[1].tofile(str(OUT / "img" / name))
            rows.append({"path": f"pseudo/img/{name}", "text": text, "source": "pseudo_" + re.sub(r"\d+$", "", src),
                         "src": src, "page": page, "box": b, "conf": round(mc, 4)})
        stats["kept"] += min(len(kept), args.cap)
        print(f"{src}: {len(kept)} 列过线，留 {min(len(kept), args.cap)}", flush=True)
    with open(C.DATA / "real" / "pseudo_cols.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps({**stats, "chars": sum(len(r["text"]) for r in rows)}, ensure_ascii=False))


def calibrate(args):
    """在《类林》训练卷的已配对列上，看不同阈值下伪标签（模型读出的字）的逐字正确率和留下的比例。"""
    import difflib
    dev = "cpu" if args.cpu else "cuda"
    model, charset = load(args.model)
    model = model.to(dev).eval()
    rows = [json.loads(l) for l in open(C.DATA / "real" / "leilin_cols.jsonl", encoding="utf-8")]
    crops = [cv2.imdecode(np.fromfile(str(C.DATA / "real" / r["path"]), np.uint8), cv2.IMREAD_GRAYSCALE) for r in rows]
    res = read_conf(model, charset, crops, dev)
    for mm in (0.80, 0.85, 0.90, 0.93, 0.95, 0.97):
        for mc in (0.3, 0.5, 0.6, 0.7):
            sel = [(r["text"], t) for r, (t, c) in zip(rows, res)
                   if c and len(t) >= 4 and min(c) >= mc and np.mean(c) >= mm]
            if not sel:
                continue
            n = sum(len(a) for a, _ in sel)
            ok = sum(sum(bl.size for bl in difflib.SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks())
                     for a, b in sel)
            exact = sum(a == b for a, b in sel)
            print(f"mean≥{mm:.2f} min≥{mc:.1f}: 留 {len(sel)}/{len(rows)} 列，逐字一致 {ok / n:.4f}，整列全对 {exact / len(sel):.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("detect", "label", "calibrate"))
    ap.add_argument("--every", type=int, default=3, help="《中国藏西夏文献》每几页取一页")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--model", default=str(C.WEIGHTS / "mixocr-v3.pt"))
    ap.add_argument("--min-mean", type=float, default=0.93)
    ap.add_argument("--min-char", type=float, default=0.6)
    ap.add_argument("--min-len", type=int, default=4)
    ap.add_argument("--cap", type=int, default=1500, help="每册最多留几列")
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()
    {"detect": detect, "label": label, "calibrate": calibrate}[args.cmd](args)
