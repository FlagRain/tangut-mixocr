"""v3 新增的评测集，存到 data/eval/<name>.pkl，格式同 run/build_evalsets.py：(模型输入, 长度, 参考, 掩码或 None)。
名字以 _v 结尾的是竖排列，模型输入是 H×96。

fb_test       网站反馈行中编号 ≡ 0 (mod 5) 的 60 行（core.real.feedback_rows），全文计分
tongyin_dev   《同音》甲乙种本叶号个位为 7 的大字头（Glyph Atlas 定位，第 7 册图版），单字；挑模型用
tongyin_test  叶号个位为 3 的大字头，单字；只报告
synth_v       合成竖排列 600 条：只用字体（不用真实字形库），两成仿手写，一半加刻本质感；挑模型用
strokes       mkpoli/tangut-strokes 的 test 部分里 label=answer 的鼠标手写单字（现代人临摹），只报告
or12380_v     BabelStone 整理的大英图书馆藏三件西夏文写本（Or.12380/3495、3910、3911）的逐列真值，竖排手写；只报告
leilin_v      《类林》（《俄藏黑水城文献》第 11 册）留出的卷的真实刻本列，真值是 Jacques 数据库对应的行；只报告
              （由 run/build_leilin.py 生成）

数据目录（MIXOCR_EXTERNAL_RAW、MIXOCR_FEEDBACK 等）见 core/config.py；字形库要先用 python -m core.glyphs 建好。

  python mixocr/run/build_evalsets_v3.py [--only fb_test,synth_v]
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np

from core import config as C
from core import charset as CS
from core.columns import detect_boxes
from core.glyphs import BANK_PKL, raw
from core.preprocess import ink_map, to_input, to_input_v
from core.real import feedback_image, feedback_rows
from core.synth import Synth, is_tg

OUT = C.DATA / "eval"


def prep(gray):
    return to_input(ink_map(gray))


def fb_test():
    cs = set(CS.load())
    out = []
    for row in feedback_rows("test"):
        g = feedback_image(row)
        ref = " ".join("".join(c for c in row["text"] if c in cs or c == " ").split())
        if g is not None and ref:
            x, w = prep(g)
            out.append((x, w, ref, None))
    return out


def tongyin(split):
    out = []
    for it in pickle.load(open(BANK_PKL, "rb")):
        if it["src"].startswith("tongyin") and it["split"] == split:
            x, w = prep(it["img"])
            out.append((x, w, it["char"], "1"))
    return out


def synth_v():
    syn = Synth(CS.load()[1:], seed=20261130, p_hand=0.2, p_wood_v=0.5)
    out = []
    while len(out) < 600:
        x, h, lab, _ = syn.sample(vertical=True)
        out.append((x, h, lab, None))
    return out


def strokes():
    d = raw("hf_tangut-strokes")
    test = set(json.load(open(d / "split.json", encoding="utf-8"))["test"])
    out = []
    for line in open(d / "tangut-strokes.jsonl", encoding="utf-8"):
        r = json.loads(line)
        if r["id"] not in test or r.get("label") != "answer":
            continue
        S = 192
        img = np.full((S, S), 255, np.uint8)
        for st in r["strokes"]:
            pts = np.round(np.array(st) * (S - 24) + 12).astype(np.int32)
            if len(pts) == 1:
                cv2.circle(img, tuple(pts[0]), 3, 0, -1)
            else:
                cv2.polylines(img, [pts], False, 0, 7, lineType=cv2.LINE_AA)
        x, w = prep(img)
        out.append((x, w, r["char"], "1"))
    return out


def or12380_columns(pid):
    """BabelStone 页面的逐字表 → {列号: [(位置, 字)]}。□ 是无法辨认的字。"""
    import re
    t = open(raw("babelstone", "or12380", f"Or_12380_{pid}.html"), encoding="utf-8").read()
    cols = {}
    for row in re.findall(r"<tr>(.*?)</tr>", t, re.S):
        pos = re.search(r'<td class="sl">(\d\d):(\d\d)([ab]?)</td>', row)
        ch = re.search(r'<td class="sl (?:tangut|han) big"[^>]*>([^<]+)</td>', row)
        if pos and ch:
            cols.setdefault(pos.group(1), []).append((int(pos.group(2)), pos.group(3), ch.group(1).strip()))
    out = {}
    for c, rows in cols.items():
        # 双行小字（08a 09a / 08b 09b）按自上而下的行序排：同一行先右（a）后左（b），因为模型只能自上而下读
        rows.sort(key=lambda r: (r[0] - (rows_a_start(rows, r) if r[1] else 0), r[1]))
        out[c] = [ch for *_, ch in rows]
    return out


def rows_a_start(rows, r):
    """b 行的位置号接着 a 行往下编（08a 09a 08b 09b），换算成与 a 行对齐的行号偏移。"""
    if r[1] != "b":
        return 0
    a = sorted(p for p, s, _ in rows if s == "a")
    b = sorted(p for p, s, _ in rows if s == "b")
    return b[0] - a[0] if a and b else 0


def or12380_v():
    out = []
    for pid in ("3495", "3910", "3911"):
        cols = or12380_columns(pid)
        g = cv2.imdecode(np.fromfile(str(raw("babelstone", "or12380", f"Or_12380_{pid}.jpg")), np.uint8),
                         cv2.IMREAD_GRAYSCALE)
        big = cv2.resize(g, (g.shape[1] * 3, g.shape[0] * 3), interpolation=cv2.INTER_CUBIC)
        boxes = []
        for b in detect_boxes(big):
            x0, y0, x1, y1 = (v / 3 for v in b)
            if y1 - y0 > 2 * (x1 - x0) and y1 - y0 > 0.25 * g.shape[0]:
                boxes.append([int(x0), int(y0), int(x1), int(y1)])
        boxes.sort(key=lambda b: -(b[0] + b[2]))                     # 自右向左
        keys = sorted(cols)
        if len(boxes) != len(keys):
            print(f"  Or.12380/{pid}: 检测到 {len(boxes)} 列，真值 {len(keys)} 列，跳过", flush=True)
            continue
        for (x0, y0, x1, y1), k in zip(boxes, keys):
            m = max(2, (x1 - x0) // 10)
            crop = g[max(0, y0 - m): y1 + m, max(0, x0 - m): x1 + m]
            ref = "".join(cols[k])
            mask = "".join("0" if c == "□" else "1" for c in ref)
            x, h = to_input_v(ink_map(crop))
            out.append((x, h, ref, mask))
    return out


SETS = {"fb_test": fb_test, "tongyin_dev": lambda: tongyin("dev"), "tongyin_test": lambda: tongyin("test"),
        "synth_v": synth_v, "strokes": strokes, "or12380_v": or12380_v}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for name, fn in SETS.items():
        if args.only and name not in args.only.split(","):
            continue
        items = fn()
        pickle.dump(items, open(OUT / f"{name}.pkl", "wb"))
        n_tg = sum(sum(is_tg(c) for c in ref) for _, _, ref, _ in items)
        print(f"{name}: {len(items)} 条，西夏字 {n_tg}", flush=True)
