"""真实字形库（v3 起）：版刻、手写的单字图，合成训练行时按一定比例代替字体里的字形。

来源（都不随仓库发布；目录用 MIXOCR_EXTERNAL_RAW、MIXOCR_EZANG_DIR 指定，见 core/config.py）：
- 同音：Glyph Atlas（mkpoli/glyph-atlas，数据 CC BY-SA 4.0）把《同音》甲种本（Инв.207）、乙种本（Инв.208）
  的大字头定位到《俄藏黑水城文献》第 7 册的图版上。它的 000000NN.jpg 对应第 7 册 PDF 的第 NN 页，
  框坐标直接可用（需要与它同一套扫描的 PDF）。只取 quality=ok 的 8,474 个。
  按叶号留出：叶号个位是 3 的作测试、是 7 的作挑模型，甲乙两本同叶号一起留出（两本字序基本相同，
  这样留出的字在训练里没有同一叶的另一本的字形）。
- 草书：BabelStone 草书字表（荒川慎太郎 2016 等），mkpoli/tangut-input 把 108 个字的 210 个字形描成了轮廓，
  这里按轮廓画成图。

  cd mixocr && python -m core.glyphs      # 生成 data/real/glyphbank.pkl
"""
import csv
import gzip
import json
import pickle
import random

from collections import defaultdict

import cv2
import numpy as np

from . import config as C
from .preprocess import ink_map

BANK_PKL = C.DATA / "real" / "glyphbank.pkl"
EZANG_VOLUMES = {7: "13582113_", 8: "13484817_", 9: "13484818_", 10: "13484819_", 11: "13484820_"}   # 各册 PDF 文件名开头


def raw(*parts):
    """公开数据目录（MIXOCR_EXTERNAL_RAW）下的文件或目录。"""
    return C.require(C.EXTERNAL_RAW, "公开数据目录 MIXOCR_EXTERNAL_RAW").joinpath(*parts)


def ezang_pdf(vol):
    d = C.require(C.EZANG_DIR, "《俄藏黑水城文献》PDF 目录 MIXOCR_EZANG_DIR")
    hit = sorted(d.glob(EZANG_VOLUMES[vol] + "*.pdf")) or sorted(d.glob(f"*{vol}*.pdf"))
    if not hit:
        raise SystemExit(f"在 {d} 里找不到《俄藏黑水城文献》第 {vol} 册的 PDF")
    return hit[0]


def page_gray(doc, pno):
    """PDF 第 pno 页（从 1 起）的整页扫描灰度图。"""
    import pymupdf
    pix = pymupdf.Pixmap(doc, doc[pno - 1].get_images()[0][0])
    if pix.n > 1:
        pix = pymupdf.Pixmap(pymupdf.csGRAY, pix)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width).copy()


def GA():
    return raw("gh_glyph-atlas", "data", "tangut", "tongyin")


def tongyin_split(folio):
    d = int(folio) % 10
    return "test" if d == 3 else ("dev" if d == 7 else "train")


def _tsv(path):
    return list(csv.DictReader((l for l in open(path, encoding="utf-8") if not l.startswith("#")), delimiter="\t"))


def build_tongyin():
    import pymupdf
    doc = pymupdf.open(ezang_pdf(7))
    out = []
    for inv, ed in (("inv-207", "甲"), ("inv-208", "乙")):
        files = {r["page"]: int(r["file"].split(".")[0]) for r in _tsv(GA() / inv / "pages.tsv")}
        by_page = defaultdict(list)
        for r in _tsv(GA() / inv / "characters.tsv"):
            if r["quality"] == "ok":
                by_page[r["page"]].append(r)
        for page, rows in by_page.items():
            g = page_gray(doc, files[page])
            for r in rows:
                x, y, w, h = (int(r[k]) for k in "xywh")
                m = max(3, round(0.06 * max(w, h)))
                crop = g[max(0, y - m): y + h + m, max(0, x - m): x + w + m]
                if crop.size:
                    out.append({"img": crop, "char": r["char"], "src": f"tongyin-{ed}",
                                "where": f"{ed}{r['folio']}{r['side']}{r['column']}{r['position']}",
                                "split": tongyin_split(r["folio"])})
    return out


def _bezier(p0, p1, p2, p3, n=8):
    t = np.linspace(0, 1, n)[1:, None]
    return (1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * p1 + 3 * (1 - t) * t ** 2 * p2 + t ** 3 * p3


def render_outline(cmds, size=96, ascent=836):
    """[["M", x, y], ["C", ...], ["Z"]] 轮廓（1000 单位的 em，基线 0，向上为正）→ 白底黑字灰度图。按奇偶规则填充。"""
    polys, cur = [], []
    for c in cmds:
        op, v = c[0], [float(a) for a in c[1:]]
        if op == "M":
            if cur:
                polys.append(np.array(cur))
            cur = [tuple(v)]
        elif op == "L":
            cur.append(tuple(v))
        elif op == "C":
            p = [np.array(cur[-1])] + [np.array(v[k: k + 2]) for k in (0, 2, 4)]
            cur += [tuple(q) for q in _bezier(*p)]
        elif op == "Z" and cur:
            polys.append(np.array(cur))
            cur = []
    if cur:
        polys.append(np.array(cur))
    s = size / 1000.0
    mask = np.zeros((size, size), np.uint8)
    for p in polys:
        q = np.round(np.stack([p[:, 0] * s, (ascent - p[:, 1]) * s], 1) * 4).astype(np.int32)
        m = np.zeros((size, size), np.uint8)
        cv2.fillPoly(m, [q], 255, lineType=cv2.LINE_AA, shift=2)
        mask = np.where(m > 127, 255 - mask, mask)
    return 255 - mask


def build_cursive():
    out = []
    for r in json.loads(gzip.decompress(raw("gh_tangut-input", "data", "cursive", "forms.json.gz").read_bytes()))["forms"]:
        if r.get("outline") and r.get("char"):
            out.append({"img": render_outline(r["outline"]), "char": r["char"], "src": "cursive",
                        "where": r.get("source", ""), "split": "train"})
    return out


def build():
    items = build_tongyin() + build_cursive()
    BANK_PKL.parent.mkdir(parents=True, exist_ok=True)
    pickle.dump(items, open(BANK_PKL, "wb"))
    return items


def glyph_ink(gray):
    """单字图 → 0–1 墨迹。图版照片纸色深、字又大，整图的分位数会把墨当成底色（变成灰方块），
    所以底色取四边像素的中位数，墨色取 2% 分位；再把与底色相差不到三成的纸纹去掉。"""
    g = gray.astype(np.float32)
    border = np.concatenate([g[:2].ravel(), g[-2:].ravel(), g[:, :2].ravel(), g[:, -2:].ravel()])
    bg, ink = np.median(border), np.percentile(g, 2)
    if bg - ink < 20:                                               # 没有对比度：空白或整块污渍
        return np.zeros_like(g)
    x = (bg - g) / (bg - ink)
    x = np.clip((x - 0.3) / 0.6, 0, 1)
    n, lab, stats, _ = cv2.connectedComponentsWithStats((x > 0.3).astype(np.uint8))
    for k in range(1, n):                                           # 贴着框边的大块（邻字、污渍）去掉
        x0, y0, w, h, area = stats[k]
        touches = x0 == 0 or y0 == 0 or x0 + w == g.shape[1] or y0 + h == g.shape[0]
        if touches and area < 0.04 * g.size:
            x[lab == k] = 0
    return x


class GlyphBank:
    """训练用字形库：只含 split=train 的字形。ink(ch) 给出与 synth.glyph 同格式的墨迹图（BASE 字号）。"""

    def __init__(self, charset, base, splits=("train",)):
        cs = set(charset)
        self.base = base
        self.by_char = defaultdict(list)
        self.by_src = defaultdict(list)
        for it in pickle.load(open(BANK_PKL, "rb")):
            if it["split"] in splits and it["char"] in cs:
                self.by_char[it["char"]].append(it)
                self.by_src[it["src"]].append(it["char"])
        self.chars = list(self.by_char)
        self._cache = {}

    def __contains__(self, ch):
        return ch in self.by_char

    def ink(self, ch, r, src=None):
        """→ (墨迹 0–255 float32, dx, dy, adv)，坐标约定同 synth.glyph：dx、dy 是墨迹左上角相对笔位和基线的偏移。"""
        cands = self.by_char.get(ch)
        if not cands:
            return None
        if src:
            cands = [c for c in cands if c["src"].startswith(src)] or cands
        it = r.choice(cands)
        key = id(it)
        if key not in self._cache:
            x = glyph_ink(it["img"])
            ys, xs = np.nonzero(x > 0.3)
            if len(ys) < 8 or x.mean() > 0.45:                       # 墨占一半以上的是污渍或过暗的图版
                self._cache[key] = None
            else:
                self._cache[key] = x[ys.min(): ys.max() + 1, xs.min(): xs.max() + 1]
        x = self._cache[key]
        if x is None:
            return None
        side = self.base * r.uniform(0.80, 0.92)                    # 字形墨迹框的长边，与字体里的西夏字相当
        s = side / max(x.shape)
        g = cv2.resize(x, (max(2, round(x.shape[1] * s)), max(2, round(x.shape[0] * s))),
                       interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
        g = np.clip(g, 0, 1) * 255.0
        h, w = g.shape
        dx = (self.base - w) / 2
        dy = -(0.372 * self.base + h / 2)                           # 墨迹框中心在基线上 0.372 em（Noto 西夏字的位置）
        return g.astype(np.float32), dx, dy, float(self.base)


if __name__ == "__main__":
    items = build()
    from collections import Counter
    print(len(items), Counter((i["src"], i["split"]) for i in items))
    print("不同字", len({i["char"] for i in items}), "训练集不同字", len({i["char"] for i in items if i["split"] == "train"}))
