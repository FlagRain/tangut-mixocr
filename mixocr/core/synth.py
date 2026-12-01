"""在线合成夏汉混排行：先按版式生成文字，再逐字排版，最后加扫描退化。

版式（权重见 TEMPLATES）：
  zh_tg     汉文正文中夹西夏字（可带引号、书名号、括号）
  tg_punct  西夏文录文行：西夏字 + 汉文标点 + 注码，偶尔带汉文标签或括注；v2 起四成直接取外部录文
            （data/textbank/tg_ext.txt，带原有标点）的一段
  mixed     讲义 PDF 文字层里的真实混排行
  zh        纯汉文正文，带数字、页码、注码
  gloss     字典式释义：西夏字 + 拟音 + 汉字释义
  tg_rand   均匀随机的西夏字，保证 5,878 个字都有曝光
  short     只有 1–3 个字的短行（字头、页眉、孤立字）
每行固定一套西夏字体、一套汉字字体、一套拉丁字体，与书籍排版一致。
v2 起另有 p_hand 的行把西夏字逐字随机变形（旋转、错切、伸缩、局部扭曲、笔画粗细、字距与基线抖动），
模仿老论文里作者手写的西夏字；汉字和拉丁字不变形。
"""
import io
import json
import pickle
import random
import unicodedata
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import config as C
from .preprocess import ink_map, to_input, to_input_v

BASE = 48            # 排版时的字号（像素）

TEMPLATES = {"zh_tg": 30, "tg_punct": 22, "mixed": 8, "zh": 15, "gloss": 10, "tg_rand": 15, "short": 5}
CJK_PUNCT_TG = "，。：；、，，。"
FOOTNOTE_CIRCLED = "①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯⑰⑱⑲⑳"
SUP_DIGITS = "⁰¹²³⁴⁵⁶⁷⁸⁹"


def is_tg(ch):
    return 0x17000 <= ord(ch) <= 0x18DFF


def is_han(ch):
    cp = ord(ch)
    return 0x3400 <= cp <= 0x9FFF or 0xF900 <= cp <= 0xFAFF or 0x20000 <= cp <= 0x323AF


def is_fullwidth(ch):
    return is_tg(ch) or is_han(ch) or 0x3000 <= ord(ch) <= 0x303F or 0xFF00 <= ord(ch) <= 0xFFEF \
        or ch in "“”‘’…—①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯⑰⑱⑲⑳"


# ---------------------------------------------------------------- 字体
def _cmaps():
    path = C.DATA / "font_cmaps.pkl"
    key = sorted((n, str(p), i) for n, (p, i, _) in C.FONTS.items())
    if path.exists():
        cached = pickle.loads(path.read_bytes())
        if isinstance(cached, dict) and cached.get("key") == key:
            return cached["cmaps"]
    from fontTools.ttLib import TTFont
    out = {}
    for name, (p, idx, _) in C.FONTS.items():
        f = TTFont(str(p), fontNumber=idx, lazy=True)
        out[name] = frozenset(chr(c) for c in f.getBestCmap())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps({"key": key, "cmaps": out}))
    return out


CMAPS = _cmaps()


@lru_cache(maxsize=64)
def font(name, px=BASE):
    p, idx, inst = C.FONTS[name]
    f = ImageFont.truetype(str(p), px, index=idx)
    if inst is not None:
        f.set_variation_by_name(inst)
    return f


@lru_cache(maxsize=60000)
def glyph(ch, name):
    """单字在 BASE 字号下的墨迹图（0–255，墨迹为高值）、相对基线的左上角偏移、步进宽度。"""
    f = font(name)
    adv = f.getlength(ch)
    w = BASE * 3
    img = Image.new("L", (w, w), 0)
    ImageDraw.Draw(img).text((BASE, 2 * BASE), ch, font=f, fill=255, anchor="ls")
    a = np.asarray(img)
    ys, xs = np.nonzero(a > 20)
    if len(ys) == 0:
        return None, 0, 0, adv
    a = a[ys.min(): ys.max() + 1, xs.min(): xs.max() + 1]
    return a, xs.min() - BASE, ys.min() - 2 * BASE, adv


def pick_font(ch, preferred, pool):
    if preferred in CMAPS and ch in CMAPS[preferred]:
        return preferred
    for n in pool:
        if n in CMAPS and ch in CMAPS[n]:
            return n
    return None


# ---------------------------------------------------------------- 文本
class TextSource:
    def __init__(self, charset, ext=True):
        """文本库、字表 TSV、释义表都是可选的：缺了就用字表里的随机字代替，相应版式自动关闭。
        ext=False：不用 v2 的外部录文（tg_ext.txt）与 open-tangut 词表（lexicon_ext.tsv）。"""
        tb = C.TEXTBANK

        def lines(name):
            p = tb / name
            return [l for l in p.read_text(encoding="utf-8").splitlines() if l] if p.exists() else []
        self.zh, self.tg, self.mixed = lines("zh.txt"), lines("tg.txt"), lines("mixed.txt")
        cs = set(charset)
        self.charset = cs
        self.tg_chars = [c for c in charset if is_tg(c)]
        self.han_chars = [c for c in charset if is_han(c)]
        self.tg_ext = lines("tg_ext.txt") if ext else []              # 外部录文（带原有标点），v2 起
        self.tg_natural = "".join(ch for s in self.tg + self.mixed + self.tg_ext for ch in s if is_tg(ch))
        self.gloss = []
        if C.TANGUT_TSV and C.TANGUT_TSV.exists():
            for line in open(C.TANGUT_TSV, encoding="utf-8"):
                p = line.rstrip("\n").split("\t")
                if len(p) >= 6 and len(p[1]) == 1 and is_tg(p[1]):
                    self.gloss.append((p[1], [x for x in (p[2], p[5]) if x]))
        self.lexicon = []
        if C.LEXICON and C.LEXICON.exists():
            for line in open(C.LEXICON, encoding="utf-8"):
                r = json.loads(line)
                if r.get("source_text") and r.get("target_text") and r.get("category", "lexicon") == "lexicon":
                    s, t = r["source_text"], r["target_text"]
                    if all(is_tg(c) for c in s) and len(t) <= 12:
                        self.lexicon.append((s, t))
        lx = tb / "lexicon_ext.tsv"                                  # open-tangut 词表，v2 起
        if ext and lx.exists():
            for line in open(lx, encoding="utf-8"):
                p = line.rstrip("\n").split("\t")
                if len(p) == 2 and p[0] and p[1]:
                    self.lexicon.append((p[0], p[1]))
        self.templates = {k: w for k, w in TEMPLATES.items()
                          if not (k == "mixed" and not self.mixed) and not (k == "gloss" and not self.gloss)}

    def zh_chunk(self, r, lo, hi):
        n = r.randint(lo, hi)
        if not self.zh:                                              # 没有文本库：随机常用字
            return "".join(r.choice(self.han_chars[:3500]) for _ in range(n))
        s = r.choice(self.zh)
        if len(s) > n:
            a = r.randint(0, len(s) - n)
            s = s[a: a + n]
        if r.random() < 0.15:                                        # 混入罕用字
            s = "".join(r.choice(self.han_chars) if is_han(c) and r.random() < 0.3 else c for c in s)
        return s

    def tg_run(self, r, lo, hi):
        n = r.randint(lo, hi)
        if r.random() < 0.5 and len(self.tg_natural) > n:
            a = r.randint(0, len(self.tg_natural) - n)
            return self.tg_natural[a: a + n]
        return "".join(r.choice(self.tg_chars) for _ in range(n))

    def tg_text(self, r, lo, hi):
        """外部录文的一段，保留原有标点：西夏字按 tg 排，其余按 han 排。"""
        s = r.choice(self.tg_ext)
        n = r.randint(lo, hi)
        if len(s) > n:
            a = r.randint(0, len(s) - n)
            s = s[a: a + n]
        segs = []
        for ch in s:
            k = "tg" if is_tg(ch) else "han"
            if segs and segs[-1][1] == k:
                segs[-1] = (segs[-1][0] + ch, k)
            else:
                segs.append((ch, k))
        return segs

    def footnote(self, r):
        k = r.random()
        n = r.randint(1, 40)
        if k < 0.45:
            return f"[{n}]", False
        if k < 0.7:
            return FOOTNOTE_CIRCLED[n % 20], r.random() < 0.6
        if k < 0.85:
            return "".join(SUP_DIGITS[int(d)] for d in str(n)), True
        return str(n), True                                             # 上标形式的普通数字

    # 返回 [(text, kind)]，kind ∈ tg / han / lat / sup（上标小字）
    def make(self, r):
        t = r.choices(list(self.templates), weights=list(self.templates.values()))[0]
        segs = getattr(self, "_" + t)(r)
        out = []
        for s, k in segs:
            s = "".join(ch for ch in s if ch in self.charset or ch == " ")
            if s:
                out.append((s, k))
        return out, t

    def _wrap(self, r, s):
        k = r.random()
        if k < 0.6:
            return [(s, "tg")]
        a, b = r.choice(["“”", "《》", "（）", "「」", "[]", "()"])
        kind = "lat" if a in "[(" else "han"
        return [(a, kind), (s, "tg"), (b, kind)]

    def _zh_tg(self, r):
        base = self.zh_chunk(r, 8, 32)
        cuts = sorted(r.sample(range(len(base) + 1), min(len(base) + 1, r.randint(1, 3))))
        segs, prev = [], 0
        for c in cuts:
            segs.append((base[prev:c], "han"))
            segs += self._wrap(r, self.tg_run(r, 1, 6))
            if r.random() < 0.3:
                segs.append((r.choice("，、：/"), "han"))
                if r.random() < 0.5:
                    segs.append((self.zh_chunk(r, 1, 4), "han"))
            prev = c
        segs.append((base[prev:], "han"))
        if r.random() < 0.25:
            fn, sup = self.footnote(r)
            segs.insert(r.randint(1, len(segs)), (fn, "sup" if sup else "lat"))
        return segs

    def _tg_punct(self, r):
        segs = []
        if r.random() < 0.15:
            segs.append((r.choice(["西夏文本：", "夏译：", "原文：", "汉文本：", "译文："]), "han"))
        if self.tg_ext and r.random() < 0.4:
            body = self.tg_text(r, 6, 32)
            if r.random() < 0.25:
                fn, sup = self.footnote(r)
                body.insert(r.randint(1, len(body)), (fn, "sup" if sup else "lat"))
            return segs + body
        if r.random() < 0.2:
            segs.append(("“", "han"))
        for _ in range(r.randint(1, 4)):
            segs.append((self.tg_run(r, 2, 10), "tg"))
            if r.random() < 0.3:
                fn, sup = self.footnote(r)
                segs.append((fn, "sup" if sup else "lat"))
            segs.append((r.choice(CJK_PUNCT_TG) if r.random() < 0.85 else r.choice("“”：？！"), "han"))
            if r.random() < 0.25:
                segs.append((" " * r.randint(1, 2), "lat"))
        if r.random() < 0.15:
            segs.append(("（" + self.zh_chunk(r, 3, 12), "han"))
        return segs

    def _mixed(self, r):
        s = r.choice(self.mixed)
        n = r.randint(6, 40)
        if len(s) > n:
            a = r.randint(0, len(s) - n)
            s = s[a: a + n]
        return [(s, "auto")]

    def _zh(self, r):
        segs = [(self.zh_chunk(r, 6, 34), "han")]
        k = r.random()
        if k < 0.15:
            a = r.randint(1, 600)
            segs.insert(0, (f"第{a}页（{r.randint(1000, 5999)}~{r.randint(1000, 5999)}）", "han"))
        elif k < 0.35:
            fn, sup = self.footnote(r)
            segs.insert(r.randint(0, 1), (fn, "sup" if sup else "lat"))
        return segs

    def _gloss(self, r):
        segs = []
        for _ in range(r.randint(1, 3)):
            k = r.random()
            if k < 0.45 and self.lexicon:
                s, t = r.choice(self.lexicon)
                segs += [(s, "tg"), (r.choice(["，", " ", "/", "：", "　"]), "han"), (t, "han")]
            else:
                ch, roms = r.choice(self.gloss)
                rom = unicodedata.normalize("NFC", r.choice(roms))
                segs += [(ch, "tg"), (" ", "lat"), (rom, "lat")]
                if r.random() < 0.5 and self.lexicon:
                    segs += [(" ", "lat"), (r.choice(self.lexicon)[1], "han")]
            segs.append((r.choice(["；", "。", "  ", "，"]), "han"))
        return segs

    def _short(self, r):
        if r.random() < 0.7:
            return [(self.tg_run(r, 1, 3), "tg")]
        return [(self.zh_chunk(r, 1, 3), "han")]

    def _tg_rand(self, r):
        n = r.randint(4, 24)
        s = "".join(r.choice(self.tg_chars) for _ in range(n))
        if r.random() < 0.3:
            s = "".join(c + (r.choice("，。、") if r.random() < 0.12 else "") for c in s)
        return [(s, "tg")]

    # ---- 竖排（v3 起）：古籍刻本、写本的一列。只有西夏字和汉字，不排拉丁字母
    def make_v(self, r):
        t = r.choices(list(TEMPLATES_V), weights=list(TEMPLATES_V.values()))[0]
        segs = getattr(self, "_" + t)(r)
        out = [("".join(ch for ch in s if ch in self.charset), k) for s, k in segs]
        return [(s, k) for s, k in out if s], t

    def _v_tg(self, r):
        s = self.tg_run(r, 3, 28) if not self.tg_ext or r.random() < 0.4 else \
            "".join(s for s, k in self.tg_text(r, 3, 28) if k == "tg")
        if r.random() < 0.12:                                        # 刻本里偶见的句读小圈
            s = "".join(c + ("。" if r.random() < 0.12 else "") for c in s)
        return [(s, "tg")]

    def _v_rand(self, r):
        return [("".join(r.choice(self.tg_chars) for _ in range(r.randint(3, 20))), "tg")]

    def _v_mixed(self, r):
        segs = []
        for _ in range(r.randint(1, 3)):
            segs.append((self.zh_chunk(r, 1, 8), "han"))
            segs.append((self.tg_run(r, 1, 6), "tg"))
        return segs

    def _v_zh(self, r):
        return [(self.zh_chunk(r, 3, 20), "han")]

    def _v_short(self, r):
        return [(self.tg_run(r, 1, 3), "tg")]


TEMPLATES_V = {"v_tg": 55, "v_rand": 20, "v_mixed": 8, "v_zh": 5, "v_short": 12}


# ---------------------------------------------------------------- 排版
def _weighted(r, d):
    return r.choices(list(d), weights=list(d.values()))[0]


def handify(g, r, stroke=0, strength=1.0):
    """单字随机变形，模仿手写：旋转、错切、横竖伸缩、平滑的局部扭曲；stroke（整行一致）+1 加粗、−1 变细。
    strength 把旋转、错切、伸缩偏离和扭曲幅度按比例放大（论文的形变强度探针用；训练恒为 1，随机数用法不变）。
    返回 (新墨迹图, 左上角位移)。"""
    h, w = g.shape
    pad = max(h, w) // 6 + 2
    g = cv2.copyMakeBorder(g, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    H, W = g.shape
    M = cv2.getRotationMatrix2D((W / 2, H / 2), r.uniform(-4, 4) * strength, 1.0)
    M[0, 1] += r.uniform(-0.12, 0.12) * strength
    M[0] *= 1 + (r.uniform(0.88, 1.1) - 1) * strength
    M[1] *= 1 + (r.uniform(0.88, 1.1) - 1) * strength
    g = cv2.warpAffine(g, M, (W, H), flags=cv2.INTER_LINEAR, borderValue=0)
    rng = np.random.default_rng(r.getrandbits(32))
    amp = r.uniform(0.8, 2.0) * BASE / 48 * strength
    xs, ys = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    d = [cv2.resize(rng.normal(0, 1, (5, 5)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC) * amp
         for _ in range(2)]
    g = cv2.remap(g, xs + d[0], ys + d[1], cv2.INTER_LINEAR, borderValue=0)
    if stroke > 0:
        g = cv2.dilate(g, np.ones((2, 2), np.uint8))
    elif stroke < 0:
        g = cv2.erode(g, np.ones((2, 2), np.uint8))
    yy, xx = np.nonzero(g > 20)
    if len(yy) == 0:
        return None, 0, 0
    return g[yy.min(): yy.max() + 1, xx.min(): xx.max() + 1], xx.min() - pad, yy.min() - pad


def _bank_glyph(ch, r, bank, bank_rate, bank_src):
    """真实字形库里有这个字、且按 bank_rate 抽中时，返回库里的一个字形（格式同 glyph）。"""
    if bank is None or not bank_rate or ch not in bank or r.random() >= bank_rate:
        return None
    return bank.ink(ch, r, bank_src)


def layout(segs, r, fonts=None, hand=False, tg_fonts=None, hand_strength=1.0, bank=None, bank_rate=0.0,
           bank_src=None):
    """segs → (白底黑字的 uint8 图, 标签字串)。逐字排版，不依赖字体的字距表。hand：西夏字逐字随机变形。
    tg_fonts：可选的西夏字体池（默认 C.TANGUT_FONTS；消融实验的 F 因素用它去掉文海体）。
    bank：真实字形库（core.glyphs.GlyphBank），西夏字按 bank_rate 换成库里的版刻或草书字形（v3 起）。"""
    tg_f = fonts["tg"] if fonts else r.choice(tg_fonts or C.TANGUT_FONTS)
    han_f = fonts["han"] if fonts else _weighted(r, C.HAN_FONTS)
    lat_f = fonts["lat"] if fonts else _weighted(r, C.LATIN_FONTS)
    han_pool = [han_f] + C.HAN_FALLBACK
    tg_scale = r.uniform(0.9, 1.2)
    lat_scale = r.uniform(0.85, 1.05)
    track = r.uniform(-0.08, 0.1)                                    # 字距
    stroke = r.choice((-1, 0, 0, 1)) if hand else 0                  # 手写行整行同一支笔
    items, label = [], []
    x = 0.0
    for text, kind in segs:
        for ch in text:
            k = kind
            if k == "auto":
                k = "tg" if is_tg(ch) else ("han" if is_fullwidth(ch) else "lat")
            if ch == " ":
                x += BASE * r.uniform(0.25, 0.5)
                label.append(" ")
                continue
            if k == "tg":
                fn, sc = (tg_f if ch in CMAPS[tg_f] else pick_font(ch, "tg_noto", C.TANGUT_FONTS)), tg_scale
            elif k in ("han",) or is_fullwidth(ch):
                fn, sc = pick_font(ch, han_f, han_pool), 1.0
            else:
                fn, sc = pick_font(ch, lat_f, [lat_f, "lat_times", "lat_cambria", "lat_arial", han_f]), lat_scale
            if fn is None:
                continue
            if k == "sup":
                sc *= 0.6
            real = _bank_glyph(ch, r, bank, bank_rate, bank_src) if k == "tg" else None
            g, dx, dy, adv = real or glyph(ch, fn)
            if g is None:
                continue
            if is_fullwidth(ch):
                adv = BASE * (1 + track)
            rise = -BASE * 0.35 if k == "sup" else 0.0
            jitter = r.gauss(0, 0.6)
            if hand and k == "tg":
                g, ox, oy = handify(g, r, stroke, hand_strength)
                if g is None:
                    continue
                dx, dy = dx + ox, dy + oy
                adv *= r.uniform(0.92, 1.12)
                jitter = r.gauss(0, 2.5)
            items.append((g, x + dx * sc, dy * sc + rise + jitter, sc))
            x += adv * sc
            label.append(ch)
    if not items:
        return None, ""
    lab = " ".join("".join(label).split())
    pad = BASE * r.uniform(0.1, 0.8)
    W = int(x + 2 * pad) + 4
    H = int(BASE * 2.2)
    base_y = int(BASE * 1.55)
    canvas = np.zeros((H, W), np.float32)
    for g, gx, gy, sc in items:
        if sc != 1.0:
            g = cv2.resize(g, (max(1, round(g.shape[1] * sc)), max(1, round(g.shape[0] * sc))),
                           interpolation=cv2.INTER_AREA)
        x0, y0 = int(round(pad + gx)), int(round(base_y + gy))
        y1, x1 = min(H, y0 + g.shape[0]), min(W, x0 + g.shape[1])
        if x0 < 0 or y0 < 0 or x1 <= x0 or y1 <= y0:
            continue
        canvas[y0:y1, x0:x1] = np.maximum(canvas[y0:y1, x0:x1], g[: y1 - y0, : x1 - x0] / 255.0)
    return canvas, lab


def layout_v(segs, r, hand=False, tg_fonts=None, bank=None, bank_rate=0.0, bank_src=None):
    """竖排一列（v3 起）：字是正的，自上而下排。→ (0–1 墨迹图, 标签)。西夏字、汉字占一格，标点占半格靠右。"""
    tg_f = r.choice(tg_fonts or C.TANGUT_FONTS)
    han_f = _weighted(r, C.HAN_FONTS)
    han_pool = [han_f] + C.HAN_FALLBACK
    tg_scale = r.uniform(0.9, 1.15)
    track = r.uniform(-0.04, 0.3)                                    # 竖排字距多半比横排松
    stroke = r.choice((-1, 0, 0, 1)) if hand else 0
    items, label = [], []
    y, cx = 0.0, 0.0
    for text, kind in segs:
        for ch in text:
            if ch == " ":
                continue
            tg = is_tg(ch)
            punct = not tg and not is_han(ch)
            g, sc = None, 1.0
            if tg:
                real = _bank_glyph(ch, r, bank, bank_rate, bank_src)
                if real:
                    g = real[0]
                else:
                    fn = tg_f if ch in CMAPS[tg_f] else pick_font(ch, "tg_noto", C.TANGUT_FONTS)
                    g = glyph(ch, fn)[0] if fn else None
                sc = tg_scale
            else:
                fn = pick_font(ch, han_f, han_pool)
                g = glyph(ch, fn)[0] if fn else None
            if g is None:
                continue
            if hand and tg:
                g, _, _ = handify(np.asarray(g, np.float32), r, stroke)
                if g is None:
                    continue
            g = np.asarray(g, np.float32)
            if sc != 1.0:
                g = cv2.resize(g, (max(1, round(g.shape[1] * sc)), max(1, round(g.shape[0] * sc))), interpolation=cv2.INTER_AREA)
            h, w = g.shape
            if punct:
                cell = BASE * 0.55
                items.append((g, BASE * 0.12 + cx, y + (cell - h) / 2))
            else:
                cell = BASE * sc * (1 + track) * (r.uniform(0.9, 1.12) if hand else 1.0)
                jx, jy = (r.gauss(0, 2.5), r.gauss(0, 2.0)) if hand else (r.gauss(0, 0.6), r.gauss(0, 0.6))
                items.append((g, -w / 2 + cx + jx, y + (cell - h) / 2 + jy))
                if hand:                                             # 手写的列会左右漂移
                    cx = float(np.clip(cx + r.gauss(0, BASE * 0.03), -BASE * 0.15, BASE * 0.15))
            y += cell
            label.append(ch)
    if not items:
        return None, ""
    pad_x, pad_y = BASE * r.uniform(0.12, 0.5), BASE * r.uniform(0.1, 0.6)
    W = int(BASE * 1.3 + 2 * pad_x)
    H = int(y + 2 * pad_y) + 4
    canvas = np.zeros((H, W), np.float32)
    for g, gx, gy in items:
        x0, y0 = int(round(W / 2 + gx)), int(round(pad_y + gy))
        y1, x1 = min(H, y0 + g.shape[0]), min(W, x0 + g.shape[1])
        if x0 < 0 or y0 < 0 or x1 <= x0 or y1 <= y0:
            continue
        canvas[y0:y1, x0:x1] = np.maximum(canvas[y0:y1, x0:x1], g[: y1 - y0, : x1 - x0] / 255.0)
    return canvas, "".join(label)


def woodblock(ink, r, vertical):
    """刻本、写本的质感（BASE 字号的 0–1 墨迹图上做）：洇墨或磨损、断笔、界栏、杂点。"""
    h, w = ink.shape
    rng = np.random.default_rng(r.getrandbits(32))
    k = r.random()
    if k < 0.35:
        ink = cv2.GaussianBlur(cv2.dilate(ink, np.ones((3, 3), np.uint8)), (0, 0), r.uniform(0.6, 1.4))
    elif k < 0.55:
        ink = cv2.erode(ink, np.ones((2, 2), np.uint8))
    if r.random() < 0.6:                                             # 断笔、版面磨损
        n = cv2.resize(rng.random((max(2, h // 12), max(2, w // 12))).astype(np.float32), (w, h),
                       interpolation=cv2.INTER_CUBIC)
        ink = ink * np.where(n > r.uniform(0.75, 0.92), r.uniform(0.0, 0.4), 1.0)
    if r.random() < 0.55:                                            # 界栏
        t, v = r.randint(1, 3), r.uniform(0.5, 1.0)
        if vertical:
            for x in (r.randint(0, max(1, w // 10)), w - 1 - r.randint(0, max(1, w // 10))):
                cv2.line(ink, (x, 0), (x + r.randint(-3, 3), h - 1), v, t)
        else:
            for y in (r.randint(0, max(1, h // 10)), h - 1 - r.randint(0, max(1, h // 10))):
                cv2.line(ink, (0, y), (w - 1, y + r.randint(-3, 3)), v, t)
    if r.random() < 0.4:                                             # 杂点
        sp = (rng.random(ink.shape) < r.uniform(0.0005, 0.004)).astype(np.float32)
        sp = cv2.dilate(sp, np.ones((r.randint(1, 3), r.randint(1, 3)), np.uint8))
        ink = np.maximum(ink, sp * r.uniform(0.4, 1.0))
    return np.clip(ink, 0, 1).astype(np.float32)


# ---------------------------------------------------------------- 退化
def degrade(ink, r, wood=False):
    """ink: 0–1 墨迹图（BASE 字号）。返回模拟扫描的白底黑字 uint8 灰度图。
    wood：古籍图版的照片（纸色更深、明暗不均更重、墨色偏淡），v3 起。"""
    k = r.random()
    if k < 0.15:
        ink = cv2.dilate(ink, np.ones((2, 2), np.uint8))
    elif k < 0.25:
        ink = cv2.erode(ink, np.ones((2, 2), np.uint8))
    if r.random() < 0.4:                                             # 轻微旋转/错切
        h, w = ink.shape
        a = r.uniform(-0.8, 0.8)
        M = cv2.getRotationMatrix2D((w / 2, h / 2), a, 1.0)
        M[0, 1] += r.uniform(-0.04, 0.04)
        ink = cv2.warpAffine(ink, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)
    if r.random() < 0.2:                                             # 上下相邻行的残笔
        h, w = ink.shape
        band = int(h * r.uniform(0.03, 0.1))
        noise = (np.random.default_rng(r.getrandbits(32)).random((band, w)) < r.uniform(0.002, 0.02)).astype(np.float32)
        noise = cv2.dilate(noise, np.ones((3, 5), np.uint8))
        if r.random() < 0.5:
            ink[:band] = np.maximum(ink[:band], noise)
        else:
            ink[-band:] = np.maximum(ink[-band:], noise)
    # 降到扫描分辨率：字高约 14–44 像素
    th = r.uniform(16, 44)
    s = th / BASE
    h, w = ink.shape
    x = cv2.resize(ink, (max(8, round(w * s)), max(8, round(h * s))), interpolation=cv2.INTER_AREA)
    rng = np.random.default_rng(r.getrandbits(32))
    if r.random() < 0.6:
        x = cv2.GaussianBlur(x, (0, 0), r.uniform(0.3, 0.9))
    x = np.clip(x, 0, 1) ** np.exp(r.uniform(-0.4, 0.4)) * (r.uniform(0.5, 0.95) if wood else r.uniform(0.65, 1.0))
    paper = r.uniform(0.15, 0.5) if wood else r.uniform(0.0, 0.25)
    if r.random() < (0.75 if wood else 0.4):                         # 纸面明暗不均、污渍
        lo = cv2.resize(rng.random((3, 6)).astype(np.float32), (x.shape[1], x.shape[0]), interpolation=cv2.INTER_CUBIC)
        paper = paper + lo * r.uniform(0, 0.3 if wood else 0.2)
    g = 1.0 - np.clip(x + paper * (1 - x), 0, 1)                    # 白底黑字，0–1
    if r.random() < 0.3:
        g = np.where(rng.random(g.shape) < r.uniform(0.001, 0.01), rng.uniform(0, 1, g.shape), g)
    g = g + rng.normal(0, r.uniform(0, 0.07), g.shape)
    if r.random() < 0.25:                                            # 二值化扫描
        t = r.uniform(0.35, 0.65)
        g = np.where(g > t, 1.0, 0.0)
        if r.random() < 0.5:
            g = cv2.GaussianBlur(g, (0, 0), 0.5)
    g = (np.clip(g, 0, 1) * 255).astype(np.uint8)
    if r.random() < 0.3:
        q = r.randint(30, 90)
        ok, buf = cv2.imencode(".jpg", g, [cv2.IMWRITE_JPEG_QUALITY, q])
        g = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
    return g


class Synth:
    """bank：真实字形库（core.glyphs.GlyphBank）。横排行按 p_bank、竖排列按 p_bank_v 的比例整行改用库里的字形
    （行内每个西夏字再按 50–100% 的比例替换）；p_wood / p_wood_v 是加刻本质感和古籍图版纸色的比例。v3 起。"""

    def __init__(self, charset, seed=0, clean=False, fonts=None, p_hand=0.0, ext=True, tg_fonts=None,
                 bank=None, p_bank=0.0, p_bank_v=0.0, p_wood=0.0, p_wood_v=0.0):
        self.src = TextSource(charset, ext)
        self.tg_fonts = tg_fonts
        self.r = random.Random(seed)
        self.clean = clean
        self.fonts = fonts
        self.p_hand = p_hand
        self.bank, self.p_bank, self.p_bank_v, self.p_wood, self.p_wood_v = bank, p_bank, p_bank_v, p_wood, p_wood_v

    def _bank_args(self, p):
        r = self.r
        if self.bank is None or r.random() >= p:
            return {}
        src = "cursive" if r.random() < 0.12 else "tongyin"
        return {"bank": self.bank, "bank_rate": r.uniform(0.5, 1.0), "bank_src": src}

    def sample(self, vertical=False):
        """返回 (模型输入 96×W float32, 真实宽度, 标签, 版式)。vertical=True 时是 (H×96, 真实高度, 标签, 版式)。"""
        if vertical:
            return self.sample_v()
        while True:
            segs, t = self.src.make(self.r)
            ba = self._bank_args(self.p_bank)
            hand = self.r.random() < self.p_hand or ba.get("bank_src") == "cursive"
            ink, lab = layout(segs, self.r, self.fonts, hand=hand, tg_fonts=self.tg_fonts, **ba)
            if ink is None or not lab.strip():
                continue
            wood = not self.clean and self.r.random() < self.p_wood
            if wood:
                ink = woodblock(ink, self.r, False)
            g = (255 - ink * 255).astype(np.uint8) if self.clean else degrade(ink, self.r, wood)
            x, w = to_input(ink_map(g), self.r.uniform(56, 72) if not self.clean else 64)
            if w // 8 < 2 * len(lab) + 2:                               # CTC 帧数不够（极端窄的行）
                continue
            return x, w, lab, t

    def sample_v(self):
        r = self.r
        while True:
            segs, t = self.src.make_v(r)
            ba = self._bank_args(self.p_bank_v)
            hand = r.random() < self.p_hand or ba.get("bank_src") == "cursive"
            ink, lab = layout_v(segs, r, hand=hand, tg_fonts=self.tg_fonts, **ba)
            if ink is None or not lab:
                continue
            if not self.clean and r.random() < 0.3:                  # 左右相邻列露进来的一条
                other, _ = layout_v(self.src.make_v(r)[0], r, tg_fonts=self.tg_fonts)
                if other is not None:
                    cut = max(2, round(other.shape[1] * r.uniform(0.08, 0.3)))
                    strip = np.zeros((ink.shape[0], cut), np.float32)
                    hh = min(ink.shape[0], other.shape[0])
                    left = r.random() < 0.5
                    strip[:hh] = other[:hh, -cut:] if left else other[:hh, :cut]
                    gap = np.zeros((ink.shape[0], round(BASE * r.uniform(0.05, 0.3))), np.float32)
                    ink = np.concatenate([strip, gap, ink] if left else [ink, gap, strip], 1)
            wood = not self.clean and r.random() < self.p_wood_v
            if wood:
                ink = woodblock(ink, r, True)
            g = (255 - ink * 255).astype(np.uint8) if self.clean else degrade(np.ascontiguousarray(ink.T), r, wood).T
            x, h = to_input_v(ink_map(np.ascontiguousarray(g)), r.uniform(56, 72) if not self.clean else 64)
            if h // 8 < 2 * len(lab) + 2:
                continue
            return x, h, lab, t
