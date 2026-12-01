"""在 data/eval/ 的各评测集上跑模型并计分。"""
import pickle
from collections import Counter

import numpy as np
import torch

from . import config as C
from .model import greedy_decode
from .preprocess import batch, batch_v
from .synth import is_tg, is_han

SETS = ("jlyx_tg", "jlyx_han", "lecture", "synth", "dict_head")
PAPER_SETS = ("fahua", "suijin")          # 只用于报告，不参与挑模型
# v3 起：竖排合成列、同音版刻字头（挑模型用的 dev 叶）、网站反馈行的测试部分。名字以 _v 结尾的集是竖排列
V3_SETS = ("synth_v", "tongyin_dev", "fb_test")
TG_ONLY = ("jlyx_tg", "dict_head", "suijin", "suijin_m", "book_han_u", "tongyin_dev", "tongyin_test", "strokes",
           "or12380_v", "leilin_v", "dxj_v")


def is_vertical_set(name):
    return name.endswith("_v")


def script(ch):
    return "tg" if is_tg(ch) else ("han" if is_han(ch) else "other")


def align_counts(ref, hyp, mask=None):
    """编辑距离对齐。返回 Counter：按参考字的文字分 {s}_n/{s}_ok/{s}_sub/{s}_x（错成另一种文字）/{s}_del，以及 ins。"""
    mask = mask or "1" * len(ref)
    n, m = len(ref), len(hyp)
    D = np.zeros((n + 1, m + 1), np.int32)
    D[:, 0], D[0, :] = np.arange(n + 1), np.arange(m + 1)
    for i in range(1, n + 1):
        r = ref[i - 1]
        for j in range(1, m + 1):
            D[i, j] = min(D[i - 1, j] + 1, D[i, j - 1] + 1, D[i - 1, j - 1] + (r != hyp[j - 1]))
    c = Counter()
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and D[i, j] == D[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]):
            if mask[i - 1] == "1":
                s, h = script(ref[i - 1]), hyp[j - 1]
                c[s + "_n"] += 1
                if h == ref[i - 1]:
                    c[s + "_ok"] += 1
                elif script(h) == s:
                    c[s + "_sub"] += 1
                else:
                    c[s + "_x"] += 1
            i, j = i - 1, j - 1
        elif i > 0 and D[i, j] == D[i - 1, j] + 1:
            if mask[i - 1] == "1":
                c[script(ref[i - 1]) + "_n"] += 1
                c[script(ref[i - 1]) + "_del"] += 1
            i -= 1
        else:
            c["ins"] += 1
            j -= 1
    return c


def load_sets(names=SETS):
    """只加载 data/eval/ 里存在的评测集。"""
    paths = {n: C.DATA / "eval" / f"{n}.pkl" for n in names}
    return {n: pickle.load(open(p, "rb")) for n, p in paths.items() if p.exists()}


@torch.no_grad()
def predict(model, charset, items, device="cuda", cols=24000, vertical=False):
    """按总像素宽度分批（cols），宽行不会一次占满显存；显存溢出到共享内存时速度会掉一个数量级。
    vertical：items 是 H×96 的竖排列。没有竖排分支的模型（v2 及以前）把列逆时针转 90° 横着读，作对照。"""
    model.eval()
    if vertical and not getattr(model, "vertical", False):
        items = [(np.ascontiguousarray(np.rot90(x[: w + (-w) % 8], 1)), w, *rest) for x, w, *rest in items]
        vertical = False
    order = sorted(range(len(items)), key=lambda k: items[k][1])
    out = [None] * len(items)
    groups, cur = [], []
    for k in order:
        W = items[k][1] + (-items[k][1]) % 8
        if cur and (len(cur) + 1) * W > cols:
            groups.append(cur)
            cur = []
        cur.append(k)
    groups.append(cur)
    for idx in groups:
        if vertical:
            t, ws = batch_v([items[k][0][: items[k][1] + (-items[k][1]) % 8] for k in idx])
        else:
            t, ws = batch([items[k][0][:, : items[k][1] + (-items[k][1]) % 8] for k in idx])
        if vertical:
            lg, ln = model(t.to(device), ws, vertical=True)
            hyps = greedy_decode(lg, ln, charset)
        else:
            lg, ln = model(t.to(device), ws)
            hyps = greedy_decode(lg, ln, charset)
        for k, h in zip(idx, hyps):
            out[k] = h
    if device == "cuda":
        torch.cuda.empty_cache()
    return out


def score_set(name, items, hyps):
    tot = Counter()
    for (x, w, ref, extra), hyp in zip(items, hyps):
        if name in TG_ONLY:          # 与 mixbias 相同：只比西夏字和汉字，只在确认位置计分
            hyp = "".join(ch for ch in hyp if is_tg(ch) or is_han(ch))
            tot += align_counts(ref, hyp, extra)
        else:
            tot += align_counts("".join(ref.split()), "".join(hyp.split()))
    res = {}
    for s in ("tg", "han", "other"):
        n = tot[s + "_n"]
        if n:
            res[f"{s}_acc"] = tot[s + "_ok"] / n
            res[f"{s}_cross"] = tot[s + "_x"] / n
            res[f"{s}_n"] = n
    n_all = sum(tot[s + "_n"] for s in ("tg", "han", "other"))
    res["cer"] = (n_all - sum(tot[s + "_ok"] for s in ("tg", "han", "other")) + tot["ins"]) / max(1, n_all)
    return res


def evaluate(model, charset, sets, device="cuda"):
    out = {}
    for name, items in sets.items():
        out[name] = score_set(name, items, predict(model, charset, items, device, vertical=is_vertical_set(name)))
    return out


def headline(r):
    """训练中挑模型用的单一指标：真实书页西夏字正确率与汉字一致率的平均；没有书页评测集时退回合成验证集。"""
    if "jlyx_tg" in r and "jlyx_han" in r:
        return 0.5 * r["jlyx_tg"]["tg_acc"] + 0.5 * r["jlyx_han"]["han_acc"]
    if "synth" in r:
        return 0.5 * r["synth"].get("tg_acc", 0) + 0.5 * r["synth"].get("han_acc", 0)
    return 0.0


def headline_v3(r):
    """v3 挑模型：真实书页西夏字、汉字（横排不能退步），竖排合成列、同音版刻字头 dev 叶，四项平均。
    缺哪项就用其余几项的平均；四项都没有时退回 headline。"""
    parts = [r[n][k] for n, k in (("jlyx_tg", "tg_acc"), ("jlyx_han", "han_acc"), ("synth_v", "tg_acc"),
                                  ("tongyin_dev", "tg_acc")) if n in r and k in r[n]]
    return sum(parts) / len(parts) if parts else headline(r)
