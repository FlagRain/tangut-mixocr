"""在 data/eval/ 里有的评测集上比较模型，写 results/<out>.md 与 results/<out>.csv。

  python mixocr/run/eval_models.py weights/mixocr-v1.pt weights/mixocr-v3.pt
  python mixocr/run/eval_models.py --out eval_v3 weights/mixocr-v3.pt      # 加上 v3 的竖排、版刻、手写各集
  （gtl8 代表 weights/init/gtl-8.pt）

没有竖排分支的模型读竖排集时，把列逆时针转 90° 横着读（core.evaluate.predict），只作对照。
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd

from core import config as C
from core.evaluate import PAPER_SETS, SETS, V3_SETS, evaluate, load_sets
from core.model import load

COLS = [("jlyx_tg", "tg_acc", "书页西夏字"), ("jlyx_tg", "tg_cross", "书页西夏→汉"),
        ("jlyx_han", "han_acc", "书页汉字*"), ("dict_head", "tg_acc", "词典字头"),
        ("lecture", "tg_acc", "讲义西夏字"), ("lecture", "han_acc", "讲义汉字"), ("lecture", "other_acc", "讲义其他"),
        ("synth", "tg_acc", "合成西夏字"), ("synth", "han_acc", "合成汉字"), ("synth", "cer", "合成 CER"),
        ("fahua", "tg_acc", "法华西夏字"), ("fahua", "cer", "法华 CER"), ("suijin", "tg_acc", "碎金手写")]
V3_COLS = [("synth_v", "tg_acc", "竖排合成"), ("leilin_v", "tg_acc", "类林刻本列"), ("dxj_v", "tg_acc", "德行集影印列"),
           ("or12380_v", "tg_acc", "写本列"),
           ("tongyin_dev", "tg_acc", "同音字头 dev"), ("tongyin_test", "tg_acc", "同音字头 test"),
           ("fb_test", "tg_acc", "反馈行西夏字"), ("fb_test", "cer", "反馈行 CER"), ("strokes", "tg_acc", "鼠标手写")]
V3_EXTRA = ("tongyin_test", "strokes", "or12380_v", "leilin_v", "dxj_v")

ap = argparse.ArgumentParser()
ap.add_argument("models", nargs="+")
ap.add_argument("--out", default="eval")
args = ap.parse_args()

v3 = args.out != "eval"
sets = load_sets(SETS + PAPER_SETS + ((V3_SETS + V3_EXTRA) if v3 else ()))
if not sets:
    raise SystemExit("data/eval/ 里没有评测集，先运行 run/build_evalsets.py（v3 各集见文件开头）")
cols = [c for c in COLS + (V3_COLS if v3 else []) if c[0] in sets]
rows = []
for spec in args.models:
    m, cs = load(C.GTL8 if spec == "gtl8" else spec)
    r = evaluate(m.cuda(), cs, sets)
    rows.append({"模型": spec, **{name: r[s].get(k, float("nan")) for s, k, name in cols}})
    print(spec, {name: round(r[s].get(k, float("nan")), 4) for s, k, name in cols}, flush=True)

df = pd.DataFrame(rows)
C.RESULTS.mkdir(parents=True, exist_ok=True)
df.to_csv(C.RESULTS / f"{args.out}.csv", index=False, encoding="utf-8-sig")
fmt = df.copy()
for c in fmt.columns[1:]:
    fmt[c] = fmt[c].map(lambda v: f"{v:.2%}")
lines = ["# 评测结果\n",
         "；".join(f"{k} {len(v)} 条" for k, v in sets.items()) + "。\n",
         "*书页汉字的参考是 PP-OCRv5 的高置信度输出，数字是与它的一致率，不是人工核对的准确率。\n"]
lines += ["| " + " | ".join(fmt.columns) + " |", "|" + " --- |" * len(fmt.columns)]
lines += ["| " + " | ".join(map(str, r)) + " |" for r in fmt.values]
(C.RESULTS / f"{args.out}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
