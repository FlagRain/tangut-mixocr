"""把仓库 weights/ 里的模型放到网站用的 web/models/，并写 model_info.json（模型名，网页反馈记录里用）。

  python web/tools/prepare_models.py                     # 默认 mixocr-v3（横排 + 竖排）
  python web/tools/prepare_models.py --model mixocr-v1   # 只有横排的旧模型

换模型：先用 mixocr/run/export_onnx.py 导出 weights/<名>.onnx（有竖排分支的模型还有 <名>-v.onnx）
与 <名>.charset.json，再运行本脚本。没有 <名>-v.onnx 时网站只读横排，竖排的框只标出来。
"""
import argparse
import json
import shutil
from pathlib import Path

WEB = Path(__file__).resolve().parents[1]
REPO = WEB.parent
W = REPO / "weights"

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="mixocr-v3")
ap.add_argument("--trained", default="", help="训练日期，写进 model_info.json（可省）")
args = ap.parse_args()

out = WEB / "models"
out.mkdir(exist_ok=True)
charset = W / f"{args.model}.charset.json"
if not charset.exists():
    charset = W / "charset.json"
shutil.copyfile(W / f"{args.model}.onnx", out / "rec.onnx")
vert = W / f"{args.model}-v.onnx"
if vert.exists():
    shutil.copyfile(vert, out / "rec_v.onnx")
else:
    (out / "rec_v.onnx").unlink(missing_ok=True)
shutil.copyfile(charset, out / "charset.json")
shutil.copyfile(W / "det" / "PP-OCRv6_det_small.onnx", out / "det.onnx")

info = {"name": args.model}
if args.trained:
    info["trained"] = args.trained
(out / "model_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
print("web/models 已就绪：", info, "（含竖排）" if vert.exists() else "（只有横排）")
