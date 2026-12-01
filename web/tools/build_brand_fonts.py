"""网站左上角字标用的两个小字体：只留字标里用到的字，固定字重，存成 woff2。

  python tools/build_brand_fonts.py static/fonts      # 需要 fontTools、brotli；字体取本机 Windows 字体目录
"""
import sys
from pathlib import Path

from fontTools.subset import Options, Subsetter
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont

USER = Path.home() / "AppData/Local/Microsoft/Windows/Fonts"
OUT = Path(sys.argv[1])
JOBS = [
    # 名称部分：各语言界面的名字（西夏文 / 西夏文字 / Tangut / Tangoute）
    ("C:/Windows/Fonts/NotoSerifSC-VF.ttf", 500, "西夏文字TangutTangoute", "brand-serif.woff2"),
    # “OCR” 三个字母
    (USER / "JetBrainsMono[wght].ttf", 400, "OCR", "brand-mono.woff2"),
]
for src, wght, text, name in JOBS:
    f = TTFont(str(src))
    print(src, "license:", (f["name"].getDebugName(13) or "")[:90])
    f = instantiateVariableFont(f, {"wght": wght})
    opt = Options()
    opt.flavor = "woff2"
    opt.layout_features = ["kern", "liga"]
    opt.name_IDs = [0, 1, 2, 3, 4, 5, 6, 13, 14]       # 保留版权与许可信息
    opt.notdef_outline = True
    sub = Subsetter(opt)
    sub.populate(text=text)
    sub.subset(f)
    out = OUT / name
    f.flavor = "woff2"
    f.save(str(out))
    print(" ->", out, out.stat().st_size, "bytes")
