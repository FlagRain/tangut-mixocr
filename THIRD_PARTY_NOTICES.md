# 第三方组件

本仓库的代码和 mixocr 权重按 [LICENSE](LICENSE)（MIT）发布。下列文件来自第三方，保留各自的许可。

## PP-OCRv6 small 文本检测模型

- 文件：`weights/det/PP-OCRv6_det_small.onnx`
- 来源：PaddlePaddle [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR)；ONNX 版本由 [RapidOCR](https://github.com/RapidAI/RapidOCR) 转换发布。
- 许可：Apache License 2.0。

## Noto Serif Tangut 字体

- 文件：`web/static/fonts/NotoSerifTangut.woff2`
- 版权：Copyright 2022 The Noto Project Authors（https://github.com/notofonts/tangut）
- 许可：SIL Open Font License 1.1（https://openfontlicense.org）。

## 网页左上角字标的两个小字体

- 文件：`web/static/fonts/brand-serif.woff2`（Noto Serif SC 的子集，只含站名用字）、`web/static/fonts/brand-mono.woff2`（JetBrains Mono 的子集，只含 “OCR” 三个字母）
- 版权：© 2017-2023 Adobe（Noto Serif SC）；Copyright 2020 The JetBrains Mono Project Authors（https://github.com/JetBrains/JetBrainsMono）
- 许可：SIL Open Font License 1.1。由 `web/tools/build_brand_fonts.py` 生成。

## v3 训练与评测用到、但不随仓库发布的资料

下列资料只在训练和评测时用过，本仓库不包含其中任何文件或由它们裁出的图像；重新训练需要自行取得（目录用环境变量指定，见 `mixocr/core/config.py`）。

| 资料 | 用途 | 许可 / 版权 |
| --- | --- | --- |
| mkpoli/glyph-atlas：《同音》甲乙种本大字头在《俄藏黑水城文献》第 7 册图版上的位置 | 按位置裁出刻本字头，进训练用的字形库；部分叶留作测试 | 代码 MIT，数据 CC BY-SA 4.0 |
| mkpoli/tangut-input：BabelStone 草书字表 108 字的描摹轮廓 | 画成草书字形，进训练用的字形库 | 仓库未声明许可；字形源自 BabelStone 与荒川慎太郎 2016 |
| tinbreaker/tangut-text 整理的 Jacques《类林》数据库 | 给《类林》刻本列配真值（训练与测试） | 未声明许可 |
| mkpoli/tangut-strokes | 鼠标手写单字测试集，只评测 | CC BY 4.0 |
| BabelStone 整理的大英图书馆藏 Or.12380/3495 写本转写 | 写本列测试集，只评测 | © Andrew West；图片 © British Library |
| imlooh/open-tangut 的词表 | v2 起合成“字典式释义”行的词条 | 见原仓库 |
| 《俄藏黑水城文献》第 7–11 册、《中国藏西夏文献》1–20 册、《西夏文德行集研究》的扫描 | 古籍真实列（训练）与刻本测试集 | 出版物版权归原出版方 |

## 训练时用到、但不随仓库发布的字体

训练合成数据时用过以下字体。它们不在本仓库中，重新训练需要自行取得：

- Noto Serif Tangut、Tangut N4694、Tangut Yinchuan、BabelStone Tangut Wenhai（v2 起；SIL OFL）（西夏）
- Windows 自带的宋体、仿宋、楷体、黑体、微软雅黑、细明体，华文宋体、华文仿宋、华文楷体，方正小标宋，Noto Serif/Sans SC/TC（汉）
- Times New Roman、Arial、Calibri、Cambria（拉丁字母）
