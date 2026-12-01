"""整页识别：PP-OCR 检测模型找行框 → mixocr 模型逐行（逐列）识别。只用 onnxruntime，不需要 PyTorch。

models/ 目录里应有：
  det.onnx          PP-OCRv6 small 文本检测模型（PaddleOCR，Apache-2.0；取自 RapidOCR）
  rec.onnx          mixocr 横排（mixocr/run/export_onnx.py 导出；输出每帧前 5 名类别与概率）
  rec_v.onnx        mixocr 竖排（v3 起，同一次导出的 -v.onnx；可以没有，没有时竖排列只标出来不识别）
  charset.json      rec 的字表，下标 0 是 CTC 空白
  model_info.json   模型名与训练日期

高大于宽 VERT_RATIO 倍的框按竖排列读（与 mixocr/core/preprocess.is_vertical 相同）；竖排的框占多数的页
按竖排页排阅读顺序：同一列被检测切成几段的并回一列，列自右向左。
"""
import json
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import pyclipper

from .preprocess import ink_map, to_input, to_input_v

STRIDE = 8          # 识别模型每一帧对应输入图的 8 个像素（横排沿宽，竖排沿高）
DET_MIN_SIDE = 736  # 检测输入短边至少这么大（与 RapidOCR 默认一致）
DET_MAX_SIDE = 2048  # 检测输入长边上限；更大的页面先缩小检测，再到原图上裁行
LOW_CONF = 0.6      # 低于这个概率的字在界面上标黄
VERT_RATIO = 1.5    # 框高大于宽这么多倍就按竖排列读


def _session(path, threads):
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.enable_cpu_mem_arena = False          # 行宽每次不同，内存池会越涨越大
    so.log_severity_level = 3
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


class Detector:
    """PP-OCR 文本检测（DB）：灰度页 → 行框 [x0, y0, x1, y1]（原图坐标）。"""
    def __init__(self, path, threads=2):
        self.sess = _session(path, threads)

    def boxes(self, gray):
        """检测到的全部框，不排序。"""
        h, w = gray.shape
        r = DET_MIN_SIDE / min(h, w) if min(h, w) < DET_MIN_SIDE else 1.0
        r = min(r, DET_MAX_SIDE / max(h, w))
        rh, rw = max(32, int(round(h * r / 32)) * 32), max(32, int(round(w * r / 32)) * 32)
        img = cv2.resize(gray, (rw, rh), interpolation=cv2.INTER_AREA if r < 1 else cv2.INTER_LINEAR)
        x = (img.astype(np.float32) / 255.0 - 0.5) / 0.5
        x = np.repeat(x[None, None], 3, axis=1)
        prob = self.sess.run(None, {self.sess.get_inputs()[0].name: x})[0][0, 0]
        boxes = _db_boxes(prob, w / rw, h / rh)
        return [b for b in boxes if b[3] - b[1] >= 8 and b[2] - b[0] >= 8]

    def __call__(self, gray, vertical=False):
        """按阅读顺序排好的行框。vertical=True：识别模型能读竖排，竖排页按列自右向左排。"""
        boxes = self.boxes(gray)
        if vertical and _is_vertical_page(boxes):
            return _vertical_order(boxes)
        return _reading_order(boxes, gray.shape[1])


class Engine:
    """model_dir 里放 det.onnx / rec.onnx / rec_v.onnx / charset.json / model_info.json；也可以逐个文件指定。"""
    def __init__(self, model_dir=None, threads=2, det=None, rec=None, rec_v=None, charset=None, info=None):
        d = Path(model_dir) if model_dir else None
        self.detector = Detector(det or d / "det.onnx", threads)
        self.rec = _session(rec or d / "rec.onnx", threads)
        rec_v = Path(rec_v) if rec_v else (d / "rec_v.onnx" if d else None)
        self.rec_v = _session(rec_v, threads) if rec_v and rec_v.exists() else None
        self.charset = json.loads(Path(charset or d / "charset.json").read_text(encoding="utf-8"))
        info = Path(info) if info else (d / "model_info.json" if d else None)
        self.info = json.loads(info.read_text(encoding="utf-8")) if info and info.exists() else {}

    def detect(self, gray):
        return self.detector(gray, vertical=self.rec_v is not None)

    def is_vertical(self, box):
        x0, y0, x1, y1 = box
        return self.rec_v is not None and y1 - y0 > VERT_RATIO * (x1 - x0)

    # ------------------------------------------------------------ 识别一行
    def read_line(self, crop, vertical=None):
        """crop: 行图（灰度）。返回 (文字, 每个字的 [字, 起点, 终点, 概率, 候选])。
        起止点是沿阅读方向的行图坐标：横排是 x，竖排列是 y。vertical=None 时按行图形状判断。"""
        if vertical is None:
            vertical = self.is_vertical((0, 0, crop.shape[1], crop.shape[0]))
        ink = ink_map(crop)
        if vertical:
            x, n = to_input_v(ink)
            idx, prob = self.rec_v.run(None, {"image": x[None, None]})
            size = crop.shape[0]
        else:
            x, n = to_input(ink)
            idx, prob = self.rec.run(None, {"image": x[None, None]})
            size = crop.shape[1]
        scale = n / size
        cs = self.charset
        runs = []                                     # 每个发射的字：[类别, 首帧, 末帧, 峰值帧]
        prev = 0
        for t, k in enumerate(idx[:, 0]):
            k = int(k)
            if k and k == prev:
                runs[-1][2] = t
                if prob[t, 0] > prob[runs[-1][3], 0]:
                    runs[-1][3] = t
            elif k:
                runs.append([k, t, t, t])
            prev = k
        # 每个字的中心取它那几帧的中点；相邻两字的分界取两中心的中点（CTC 只给出大致位置）。
        # 竖排列再把分界挪到附近墨最少的一行（字与字之间的空白），网页按分界把列切成一个个字来显示。
        centers = [(a + b + 1) / 2 * STRIDE / scale for _, a, b, _ in runs]
        cuts = [(p + q) / 2 for p, q in zip(centers, centers[1:])]
        if vertical and len(cuts):
            pitch = float(np.median(np.diff(centers)))
            prof = ink.sum(axis=1)
            cuts = [_snap(prof, c, 0.35 * pitch) for c in cuts]
        chars = []
        for i, (k, a, b, peak) in enumerate(runs):
            c = centers[i]
            # 首字、末字只有一边有分界，另一边按对称取；只有一个字时取 32 个输入像素宽
            x0 = cuts[i - 1] if i else (2 * c - cuts[0] if cuts else c - 16 / scale)
            x1 = cuts[i] if i < len(cuts) else (2 * c - cuts[-1] if cuts else c + 16 / scale)
            alts = [[cs[int(j)], round(float(p), 3)] for j, p in zip(idx[peak], prob[peak])
                    if int(j) and int(j) != k][:4]
            chars.append([cs[k], max(0.0, x0), min(float(size), x1), round(float(prob[peak, 0]), 3), alts])
        return "".join(c[0] for c in chars), chars

    # ------------------------------------------------------------ 整页
    def page(self, gray):
        """每行：box、text、vertical、chars。横排的字给 x0/x1，竖排列的字给 y0/y1（都是页面坐标）。"""
        t0 = time.time()
        boxes = self.detect(gray)
        H, W = gray.shape
        lines = []
        for i, box in enumerate(boxes):
            x0, y0, x1, y1 = box
            vert = self.is_vertical(box)
            if self.rec_v is None and y1 - y0 > 1.6 * (x1 - x0) and y1 - y0 > 60:     # 没有竖排模型：只标出来
                lines.append({"id": i, "box": box, "text": "", "chars": [], "vertical": True, "unread": True})
                continue
            cx0, cy0, crop = line_crop(gray, box)
            text, chars = self.read_line(crop, vert)
            off, k0, k1 = (cy0, "y0", "y1") if vert else (cx0, "x0", "x1")
            lines.append({"id": i, "box": box, "text": text, "vertical": vert,
                          "chars": [{"c": c, k0: round(off + a), k1: round(off + b), "p": p, "alt": alts}
                                    for c, a, b, p, alts in chars]})
        return {"width": W, "height": H, "lines": lines, "model": self.info.get("name", "mixocr"),
                "seconds": round(time.time() - t0, 2)}


def _snap(prof, at, reach):
    """在 at 前后 reach 以内找墨最少的位置（几处差不多少时取离 at 最近的）。prof 是逐行（或逐列）的墨量。"""
    lo, hi = max(0, int(at - reach)), min(len(prof) - 1, int(at + reach))
    if hi <= lo:
        return at
    seg = prof[lo: hi + 1]
    near = np.flatnonzero(seg <= seg.min() + 0.05 * (seg.max() - seg.min())) + lo
    return float(near[np.argmin(np.abs(near - at))])


def line_crop(gray, box):
    """按行框裁行图，四周留短边的 1/8（识别和保存反馈行图用同一个裁法）。→ (左, 上, 行图)"""
    H, W = gray.shape
    x0, y0, x1, y1 = box
    m = max(2, min(y1 - y0, x1 - x0) // 8)
    cx0, cy0 = max(0, x0 - m), max(0, y0 - m)
    return cx0, cy0, gray[cy0: min(H, y1 + m), cx0: min(W, x1 + m)]


def _is_vertical_page(boxes, ratio=VERT_RATIO):
    """按面积算，高大于宽 ratio 倍的框占多数，就当竖排页。"""
    area = lambda b: (b[2] - b[0]) * (b[3] - b[1])                          # noqa: E731
    tall = sum(area(b) for b in boxes if b[3] - b[1] > ratio * (b[2] - b[0]))
    return bool(boxes) and tall > 0.5 * sum(area(b) for b in boxes)


def merge_columns(boxes):
    """横向重叠超过较窄一段一半、上下间隔不到两个列宽的框并成一个（同一列被切成几段）。
    与 mixocr/core/columns.merge_columns 相同。"""
    out = []
    for b in sorted(boxes, key=lambda b: b[1]):
        for m in out:
            ov = min(m[2], b[2]) - max(m[0], b[0])
            gap = max(b[1] - m[3], m[1] - b[3])
            if ov > 0.5 * min(m[2] - m[0], b[2] - b[0]) and gap < 2 * max(m[2] - m[0], b[2] - b[0]):
                m[:] = [min(m[0], b[0]), min(m[1], b[1]), max(m[2], b[2]), max(m[3], b[3])]
                break
        else:
            out.append(list(b))
    return out


def _vertical_order(boxes):
    """竖排页的阅读顺序。竖长的段和被切下来的单字（不比列宽、近于方形）并成列；上下几栏的列按栏从上到下、
    栏内自右向左。扁的框（页眉、图注、页码一类横排文字）不并进列：在列上方的排最前，其余排最后。"""
    tall = [b for b in boxes if b[3] - b[1] > 1.2 * (b[2] - b[0])]
    cw = float(np.median([b[2] - b[0] for b in tall])) if tall else 0.0
    colish = lambda b: (b[3] - b[1] > 1.2 * (b[2] - b[0])                              # noqa: E731
                        or (b[2] - b[0] <= 1.5 * cw and b[3] - b[1] >= 0.6 * (b[2] - b[0])))
    cols = merge_columns([b for b in boxes if colish(b)])
    rest = [b for b in boxes if not colish(b)]
    # 没并进任何列、自己也不竖长的小框（页码之类），不在列的上下范围里的，也当横排文字
    long_cols = [c for c in cols if c[3] - c[1] > 1.2 * (c[2] - c[0])]
    if long_cols:
        lo, hi = min(c[1] for c in long_cols), max(c[3] for c in long_cols)
        stray = [c for c in cols if c not in long_cols and not lo <= (c[1] + c[3]) / 2 <= hi]
        cols = [c for c in cols if c not in stray]
        rest += stray
    bands = []                                        # 纵向重叠过半的列算同一栏
    for c in sorted(cols, key=lambda b: b[1]):
        for band in bands:
            if min(c[3], band[1]) - max(c[1], band[0]) > 0.5 * min(c[3] - c[1], band[1] - band[0]):
                band[2].append(c)
                band[0], band[1] = min(band[0], c[1]), max(band[1], c[3])
                break
        else:
            bands.append([c[1], c[3], [c]])
    ordered = [c for band in sorted(bands, key=lambda b: b[0]) for c in sorted(band[2], key=lambda b: -(b[0] + b[2]))]
    top = min((c[1] for c in cols), default=0)
    return (_rows([b for b in rest if (b[1] + b[3]) / 2 < top]) + ordered
            + _rows([b for b in rest if (b[1] + b[3]) / 2 >= top]))


def _db_boxes(prob, sx, sy, thresh=0.3, box_thresh=0.5, unclip_ratio=1.6):
    """DB 文本检测的后处理（与 PaddleOCR / RapidOCR 相同的参数），返回原图坐标的外接矩形。"""
    mask = cv2.dilate((prob > thresh).astype(np.uint8), np.ones((2, 2), np.uint8))
    contours, _ = cv2.findContours(mask * 255, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in contours[:1000]:
        rect = cv2.minAreaRect(c)
        if min(rect[1]) < 3:
            continue
        pts = cv2.boxPoints(rect)
        x0, y0 = np.floor(pts.min(0)).astype(int)
        x1, y1 = np.ceil(pts.max(0)).astype(int)
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(prob.shape[1] - 1, x1), min(prob.shape[0] - 1, y1)
        m = np.zeros((y1 - y0 + 1, x1 - x0 + 1), np.uint8)
        cv2.fillPoly(m, [(pts - [x0, y0]).astype(np.int32)], 1)
        if cv2.mean(prob[y0: y1 + 1, x0: x1 + 1], m)[0] < box_thresh:
            continue
        area, length = cv2.contourArea(pts), cv2.arcLength(pts, True)
        if length == 0:
            continue
        off = pyclipper.PyclipperOffset()
        off.AddPath(pts.astype(np.int64).tolist(), pyclipper.JT_ROUND, pyclipper.ET_CLOSEDPOLYGON)
        exp = off.Execute(area * unclip_ratio / length)
        if not exp:
            continue
        exp = np.array(exp[0], np.float32)
        r2 = cv2.minAreaRect(exp)
        if min(r2[1]) < 5:
            continue
        p2 = cv2.boxPoints(r2)
        bx0, by0 = p2.min(0)
        bx1, by1 = p2.max(0)
        out.append([int(max(0, bx0 * sx)), int(max(0, by0 * sy)), int(bx1 * sx), int(by1 * sy)])
    return out


def _reading_order(boxes, W):
    """阅读顺序。若页面中间有一条几乎没有行框跨过的竖向空白（最多容许少数标题之类跨栏）、
    两侧各有 3 行以上，按双栏处理：跨栏的行把页面分成几段，每段先左栏后右栏；否则按单栏排。"""
    cover = np.zeros(W + 2, np.int32)
    for b in boxes:
        cover[b[0]: b[2] + 1] += 1
    lo, hi = int(0.3 * W), int(0.7 * W)
    if hi > lo:
        m = cover[lo:hi].min()
        xs = np.flatnonzero(cover[lo:hi] == m) + lo
        runs = np.split(xs, np.flatnonzero(np.diff(xs) > 1) + 1)
        best = max(runs, key=len)
    if hi > lo and m <= max(1, 0.05 * len(boxes)):
        g = (best[0] + best[-1]) / 2
        left = [b for b in boxes if b[2] <= g]
        right = [b for b in boxes if b[0] >= g]
        if len(left) >= 3 and len(right) >= 3:
            span = sorted((b for b in boxes if b[0] < g < b[2]), key=lambda b: b[1])
            out, top = [], -1
            for s in span + [None]:
                bottom = s[1] if s else float("inf")
                for col in (left, right):
                    out += _rows([b for b in col if top <= (b[1] + b[3]) / 2 < bottom])
                if s:
                    out.append(s)
                    top = (s[1] + s[3]) / 2
            return out
    return _rows(boxes)


def _rows(boxes):
    """先上后下；纵向重叠过半的框算同一行，行内从左到右。"""
    rows = []
    for b in sorted(boxes, key=lambda b: (b[1] + b[3]) / 2):
        r = rows[-1] if rows else None
        if r and min(b[3], r[1]) - max(b[1], r[0]) > 0.5 * min(b[3] - b[1], r[1] - r[0]):
            r[2].append(b)
            r[0], r[1] = min(r[0], b[1]), max(r[1], b[3])
        else:
            rows.append([b[1], b[3], [b]])
    return [b for r in rows for b in sorted(r[2], key=lambda b: b[0])]
