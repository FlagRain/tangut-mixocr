"""竖排页面的列框整理（v3 起）：检测模型常把一列切成上下几段，这里并回一列，再按自右向左排。"""


def merge_columns(boxes):
    """横向重叠超过较窄一段一半、上下间隔不到两个列宽的框并成一个（同一列被切成几段）。
    间隔的限制是为了不把同一页上下两块图版里位置相同的列并到一起。boxes: [x0, y0, x1, y1]。"""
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


def is_vertical_page(boxes, ratio=1.5):
    """按面积算，高大于宽 ratio 倍的框占多数，就当竖排页。"""
    tall = sum((b[2] - b[0]) * (b[3] - b[1]) for b in boxes if b[3] - b[1] > ratio * (b[2] - b[0]))
    return tall > 0.5 * sum((b[2] - b[0]) * (b[3] - b[1]) for b in boxes) if boxes else False


def vertical_order(boxes):
    """竖排页的阅读顺序：并好的列自右向左；同一列内（并不起来的几段）自上而下。"""
    cols = merge_columns([b for b in boxes if b[3] - b[1] > 1.2 * (b[2] - b[0])])
    return sorted(cols, key=lambda b: -(b[0] + b[2]) / 2)


_det = {}


def detect_boxes(gray, threads=4):
    """整页 → 检测框 [x0, y0, x1, y1]（不排序）。用网站和 ocr.py 的同一个 PP-OCRv6 检测模型（web/app/engine.py）。"""
    if threads not in _det:
        import sys
        from . import config as C
        sys.path.insert(0, str(C.REPO / "web"))
        from app.engine import Detector
        _det[threads] = Detector(C.WEIGHTS / "det" / "PP-OCRv6_det_small.onnx", threads)
    return _det[threads].boxes(gray)
