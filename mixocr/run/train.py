"""继续训练夏汉混排整行 CTC 模型（默认从 weights/init/gtl-8.pt 起步）。

  python run/train.py --name v1 --steps 60000
中断后加 --resume 从 runs/<name>/last.pt 接着训。每 --eval-every 步在 data/eval/ 里有的评测集上评估，
按真实书页指标（core.evaluate.headline）保存 best.pt。日志在 runs/<name>/log.jsonl。

v3（--vertical 1）：模型加竖排分支；每批要么全是横排行、要么全是竖排列（--p-vert 是竖排列的比例）；
合成时按 --p-bank/--p-bank-v 换用真实字形库（core.glyphs），按 --p-wood/--p-wood-v 加刻本质感；
--p-fb 混入网站反馈行，--cols-real 混入真实竖排列（run/build_leilin.py、run/known_columns.py、
run/pseudo_columns.py 的输出）；挑模型改用 core.evaluate.headline_v3。各项资料缺了就自动不用。
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from core import config as C
from core import charset as CS
from core.evaluate import PAPER_SETS, SETS, V3_SETS, evaluate, headline, headline_v3, load_sets
from core.model import expand_charset, load, save
from core.real import DICT_HEADS_PKL, DictHeads, FeedbackLines, RealColumns, RealLines
from core.synth import BASE, Synth

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--init", default=str(C.GTL8),
                help="初始化权重：默认 weights/init/gtl-8.pt，也可以是 weights/mixocr-v3.pt 或某个 runs/<name>/best.pt")
ap.add_argument("--steps", type=int, default=60000)
ap.add_argument("--cols", type=int, default=40000, help="每批的总像素宽度上限（显存预算）")
ap.add_argument("--max-batch", type=int, default=48)
ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--enc-lr-mult", type=float, default=0.5)
ap.add_argument("--warmup", type=int, default=1000)
ap.add_argument("--eval-every", type=int, default=2000)
ap.add_argument("--workers", type=int, default=6)
ap.add_argument("--p-dict", type=float, default=0.08, help="词典真实字头拼行的比例")
ap.add_argument("--p-real", type=float, default=0.0, help="真实扫描行（伪标签，run/build_reallines.py）的比例")
ap.add_argument("--p-hand", type=float, default=0.0, help="西夏字逐字随机变形（仿手写）的合成行比例，v2 起用 0.2")
ap.add_argument("--ext-text", type=int, default=1, help="1=用 v2 的外部录文与词表（文本库里有时）；0=只用 v1 的文本库")
ap.add_argument("--tg-fonts", default="", help="逗号分隔的西夏字体名，默认 config.TANGUT_FONTS 全部")
ap.add_argument("--vertical", type=int, default=0, help="1=加竖排分支并训练竖排列（v3）")
ap.add_argument("--p-vert", type=float, default=0.35, help="竖排列批次的比例")
ap.add_argument("--p-bank", type=float, default=0.0, help="横排合成行改用真实字形库的比例")
ap.add_argument("--p-bank-v", type=float, default=0.0, help="竖排合成列改用真实字形库的比例")
ap.add_argument("--p-wood", type=float, default=0.0, help="横排合成行加刻本质感的比例")
ap.add_argument("--p-wood-v", type=float, default=0.0, help="竖排合成列加刻本质感的比例")
ap.add_argument("--p-fb", type=float, default=0.0, help="横排批次里网站反馈行的比例")
ap.add_argument("--cols-real", default="", help="真实竖排列的 jsonl（逗号分隔，可带 :比例，如 a.jsonl:0.25）")
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--resume", action="store_true")
args = ap.parse_args()

RUN = C.RUNS / args.name
P_DICT = args.p_dict if DICT_HEADS_PKL.exists() else 0.0   # 词典字头（data/real/dict_heads.pkl）不在就不用
RUN.mkdir(parents=True, exist_ok=True)
charset = CS.load()
COLS_REAL = [(p.split(":")[0], float(p.split(":")[1]) if ":" in p else 0.2) for p in args.cols_real.split(",") if p]


class Lines(IterableDataset):
    """每个 worker 自己合成；一次合成 8 批的量，按宽度排序后切批，减少右侧补零。"""
    def __init__(self, seed):
        self.seed = seed

    def __iter__(self):
        wi = get_worker_info()
        wid = wi.id if wi else 0
        seed = self.seed * 1000 + wid
        syn = Synth(charset[1:], seed=seed, p_hand=args.p_hand, ext=bool(args.ext_text),
                    tg_fonts=[f for f in args.tg_fonts.split(",") if f] or None)
        heads = DictHeads(charset[1:], seed=seed) if P_DICT else None
        real = RealLines(charset[1:], seed=seed) if args.p_real else None
        fb = FeedbackLines(charset[1:], seed=seed) if args.p_fb else None
        if args.p_bank or args.p_bank_v:
            from core.glyphs import GlyphBank
            syn.bank = GlyphBank(charset[1:], BASE)
            syn.p_bank, syn.p_bank_v = args.p_bank, args.p_bank_v
        syn.p_wood, syn.p_wood_v = args.p_wood, args.p_wood_v
        cols = [RealColumns(charset[1:], path, seed=seed) for path, _ in COLS_REAL]

        def one():
            u = syn.r.random()
            if u < P_DICT:
                return heads.sample()
            if u < P_DICT + args.p_real:
                return real.sample()
            if u < P_DICT + args.p_real + args.p_fb:
                return fb.sample()
            return syn.sample()

        def one_v():
            u, acc = syn.r.random(), 0.0
            for c, (_, p) in zip(cols, COLS_REAL):
                acc += p
                if u < acc:
                    return c.sample()
            return syn.sample(vertical=True)

        idx = {c: i for i, c in enumerate(charset)}

        def batches_of(pool, vertical):
            pool.sort(key=lambda s: s[1])
            out, cur = [], []
            for s in pool:
                L = s[1] + (-s[1]) % 8
                if cur and (len(cur) + 1) * L > args.cols or len(cur) >= args.max_batch:
                    out.append((cur, vertical))
                    cur = []
                cur.append(s)
            out.append((cur, vertical))
            return out

        while True:
            nv = round(8 * 24 * args.p_vert) if args.vertical else 0
            batches = batches_of([one() for _ in range(8 * 24 - nv)], False)
            if nv:
                batches += batches_of([one_v() for _ in range(nv)], True)
            random.Random(syn.r.random()).shuffle(batches)
            for b, vertical in batches:
                L = max(s[1] + (-s[1]) % 8 for s in b)
                if vertical:
                    x = np.zeros((len(b), 1, L, 96), np.float32)
                    for i, s in enumerate(b):
                        n = min(L, s[0].shape[0])
                        x[i, 0, :n] = s[0][:n]
                else:
                    x = np.zeros((len(b), 1, 96, L), np.float32)
                    for i, s in enumerate(b):
                        n = min(L, s[0].shape[1])
                        x[i, 0, :, :n] = s[0][:, :n]
                tgt = [idx[c] for s in b for c in s[2] if c in idx]
                lens = [sum(c in idx for c in s[2]) for s in b]
                yield (torch.from_numpy(x), torch.tensor([s[1] for s in b]), torch.tensor(tgt),
                       torch.tensor(lens), [s[3] for s in b], vertical)


def lr_at(step):
    if step < args.warmup:
        return (step + 1) / args.warmup
    p = (step - args.warmup) / max(1, args.steps - args.warmup)
    return 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1.0, p)))


def main():
    torch.manual_seed(args.seed)
    dev = "cuda"
    # 超过显存就直接报错，而不是让 Windows 溢出到共享内存（那样会慢一个数量级）
    torch.cuda.set_per_process_memory_fraction(0.92)
    model, cs0 = load(args.init)
    assert charset[: len(cs0)] == cs0, "新字表必须以初始化模型的字表为前缀"
    model, cs1 = expand_charset(model, cs0, charset[len(cs0):])
    assert cs1 == charset
    if args.vertical:
        model.add_vertical()
    model = model.to(dev)

    enc = list(model.encoder.parameters())
    rest = [p for n, p in model.named_parameters() if not n.startswith("encoder.")]
    opt = torch.optim.AdamW([{"params": enc, "lr": args.lr * args.enc_lr_mult},
                             {"params": rest, "lr": args.lr}], weight_decay=1e-4)
    base_lrs = [g["lr"] for g in opt.param_groups]
    ctc = torch.nn.CTCLoss(blank=0, zero_infinity=True)
    step, best = 0, -1.0
    if args.resume and (RUN / "last.pt").exists():
        ck = torch.load(RUN / "last.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(ck["state_dict"])
        opt.load_state_dict(ck["optimizer"])
        step, best = ck["step"], ck["best"]
        print(f"从第 {step} 步继续，best={best:.4f}", flush=True)
    (RUN / "args.json").write_text(json.dumps(vars(args), ensure_ascii=False, indent=1), encoding="utf-8")

    # 只加载 data/eval/ 里存在的评测集；一个都没有就只训练不评估。论文两集和 v3 的测试集只记录，不参与挑模型
    extra = PAPER_SETS + ((V3_SETS + ("tongyin_test", "strokes", "or12380_v", "leilin_v", "dxj_v")) if args.vertical else ())
    sets = load_sets(SETS + extra)
    if not sets:
        print("没有评测集（data/eval/*.pkl），只训练、不挑模型；最后一步存为 best.pt", flush=True)
    log = open(RUN / "log.jsonl", "a", encoding="utf-8")

    def run_eval():
        if not sets:
            return float(step)             # 没有评测集时“越新越好”
        te = time.time()
        r = evaluate(model, charset, sets, dev)
        h = headline_v3(r) if args.vertical else headline(r)
        parts = [f"{n}.{k}={r[n][k]:.4f}" for n in r for k in ("tg_acc", "han_acc") if k in r[n]]
        print(f"[eval {step}] headline={h:.4f} " + " ".join(parts) + f" ({time.time() - te:.0f}s)", flush=True)
        log.write(json.dumps({"step": step, "eval": r, "headline": h}) + "\n")
        log.flush()
        return h

    if step == 0:
        run_eval()
    dl = DataLoader(Lines(args.seed + step), batch_size=None, num_workers=args.workers,       # --workers 0：单进程，调试用
                    persistent_workers=args.workers > 0, prefetch_factor=4 if args.workers > 0 else None)
    model.train().freeze_bn()
    scaler = torch.amp.GradScaler()
    t0, seen, run_loss, run_lh, run_lv = time.time(), 0, [], [], []
    for x, widths, tgt, lens, kinds, vertical in dl:
        if step >= args.steps:
            break
        for g, b in zip(opt.param_groups, base_lrs):
            g["lr"] = b * lr_at(step)
        x = x.to(dev, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16):      # 这块显卡上 fp16 比 bf16 快约 3 倍
            logits, olens = model(x, widths.tolist(), vertical=bool(vertical))
        logp = logits.float().log_softmax(-1)
        loss = ctc(logp, tgt, olens, lens)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        scaler.step(opt)
        scaler.update()
        step += 1
        seen += len(widths)
        run_loss.append(loss.item())
        (run_lv if vertical else run_lh).append(loss.item())
        if step % 100 == 0:
            el = time.time() - t0
            msg = {"step": step, "loss": float(np.mean(run_loss)), "lr": opt.param_groups[1]["lr"],
                   "lines_per_s": seen / el, "batch": len(widths), "width": x.shape[-1]}
            if args.vertical:
                msg.update(loss_h=float(np.mean(run_lh)) if run_lh else None,
                           loss_v=float(np.mean(run_lv)) if run_lv else None)
                run_lh, run_lv = [], []
            print(json.dumps(msg), flush=True)
            log.write(json.dumps(msg) + "\n")
            run_loss, seen, t0 = [], 0, time.time()
        if step % args.eval_every == 0 or step == args.steps:
            h = run_eval()
            model.train().freeze_bn()
            t0, seen = time.time(), 0
            if h > best:
                best = h
                save(model, charset, RUN / "best.pt", step=step, headline=h)
            torch.save({"state_dict": model.state_dict(), "optimizer": opt.state_dict(), "step": step,
                        "best": best, "charset": charset}, RUN / "last.pt")
    save(model, charset, RUN / "final.pt", step=step)
    print("完成", flush=True)


if __name__ == "__main__":
    main()
