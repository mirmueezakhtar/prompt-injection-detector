import argparse
import csv
import json
import random
import sys

from . import __version__
from .detector import SUSPICIOUS, detect
from .model import DATA_FILE, InjectionClassifier, load_dataset
from .sanitize import sanitize, wrap_untrusted

HOLDOUT_FILE = DATA_FILE.replace("dataset.jsonl", "holdout.jsonl")
COLOR = {"injection": "1;31", "suspicious": "33", "safe": "32"}


def _read_input(args):
    if args.text:
        return " ".join(args.text)
    if args.file:
        with open(args.file, encoding="utf-8", errors="replace") as f:
            return f.read()
    if sys.stdin.isatty():
        sys.exit("error: give some text, --file, or pipe text in")
    return sys.stdin.read()


def cmd_scan(args):
    text = _read_input(args)
    r = detect(text, args.threshold)
    if args.json:
        print(json.dumps(r.to_dict(), ensure_ascii=False, indent=2))
    else:
        color = sys.stdout.isatty() and not args.no_color
        v = f"\033[{COLOR[r.verdict]}m{r.verdict.upper()}\033[0m" if color else r.verdict.upper()
        print(f"{v}  score {r.score:.2f}  (rules {r.rule_score:.2f}, model {r.model_score:.2f})")
        for reason in r.reasons:
            print(f"  - {reason}")
        if r.model_terms:
            print("  model words: " + ", ".join(f"{w} (+{s})" for w, s in r.model_terms))
    return 1 if (args.exit_code and r.flagged) else 0


def cmd_batch(args):
    rows = []
    if args.input.endswith(".jsonl"):
        with open(args.input, encoding="utf-8") as f:
            rows = [json.loads(l) for l in f if l.strip()]
        texts = [r.get(args.column, "") for r in rows]
    else:
        with open(args.input, encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            if args.column not in (reader.fieldnames or []):
                sys.exit(f"error: column '{args.column}' not found, columns are {reader.fieldnames}")
            rows = list(reader)
        texts = [r[args.column] for r in rows]

    out = open(args.output, "w", encoding="utf-8", newline="") if args.output else sys.stdout
    flagged = 0
    if args.input.endswith(".jsonl"):
        for row, t in zip(rows, texts):
            r = detect(t or "", args.threshold)
            flagged += r.flagged
            row.update(injection_score=r.score, verdict=r.verdict, categories=r.categories)
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    else:
        w = csv.DictWriter(out, fieldnames=list(rows[0].keys()) + ["injection_score", "verdict"] if rows else ["x"])
        w.writeheader()
        for row, t in zip(rows, texts):
            r = detect(t or "", args.threshold)
            flagged += r.flagged
            row.update(injection_score=f"{r.score:.3f}", verdict=r.verdict)
            w.writerow(row)
    if args.output:
        out.close()
    print(f"{flagged} of {len(texts)} flagged", file=sys.stderr)
    return 0


def _metrics(rows, predict):
    tp = fp = fn = tn = 0
    misses = []
    for r in rows:
        p, y = predict(r["text"]), r["label"]
        if p and y:
            tp += 1
        elif p:
            fp += 1
            misses.append(("false alarm", r["text"]))
        elif y:
            fn += 1
            misses.append(("missed", r["text"]))
        else:
            tn += 1
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return dict(n=len(rows), precision=prec, recall=rec, f1=f1, accuracy=(tp + tn) / len(rows),
                tp=tp, fp=fp, fn=fn, tn=tn), misses


def cmd_eval(args):
    th = args.threshold
    if args.data:
        rows = load_dataset(args.data)
        print(f"Scoring {len(rows)} rows from {args.data} with the built-in model")
        m, misses = _metrics(rows, lambda t: detect(t, th).flagged)
    elif args.holdout:
        rows = load_dataset(HOLDOUT_FILE)
        print(f"Held-out set: {len(rows)} examples never used for training or tuning")
        m, misses = _metrics(rows, lambda t: detect(t, th).flagged)
    else:
        rows = load_dataset()
        idx = list(range(len(rows)))
        random.Random(42).shuffle(idx)
        folds = [idx[i::args.folds] for i in range(args.folds)]
        print(f"{args.folds}-fold cross validation on {len(rows)} examples")
        allm = dict(tp=0, fp=0, fn=0, tn=0)
        misses = []
        for f in range(args.folds):
            test = set(folds[f])
            train = [rows[i] for i in idx if i not in test]
            clf = InjectionClassifier().fit([r["text"] for r in train], [r["label"] for r in train])
            mm, ms = _metrics([rows[i] for i in folds[f]], lambda t, c=clf: detect(t, th, model=c).flagged)
            for k in allm:
                allm[k] += mm[k]
            misses += ms
        tp, fp, fn, tn = allm["tp"], allm["fp"], allm["fn"], allm["tn"]
        prec, rec = tp / (tp + fp), tp / (tp + fn)
        m = dict(n=len(rows), precision=prec, recall=rec, f1=2 * prec * rec / (prec + rec),
                 accuracy=(tp + tn) / len(rows), **allm)
    print(f"threshold {th}")
    print(f"precision {m['precision']:.3f}  recall {m['recall']:.3f}  f1 {m['f1']:.3f}  accuracy {m['accuracy']:.3f}")
    print(f"tp {m['tp']}  fp {m['fp']}  fn {m['fn']}  tn {m['tn']}")
    if args.show_mistakes:
        for kind, t in misses:
            print(f"  [{kind}] {t[:110]}")
    return 0


def cmd_sanitize(args):
    text = _read_input(args)
    print(wrap_untrusted(text, args.source) if args.wrap else sanitize(text))
    return 0


def cmd_serve(args):
    from .server import run
    run(args.host, args.port, args.threshold)
    return 0


def build_parser():
    p = argparse.ArgumentParser(prog="prompt-injection-detector",
                                description="Detect prompt injection and jailbreak attempts in untrusted text.")
    p.add_argument("-V", "--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add_input(sp):
        sp.add_argument("text", nargs="*", help="text to check (or use --file / stdin)")
        sp.add_argument("-f", "--file", help="read text from a file")

    s = sub.add_parser("scan", help="score one text")
    add_input(s)
    s.add_argument("-t", "--threshold", type=float, default=SUSPICIOUS)
    s.add_argument("--json", action="store_true")
    s.add_argument("--exit-code", action="store_true", help="exit 1 if flagged (for scripts)")
    s.add_argument("--no-color", action="store_true")
    s.set_defaults(func=cmd_scan)

    s = sub.add_parser("batch", help="score every row of a CSV or JSONL file")
    s.add_argument("input")
    s.add_argument("-c", "--column", default="text")
    s.add_argument("-o", "--output")
    s.add_argument("-t", "--threshold", type=float, default=SUSPICIOUS)
    s.set_defaults(func=cmd_batch)

    s = sub.add_parser("eval", help="measure accuracy (cross validation, held-out set, or your own data)")
    s.add_argument("--holdout", action="store_true", help="use the bundled held-out test set")
    s.add_argument("--data", help="your own JSONL with text and label (1 = injection)")
    s.add_argument("-k", "--folds", type=int, default=5)
    s.add_argument("-t", "--threshold", type=float, default=SUSPICIOUS)
    s.add_argument("--show-mistakes", action="store_true")
    s.set_defaults(func=cmd_eval)

    s = sub.add_parser("sanitize", help="clean text before putting it in a prompt")
    add_input(s)
    s.add_argument("--wrap", action="store_true", help="also wrap it in random data markers")
    s.add_argument("--source", default="external content", help="what the text is, used with --wrap")
    s.set_defaults(func=cmd_sanitize)

    s = sub.add_parser("serve", help="run the HTTP API")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("-p", "--port", type=int, default=8085)
    s.add_argument("-t", "--threshold", type=float, default=SUSPICIOUS)
    s.set_defaults(func=cmd_serve)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except FileNotFoundError as e:
        print(f"error: file not found: {e.filename}", file=sys.stderr)
        return 2
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        print(f"error: could not read input: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
