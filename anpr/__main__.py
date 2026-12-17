"""Command line.

  python -m anpr run                 start the stand loop (config.toml)
  python -m anpr check IMG [IMG...]  recognise image files and print the decision
  python -m anpr import-list FILE    replace the allowed list from a CSV (plate[,note])
  python -m anpr log                 show the last 20 attempts
"""
import argparse

import cv2

from . import config


def main() -> None:
    ap = argparse.ArgumentParser(prog="anpr")
    ap.add_argument("--config", default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("run")
    c = sub.add_parser("check")
    c.add_argument("images", nargs="+")
    i = sub.add_parser("import-list")
    i.add_argument("csv")
    sub.add_parser("log")
    args = ap.parse_args()
    cfg = config.load(args.config)

    if args.cmd == "run":
        from .main import run
        run(cfg)
    elif args.cmd == "check":
        from .main import Pipeline
        pipe = Pipeline(cfg)
        for path in args.images:
            img = cv2.imread(path)
            if img is None:
                print(f"{path}: cannot read")
                continue
            r = pipe.check_frames([img])
            print(f"{path}: {r['status']:10} read={r['plate'] or '-':10} matched={r['matched'] or '-':10} {r['ms']} ms")
    elif args.cmd == "import-list":
        from .store import Store
        n = Store(cfg["data"]["db"]).import_csv(args.csv)
        print(f"imported {n} plates")
    elif args.cmd == "log":
        from .store import Store
        for row in Store(cfg["data"]["db"]).last():
            print(*row, sep="  ")


if __name__ == "__main__":
    main()
