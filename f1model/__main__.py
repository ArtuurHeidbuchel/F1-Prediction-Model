import argparse
import webbrowser

from .live.backtest import run_live_backtest
from .live.page import write_page
from .live.replay import print_replay
from .pipeline import run_pipeline
from .tune import tune


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m f1model")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="fetch data, backtest, predict, write output/*.csv")
    r.add_argument("--no-fetch", action="store_true", help="use cached data/*.csv")
    r.add_argument("--skip-predict", action="store_true", help="only backtest (works offline with --no-fetch)")
    t = sub.add_parser("tune", help="choose XGBoost settings on the tuning seasons")
    t.add_argument("--no-fetch", action="store_true")
    p = sub.add_parser("replay", help="replay a past race lap by lap from OpenF1 data")
    p.add_argument("--session", type=int, required=True, help="OpenF1 session_key, e.g. 11436 = Abu Dhabi 2026")
    p.add_argument("--lap", type=int, help="show the full state after this lap instead of every lap")
    p.add_argument("--text", action="store_true", help="print to the terminal instead of opening the visual page")
    b = sub.add_parser("live-backtest", help="score the in-race models on past races, write output/live_*.csv")
    b.add_argument("--no-fetch", action="store_true", help="use cached Jolpica data")
    args = ap.parse_args()
    if args.cmd == "run":
        run_pipeline(args.no_fetch, args.skip_predict)
    elif args.cmd == "replay":
        if args.text or args.lap is not None:
            print_replay(args.session, args.lap)
        else:
            try:
                path = write_page(args.session)
            except ValueError as e:
                raise SystemExit(str(e))
            print(f"Wrote {path}")
            webbrowser.open(path.as_uri())
    elif args.cmd == "live-backtest":
        run_live_backtest(args.no_fetch)
    else:
        tune(args.no_fetch)


if __name__ == "__main__":
    main()