"""Render the three studies. Run python render.py [dog frog crow]."""
import argparse
from importlib import import_module
from pathlib import Path
from time import perf_counter

from charcoal import Sheet


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("animals", nargs="*", help="dog, frog, crow (default: all three)")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    seeds = {"dog": 71297, "frog": 19556, "crow": 69831}
    if any(name not in seeds for name in args.animals):
        parser.error("choose from dog, frog, crow")
    args.out.mkdir(parents=True, exist_ok=True)
    for name in args.animals or seeds:
        start = perf_counter()
        sheet = Sheet(seeds[name])
        import_module(name).draw(sheet)
        sheet.save(args.out / f"charcoal-{name}.png")
        print(f"{name}: {perf_counter()-start:.2f}s", flush=True)


if __name__ == "__main__":
    main()
