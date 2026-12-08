"""List query IDs without importing LOTUS/CADENZA or making API requests."""
import argparse

from .catalog import QUERY_IDS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", required=True)
    parser.add_argument("--scenario", choices=tuple(QUERY_IDS))
    args = parser.parse_args()
    for scenario, ids in QUERY_IDS.items():
        if args.scenario is None or args.scenario == scenario:
            for qid in ids:
                print(f"{scenario}\t{qid}")


if __name__ == "__main__":
    main()
