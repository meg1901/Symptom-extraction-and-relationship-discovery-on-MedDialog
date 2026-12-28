"""Print symptoms and graph neighbors for one piece of text."""

from __future__ import annotations

import argparse

from sml.config import Config
from sml.runtime import analyze, load_runtime


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract symptoms from one note")
    parser.add_argument("--text", required=True)
    args = parser.parse_args()
    bundle = load_runtime(Config.load())
    result = analyze(bundle, args.text)
    print("Affirmed:", ", ".join(result["affirmed"]) or "(none)")
    print("Negated:", ", ".join(result["negated"]) or "(none)")
    print("Uncertain:", ", ".join(result["uncertain"]) or "(none)")
    print("Historical:", ", ".join(result["historical"]) or "(none)")
    print("Other person:", ", ".join(result["other"]) or "(none)")
    if result["ml"]:
        print("SVM:", ", ".join(result["ml"]))
    for item in result["related"]:
        neighbors = ", ".join(
            f"{neighbor['symptom']} ({neighbor['npmi']:.2f})" for neighbor in item["neighbors"]
        ) or "(no graph neighbors yet — run the pipeline)"
        print(f"  related to {item['symptom']}: {neighbors}")
    if result["crisis"]:
        print("If you or someone else may be in danger, call or text 988 (US Suicide & Crisis Lifeline).")


if __name__ == "__main__":
    main()
