"""
Plot the distribution of teaching activities in an AgentSchool output.txt log.

Run from the AgentSchool project directory:
    python plot_teaching_activity_distribution.py --input "logs\\20261223_200403\\1\\output.txt"

Outputs:
    teaching_activity_distribution.png
    teaching_activity_distribution.csv

The script counts teacher-level activity announcements, not the number of
student messages. It recognizes the activity names recorded in the log.
"""

import argparse
import re
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ACTIVITY_LABELS = {
    "start_class": "Start class",
    "lecture": "Lecture",
    "ask_question": "Question",
    "feedback": "Feedback",
}


def extract_activities(input_path):
    text = input_path.read_text(encoding="utf-8-sig", errors="replace")
    counts = Counter()

    # Initial class-opening action (logged separately from numbered rounds).
    if re.search(r"张老师\s*开始上课", text):
        counts["start_class"] += 1

    # Teacher actions recorded as numbered simulation rounds.
    for match in re.finditer(r"第\s*\d+\s*轮\s*:\s*张老师\s*进行\s*([A-Za-z_]+)", text):
        counts[match.group(1)] += 1

    if not counts:
        raise ValueError(
            "No teaching activity announcements were found. "
            "Check that the input is the AgentSchool output.txt log."
        )

    # Keep known activity names in a consistent order; retain any additional
    # activity types found in the log after the known ones.
    ordered = [name for name in ACTIVITY_LABELS if counts.get(name, 0) > 0]
    ordered += sorted(name for name in counts if name not in ACTIVITY_LABELS)

    rows = []
    total = sum(counts.values())
    for activity in ordered:
        count = counts[activity]
        rows.append({
            "activity": activity,
            "activity_label": ACTIVITY_LABELS.get(
                activity, activity.replace("_", " ").title()
            ),
            "count": count,
            "percentage": count / total * 100,
        })

    return pd.DataFrame(rows)


def plot_distribution(df, output_path):
    labels = df["activity_label"].tolist()
    counts = df["count"].tolist()

    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    bars = ax.barh(labels, counts)

    ax.set_xlabel("Number of teaching activity occurrences")
    ax.set_ylabel("Teaching activity")
    ax.set_title("Distribution of Teaching Activities", loc="left")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)

    max_count = max(counts) if counts else 1
    ax.set_xlim(0, max_count * 1.25)

    for bar, count, percentage in zip(bars, counts, df["percentage"]):
        ax.text(
            bar.get_width() + max_count * 0.025,
            bar.get_y() + bar.get_height() / 2,
            f"{count} ({percentage:.1f}%)",
            va="center",
            fontsize=9,
        )

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Plot the distribution of AgentSchool teaching activities."
    )
    parser.add_argument("--input", required=True, help="Path to output.txt")
    parser.add_argument(
        "--output",
        default="teaching_activity_distribution.png",
        help="Output figure filename",
    )
    parser.add_argument(
        "--csv",
        default="teaching_activity_distribution.csv",
        help="Output CSV filename",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.is_file():
        raise FileNotFoundError(f"Input file not found: {input_path.resolve()}")

    df = extract_activities(input_path)
    df.to_csv(args.csv, index=False, encoding="utf-8-sig")
    plot_distribution(df, args.output)

    print("\nTeaching activity distribution:")
    print(df.to_string(index=False))
    print(f"\nChart saved: {Path(args.output).resolve()}")
    print(f"CSV saved:   {Path(args.csv).resolve()}")


if __name__ == "__main__":
    main()
