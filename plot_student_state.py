"""
Plot AgentSchool student state dynamics from student_log.jsonl.

The script extracts:
    time, event, details.name, details.attention, details.stress

Install:
    pip install pandas matplotlib

Run from the AgentSchool project directory:
    python plot_student_state.py --input "logs\\20261223_200403\\1\\student_log.jsonl"

Outputs:
    student_state_dynamics.png  (300 DPI)
    student_state_data.csv

Attention and stress are kept on their original normalized 0–1 scales.
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


EVENT_LABELS = {
    "start_class": "Start class",
    "lecture": "Lecture",
    "ask_question": "Question",
    "feedback": "Feedback",
}


def load_student_state(input_path):
    records = []
    skipped = 0

    with input_path.open("r", encoding="utf-8-sig") as file:
        for line_no, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                item = json.loads(line)
                details = item.get("details") or {}

                if not isinstance(details, dict):
                    continue

                if "attention" not in details and "stress" not in details:
                    continue

                timestamp = item.get("time")
                if timestamp is None:
                    skipped += 1
                    print(f"Skipping line {line_no}: missing time.")
                    continue

                record = {
                    "time": pd.to_datetime(timestamp, errors="raise"),
                    "event": str(item.get("event") or "unknown"),
                    "student": str(details.get("name") or "Unknown"),
                    "attention": pd.to_numeric(
                        details.get("attention"), errors="coerce"
                    ),
                    "stress": pd.to_numeric(
                        details.get("stress"), errors="coerce"
                    ),
                }

                # Validate each available state value independently.
                for variable in ("attention", "stress"):
                    value = record[variable]
                    if pd.notna(value) and not 0 <= value <= 1:
                        record[variable] = float("nan")
                        print(
                            f"Warning line {line_no}: {variable}={value} "
                            "is outside the expected 0–1 range; treated as missing."
                        )

                if pd.isna(record["attention"]) and pd.isna(record["stress"]):
                    skipped += 1
                    continue

                records.append(record)

            except (json.JSONDecodeError, TypeError, ValueError) as exc:
                skipped += 1
                print(f"Skipping line {line_no}: {exc}")

    if not records:
        raise ValueError(
            "No valid attention or stress records found. "
            "Check the JSONL structure and details fields."
        )

    df = pd.DataFrame(records)
    df = df.sort_values(["time", "student"]).reset_index(drop=True)

    if skipped:
        print(f"Skipped {skipped} invalid or incomplete record(s).")

    return df


def make_axis_labels(df):
    ticks = sorted(df["time"].drop_duplicates())
    labels = []

    for timestamp in ticks:
        events = (
            df.loc[df["time"] == timestamp, "event"]
            .drop_duplicates()
            .tolist()
        )
        event_name = events[0] if events else "unknown"
        event_label = EVENT_LABELS.get(
            event_name, event_name.replace("_", " ").title()
        )
        labels.append(f"{timestamp:%H:%M}\n{event_label}")

    return ticks, labels


def plot_state_dynamics(df, output_path):
    fig, axes = plt.subplots(
        nrows=2,
        ncols=1,
        figsize=(10, 8),
        sharex=True,
    )

    variables = [
        ("attention", "Attention score (0–1)", "(a) Student Attention Dynamics"),
        ("stress", "Stress level (0–1)", "(b) Student Stress Dynamics"),
    ]

    for ax, (variable, ylabel, title) in zip(axes, variables):
        for student, group in df.groupby("student", sort=True):
            valid = group.dropna(subset=[variable])
            if valid.empty:
                continue

            ax.plot(
                valid["time"],
                valid[variable],
                marker="o",
                linewidth=2,
                markersize=6,
                label=student,
            )

            for _, row in valid.iterrows():
                ax.annotate(
                    f'{row[variable]:.3f}',
                    (row["time"], row[variable]),
                    textcoords="offset points",
                    xytext=(0, 7),
                    ha="center",
                    fontsize=8,
                )

        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left")
        ax.set_ylim(0, 1)
        ax.grid(True, linestyle="--", alpha=0.45)
        ax.legend(title="Student")

    ticks, labels = make_axis_labels(df)
    axes[-1].set_xticks(ticks)
    axes[-1].set_xticklabels(labels)
    axes[-1].set_xlabel("Lesson time and activity")

    fig.suptitle("Student State Dynamics During the Lesson", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Plot AgentSchool attention and stress dynamics."
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Path to the AgentSchool student_log.jsonl file.",
    )
    parser.add_argument(
        "--output",
        default="student_state_dynamics.png",
        help="Output figure filename.",
    )
    parser.add_argument(
        "--csv",
        default="student_state_data.csv",
        help="Output extracted data CSV filename.",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.is_file():
        raise FileNotFoundError(
            f"Input file not found: {input_path.resolve()}\n"
            "Check the path supplied with --input."
        )

    output_path = Path(args.output)
    csv_path = Path(args.csv)

    print(f"Reading log: {input_path.resolve()}")
    df = load_student_state(input_path)

    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    plot_state_dynamics(df, output_path)

    print("\nExtracted student state data:")
    print(df.to_string(index=False))
    print(f"\nChart saved: {output_path.resolve()}")
    print(f"CSV saved:   {csv_path.resolve()}")


if __name__ == "__main__":
    main()
