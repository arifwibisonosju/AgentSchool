"""
Plot AgentSchool attention values from student_log.jsonl.

Run:
    pip install pandas matplotlib
    python plot_student_attention.py

Optional:
    python plot_student_attention.py --input logs/.../student_log.jsonl

The script reads JSON Lines records and extracts:
time, event, details.name, details.attention.
"""
import argparse
import json
import pandas as pd
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="student_log.jsonl")
    parser.add_argument("--output", default="student_attention_dynamics.png")
    parser.add_argument("--csv", default="student_attention_data.csv")
    args = parser.parse_args()

    records = []
    with open(args.input, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
                details = item.get("details", {})
                if "attention" in details:
                    records.append({
                        "time": item.get("time"),
                        "event": item.get("event", "unknown"),
                        "student": details.get("name", "Unknown"),
                        "attention": float(details["attention"])
                    })
            except (json.JSONDecodeError, TypeError, ValueError) as exc:
                print(f"Skipping line {line_no}: {exc}")

    if not records:
        raise ValueError("No attention values found in the input JSONL.")

    df = pd.DataFrame(records)
    df["time"] = pd.to_datetime(df["time"])
    df = df.sort_values(["time", "student"])
    df.to_csv(args.csv, index=False)

    event_labels = {
        "start_class": "Start class",
        "lecture": "Lecture",
        "ask_question": "Question",
        "feedback": "Feedback"
    }

    fig, ax = plt.subplots(figsize=(10, 5.8))
    for student, group in df.groupby("student"):
        ax.plot(group["time"], group["attention"], marker="o",
                linewidth=2, markersize=6, label=student)
        for _, row in group.iterrows():
            ax.annotate(f'{row["attention"]:.3f}',
                        (row["time"], row["attention"]),
                        textcoords="offset points", xytext=(0, 8),
                        ha="center", fontsize=8)

    ticks = sorted(df["time"].unique())
    labels = []
    for t in ticks:
        events = df.loc[df["time"] == t, "event"].drop_duplicates().tolist()
        event = event_labels.get(events[0], events[0]) if events else ""
        labels.append(f"{pd.Timestamp(t):%H:%M}\\n{event}")

    ax.set_xticks(ticks)
    ax.set_xticklabels(labels)
    ax.set_xlabel("Lesson time and activity")
    ax.set_ylabel("Attention score (normalized, 0–1)")
    ax.set_title("Student Attention Dynamics During the Lesson")
    ax.set_ylim(0, 1)
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend(title="Student")
    fig.tight_layout()
    fig.savefig(args.output, dpi=300, bbox_inches="tight")
    plt.show()

    print(f"Chart saved: {args.output}")
    print(f"Data saved: {args.csv}")


if __name__ == "__main__":
    main()
