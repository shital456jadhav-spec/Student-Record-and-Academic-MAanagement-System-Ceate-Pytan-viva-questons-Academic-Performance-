# "C:\Users\Dell\Desktop\UNIT 4.py"
"""Academic Performance Analytics Dashboard - Unit 5

Reads student_records_unit4.csv (from the Unit 4 program) or a compatible
CSV containing student details, marks_json, attended, and sessions.
Creates a cleaned CSV, a text summary, and a PNG dashboard in an output folder.

Install dependencies with: pip install -r requirements_unit5.txt
Run with: python academic_analytics_dashboard.py [input_csv] [output_folder]
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


DEFAULT_INPUT = Path(__file__).with_name("UNIT 4.csv")
DEFAULT_OUTPUT = Path(__file__).with_name("unit5_dashboard_output")


def read_dataset(csv_path):
    """Read a CSV file and check that it contains student records."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Cannot find {csv_path}. Copy your Unit 4 CSV beside this program, "
            "or pass its path as the first command-line argument."
        )
    try:
        data = pd.read_csv(csv_path)
    except (OSError, pd.errors.ParserError, UnicodeDecodeError) as error:
        raise ValueError(f"Could not read the CSV file: {error}") from error
    if data.empty:
        raise ValueError("The CSV file has no student records.")
    return data


def clean_and_analyze(raw_data):
    """Clean a Unit 4 style dataset and calculate student and subject results."""
    data = raw_data.copy()
    data.columns = [str(column).strip().lower() for column in data.columns]

    required = {"roll_number", "name", "department"}
    missing = required - set(data.columns)
    if missing:
        raise ValueError("CSV is missing required column(s): " + ", ".join(sorted(missing)))

    if "marks_json" not in data.columns:
        raise ValueError("CSV needs a 'marks_json' column containing subject marks.")

    data["roll_number"] = data["roll_number"].astype("string").str.strip()
    data["name"] = data["name"].astype("string").str.strip()
    data["department"] = data["department"].astype("string").str.strip()
    data = data.dropna(subset=["roll_number", "name"])
    data = data[(data["roll_number"] != "") & (data["name"] != "")]
    data = data.drop_duplicates(subset=["roll_number"], keep="last").reset_index(drop=True)

    def parse_marks(value):
        if pd.isna(value) or not str(value).strip():
            return {}
        try:
            decoded = json.loads(value) if isinstance(value, str) else value
        except (json.JSONDecodeError, TypeError):
            return {}
        if not isinstance(decoded, dict):
            return {}
        cleaned = {}
        for subject, mark in decoded.items():
            try:
                number = float(mark)
            except (ValueError, TypeError):
                continue
            if np.isfinite(number) and 0 <= number <= 100:
                cleaned[str(subject).strip()] = number
        return cleaned

    data["marks"] = data["marks_json"].apply(parse_marks)
    data["average"] = data["marks"].apply(
        lambda marks: float(np.mean(list(marks.values()))) if marks else np.nan
    )
    data["grade"] = data["average"].apply(assign_grade)

    if "attended" in data.columns and "sessions" in data.columns:
        attended = pd.to_numeric(data["attended"], errors="coerce")
        sessions = pd.to_numeric(data["sessions"], errors="coerce")
        data["attendance"] = np.where(sessions > 0, attended / sessions * 100, np.nan)
    elif "attendance" in data.columns:
        data["attendance"] = pd.to_numeric(data["attendance"], errors="coerce")
    else:
        data["attendance"] = np.nan

    data.loc[~data["attendance"].between(0, 100), "attendance"] = np.nan
    data["department"] = data["department"].fillna("Unknown").replace("", "Unknown")

    subject_rows = []
    for _, student in data.iterrows():
        for subject, mark in student["marks"].items():
            subject_rows.append({"roll_number": student["roll_number"], "name": student["name"],
                                 "subject": subject, "mark": mark})
    subject_data = pd.DataFrame(subject_rows, columns=["roll_number", "name", "subject", "mark"])
    return data, subject_data


def assign_grade(average):
    if pd.isna(average):
        return "No marks"
    if average >= 90:
        return "A+"
    if average >= 80:
        return "A"
    if average >= 70:
        return "B"
    if average >= 60:
        return "C"
    if average >= 50:
        return "D"
    return "F"


def save_cleaned_data(data, output_dir):
    """Export the cleaned student table in a spreadsheet-friendly CSV."""
    export = data[["roll_number", "name", "department", "average", "grade", "attendance"]].copy()
    export["average"] = export["average"].round(2)
    export["attendance"] = export["attendance"].round(2)
    export.to_csv(output_dir / "cleaned_student_results.csv", index=False)


def make_summary(data, subject_data, output_dir):
    """Write class statistics and a short academic support list."""
    valid_averages = data["average"].dropna()
    valid_attendance = data["attendance"].dropna()
    subject_averages = subject_data.groupby("subject")["mark"].mean().sort_values(ascending=False)
    grade_counts = data["grade"].value_counts()
    top_students = data.dropna(subset=["average"]).sort_values("average", ascending=False).head(5)
    needs_support = data[(data["average"] < 50) | (data["attendance"] < 75)]

    lines = ["STUDENT ACADEMIC PERFORMANCE SUMMARY", "=" * 38,
             f"Total students: {len(data)}",
             f"Students with marks: {len(valid_averages)}",
             f"Class average: {valid_averages.mean():.2f}" if len(valid_averages) else "Class average: unavailable",
             f"Median student average: {valid_averages.median():.2f}" if len(valid_averages) else "Median student average: unavailable",
             f"Highest student average: {valid_averages.max():.2f}" if len(valid_averages) else "Highest student average: unavailable",
             f"Lowest student average: {valid_averages.min():.2f}" if len(valid_averages) else "Lowest student average: unavailable",
             f"Standard deviation: {valid_averages.std(ddof=0):.2f}" if len(valid_averages) else "Standard deviation: unavailable",
             f"Average attendance: {valid_attendance.mean():.2f}%" if len(valid_attendance) else "Average attendance: unavailable",
             "", "TOP STUDENTS"]
    if top_students.empty:
        lines.append("No valid marks found.")
    else:
        lines.extend(f"{row.roll_number} - {row['name']}: {row['average']:.2f} ({row.grade})"
                     for _, row in top_students.iterrows())

    lines.extend(["", "SUBJECT AVERAGES"])
    lines.extend(f"{subject}: {average:.2f}" for subject, average in subject_averages.items())
    if subject_averages.empty:
        lines.append("No valid subject marks found.")

    lines.extend(["", "GRADE DISTRIBUTION"])
    lines.extend(f"{grade}: {count}" for grade, count in grade_counts.items())
    lines.extend(["", "STUDENTS WHO MAY NEED SUPPORT (average below 50 or attendance below 75%)"])
    if needs_support.empty:
        lines.append("None based on the available data.")
    else:
        lines.extend(f"{row.roll_number} - {row['name']}: average="
                     f"{row['average']:.2f}" if pd.notna(row["average"]) else
                     f"{row.roll_number} - {row['name']}: average unavailable"
                     for _, row in needs_support.iterrows())
        # Add attendance to each support-list entry when available.
        lines.extend(f"Attendance {row['name']}: {row['attendance']:.1f}%"
                     for _, row in needs_support.dropna(subset=["attendance"]).iterrows())

    (output_dir / "academic_summary.txt").write_text("\n".join(lines), encoding="utf-8")
    return subject_averages


def create_dashboard(data, subject_data, subject_averages, output_dir):
    """Create a six-panel academic dashboard image."""
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.suptitle("Student Academic Performance Dashboard", fontsize=18, fontweight="bold")

    valid = data.dropna(subset=["average"]).sort_values("average", ascending=False).head(10)
    if valid.empty:
        axes[0, 0].text(0.5, 0.5, "No marks available", ha="center", va="center")
    else:
        sns.barplot(data=valid, x="average", y="name", hue="name", legend=False,
                    palette="crest", ax=axes[0, 0])
        axes[0, 0].set_xlim(0, 100)
    axes[0, 0].set_title("Top student averages")
    axes[0, 0].set_xlabel("Average mark")
    axes[0, 0].set_ylabel("Student")

    if subject_averages.empty:
        axes[0, 1].text(0.5, 0.5, "No subject marks available", ha="center", va="center")
    else:
        sns.barplot(x=subject_averages.values, y=subject_averages.index,
                    hue=subject_averages.index, legend=False, palette="mako", ax=axes[0, 1])
        axes[0, 1].set_xlim(0, 100)
    axes[0, 1].set_title("Average mark by subject")
    axes[0, 1].set_xlabel("Average mark")
    axes[0, 1].set_ylabel("Subject")

    grade_order = [grade for grade in ["A+", "A", "B", "C", "D", "F", "No marks"]
                   if grade in data["grade"].values]
    grade_counts = data["grade"].value_counts().reindex(grade_order, fill_value=0)
    if grade_counts.sum() == 0:
        axes[0, 2].text(0.5, 0.5, "No grades available", ha="center", va="center")
    else:
        axes[0, 2].pie(grade_counts.values, labels=grade_counts.index, autopct="%1.0f%%",
                       startangle=90, colors=sns.color_palette("pastel", len(grade_counts)))
    axes[0, 2].set_title("Grade distribution")

    attendance = data["attendance"].dropna()
    if attendance.empty:
        axes[1, 0].text(0.5, 0.5, "No attendance data", ha="center", va="center")
    else:
        sns.histplot(attendance, bins=10, color="#4c72b0", ax=axes[1, 0])
        axes[1, 0].set_xlim(0, 100)
    axes[1, 0].set_title("Attendance distribution")
    axes[1, 0].set_xlabel("Attendance (%)")

    if subject_data.empty:
        axes[1, 1].text(0.5, 0.5, "No marks available", ha="center", va="center")
    else:
        sns.boxplot(data=subject_data, x="subject", y="mark", color="#8ecae6", ax=axes[1, 1])
        axes[1, 1].tick_params(axis="x", rotation=35)
        axes[1, 1].set_ylim(0, 100)
    axes[1, 1].set_title("Mark spread by subject")
    axes[1, 1].set_xlabel("Subject")
    axes[1, 1].set_ylabel("Mark")

    department_averages = data.groupby("department")["average"].mean().dropna().sort_values(ascending=False)
    if department_averages.empty:
        axes[1, 2].text(0.5, 0.5, "No department averages", ha="center", va="center")
    else:
        sns.barplot(x=department_averages.values, y=department_averages.index,
                    hue=department_averages.index, legend=False, palette="flare", ax=axes[1, 2])
        axes[1, 2].set_xlim(0, 100)
    axes[1, 2].set_title("Average by department")
    axes[1, 2].set_xlabel("Average mark")
    axes[1, 2].set_ylabel("Department")

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(output_dir / "academic_dashboard.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def main():
    input_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_INPUT
    output_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_OUTPUT
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_data = read_dataset(input_path)
    data, subject_data = clean_and_analyze(raw_data)
    save_cleaned_data(data, output_dir)
    subject_averages = make_summary(data, subject_data, output_dir)
    create_dashboard(data, subject_data, subject_averages, output_dir)
    print(f"Analysis complete for {len(data)} student record(s).")
    print(f"Dashboard and reports saved in: {output_dir.resolve()}")
    print("Files: academic_dashboard.png, academic_summary.txt, cleaned_student_results.csv")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError, PermissionError) as error:
        print(f"Cannot complete analysis: {error}")
        print("Check the input CSV and try again.")
