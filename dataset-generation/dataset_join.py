import argparse
import os

import pandas as pd


def join_students_minors(students_csv: str, minors_csv: str, out_csv: str) -> None:
	"""Join students metadata into the student_minors dataset.

	Adds columns: major_id, stream, group, gpa, gpa_stream, gpa_group
	from `students_csv` to `minors_csv` by `student_id`.
	"""
	students = pd.read_csv(students_csv)
	minors = pd.read_csv(minors_csv)

	# keep only the columns we want from students
	want = ["student_id", "major_id", "stream", "group", "gpa", "gpa_stream", "gpa_group"]
	present = [c for c in want if c in students.columns]
	if "student_id" not in students.columns:
		raise ValueError("students CSV must contain student_id column")
	if "student_id" not in minors.columns:
		raise ValueError("minors CSV must contain student_id column")

	students_sub = students[present].drop_duplicates(subset=["student_id"])

	# left join minors with students
	merged = minors.merge(students_sub, on="student_id", how="left")

	os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
	merged.to_csv(out_csv, index=False)
	print(f"Wrote joined CSV to {out_csv}")


def main():
	p = argparse.ArgumentParser()
	p.add_argument("--students", "-s", default="students.csv")
	p.add_argument("--minors", "-m", default="student_minors.csv")
	p.add_argument("--out", "-o", default="student_minors_enriched.csv")
	args = p.parse_args()
	join_students_minors(args.students, args.minors, args.out)


if __name__ == "__main__":
	main()

