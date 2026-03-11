import csv
import random


def generate_student_minors_csv(students_csv: str, output_path: str) -> None:
    """Create a CSV containing minor grades for each student.

    The output schema is:
        student_id, course_id, type_id, module, year, minor_mean, ten_scale

    - There are 160 different minors (course_id 1..160) and the list of
      students is divided evenly among them.
    - Each student produces 8 rows: 4 modules for 2020 and 4 for 2021.
    - type_id is randomly chosen from {1,2,3} for each record.
    - minor_mean is a fixed random value between 5 and 8 per course.
    - ten_scale is derived so dfMark = grade - minor_mean has target correlations:
      corr(dfMark, minor_mean)≈0.3, corr(dfMark, gpa)≈0.4, corr(dfMark, isInterested)≈0.2.
    """

    # read student ids, major_id, gpa
    students = []  # list of (student_id, major_id, gpa)
    with open(students_csv, newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        # assume columns: student_id, major_id, ..., gpa
        gpa_idx = header.index("gpa") if header and "gpa" in header else -1
        for row in reader:
            if not row:
                continue
            sid = row[0]
            try:
                major_val = int(row[1]) if len(row) > 1 and row[1] != "" else None
            except ValueError:
                major_val = None
            gpa = float(row[gpa_idx]) if gpa_idx >= 0 and len(row) > gpa_idx and row[gpa_idx] else 5.0
            students.append((sid, major_val, gpa))

    # shuffle students before assigning courses so distribution isn't order-biased
    random.shuffle(students)

    total = len(students)
    if total == 0:
        raise ValueError("No students found in input file")

    courses = 160
    per_course = total // courses
    if per_course * courses != total:
        raise ValueError("number of students must be divisible by 160")

    # assign course to each student in order (keep major_id, gpa with student)
    course_assignments = []  # list of (student_id, major_id, gpa, course)
    sid_iter = iter(students)
    for course in range(1, courses + 1):
        for _ in range(per_course):
            sid, maj, gpa = next(sid_iter)
            course_assignments.append((sid, maj, gpa, course))

    # create minor_mean for each course
    minor_mean = {c: random.uniform(5.0, 8.0) for c in range(1, courses + 1)}

    with open(output_path, "w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow([
            "student_id", "major_id", "course_id", "type_id", "module", "year",
            "minor_mean", "ten_scale", "dfMark", "isInterested"
        ])

        for student_id, major_id, gpa, course in course_assignments:
            mean_val = minor_mean[course]
            # two years, four modules each
            for year in (2020, 2021):
                for module in range(1, 5):
                    type_id = random.choice([1, 2, 3])
                    # determine interest: round half-up(course/2) equals major_id
                    try:
                        course_half_round = int((course / 2.0) + 0.5)
                        is_interested = (major_id is not None and course_half_round == int(major_id))
                    except Exception:
                        is_interested = False
                    # dfMark = grade - mean_val. Target: corr(dfMark, mean_val)≈0.3,
                    # corr(dfMark, gpa)≈0.4, corr(dfMark, isInterested)≈0.2.
                    # Build dfMark as linear combo + noise, then grade = mean_val + dfMark.
                    noise = random.gauss(0, 0.3)

                    df_mark_raw = (
                        0.25 * mean_val +
                        0.45 * gpa +
                        1.0 * int(is_interested) +
                        noise
                    )

                    grade = mean_val + df_mark_raw

                    dfMark = df_mark_raw
                    grade = mean_val + df_mark_raw
                    grade = round(grade, 2)
                    dfMark = round(df_mark_raw, 2)
                    writer.writerow([
                        student_id, major_id, course, type_id, module, year,
                        round(mean_val, 2), grade, dfMark, int(is_interested)
                    ])


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Generate minor grades for students."
    )
    parser.add_argument("--students", "-s", required=True,
                        help="Path to students CSV generated earlier")
    parser.add_argument("--output", "-o", default="student_minors.csv",
                        help="Output CSV path")
    args = parser.parse_args()

    generate_student_minors_csv(args.students, args.output)
