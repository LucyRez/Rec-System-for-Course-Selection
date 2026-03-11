import csv
import random


def generate_students_csv(output_path: str, num_students: int = 16000) -> None:
    """Generate a CSV file with student records.

    The schema is:
        student_id, major_id, stream, group, gpa

    Students are distributed evenly across 80 majors.  Each major contains
    exactly 200 students divided into two streams of 100 each.  Within each
    stream there are 5 groups of 20 students.  The GPA for each student is
    sampled from a normal distribution specific to their group and then
    clipped to the range [1.0, 10.0].
    """

    import uuid

    majors = 80
    streams_per_major = 2
    groups_per_stream = 5
    students_per_major = num_students // majors
    students_per_stream = students_per_major // streams_per_major
    students_per_group = students_per_stream // groups_per_stream

    # pre-generate UUIDs for streams/groups to keep distribution deterministic
    stream_ids = {
        major: [str(uuid.uuid4()) for _ in range(streams_per_major)]
        for major in range(1, majors + 1)
    }
    group_ids = {
        (major, stream_idx): [str(uuid.uuid4()) for _ in range(groups_per_stream)]
        for major in range(1, majors + 1)
        for stream_idx in range(streams_per_major)
    }

    if students_per_major * majors != num_students:
        raise ValueError("num_students must be divisible by number of majors")

    # generate all rows in memory so we can compute averages before
    # writing the CSV.  Each record is a tuple that we will later expand.
    records = []

    for major in range(1, majors + 1):
        for stream_idx in range(streams_per_major):
            stream_uuid = stream_ids[major][stream_idx]
            for group_idx in range(groups_per_stream):
                group_uuid = group_ids[(major, stream_idx)][group_idx]
                # generate GPA for each student in this group
                # Use a normal distribution with mean midway (5.5) and a
                # reasonable standard deviation.  Clip values to the allowed
                # range [1, 10] and round to two decimal places.
                for _ in range(students_per_group):
                    sid_uuid = str(uuid.uuid4())
                    gpa = random.gauss(5.5, 1.5)
                    # clamp to 1..10
                    gpa = max(1.0, min(10.0, gpa))
                    gpa = round(gpa, 2)
                    records.append((sid_uuid, major, stream_uuid, group_uuid, gpa))

    # compute averages by stream and group
    stream_stats = {}
    group_stats = {}
    for _, major, stream_uuid, group_uuid, gpa in records:
        stream_key = (major, stream_uuid)
        group_key = (major, stream_uuid, group_uuid)
        ssum, scnt = stream_stats.get(stream_key, (0.0, 0))
        gsum, gcnt = group_stats.get(group_key, (0.0, 0))
        stream_stats[stream_key] = (ssum + gpa, scnt + 1)
        group_stats[group_key] = (gsum + gpa, gcnt + 1)

    # open file and write with additional columns
    with open(output_path, "w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow([
            "student_id", "major_id", "stream", "group", "gpa",
            "gpa_stream", "gpa_group"
        ])
        for sid_uuid, major, stream_uuid, group_uuid, gpa in records:
            ssum, scnt = stream_stats[(major, stream_uuid)]
            gsum, gcnt = group_stats[(major, stream_uuid, group_uuid)]
            avg_stream = round(ssum / scnt, 2)
            avg_group = round(gsum / gcnt, 2)
            writer.writerow([
                sid_uuid, major, stream_uuid, group_uuid, gpa,
                avg_stream, avg_group
            ])


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Create student dataset CSV.")
    parser.add_argument("--output", "-o", default="students.csv",
                        help="Output CSV file path")
    parser.add_argument("--count", "-c", type=int,
                        default=16000,
                        help="Number of students to generate (must be divisible by 80)")
    args = parser.parse_args()

    generate_students_csv(args.output, args.count)
