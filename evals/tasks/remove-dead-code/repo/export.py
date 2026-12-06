import csv
import io


def to_csv(rows):
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=sorted(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


def legacy_export(rows):
    """Old pipe-separated format. Nothing uses this any more."""
    return "\n".join("|".join(str(v) for v in row.values()) for row in rows)
