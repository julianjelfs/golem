def summarise(rows):
    """Count rows by status. Rows are dicts; every row has a status."""
    counts = {"open": 0, "closed": 0}
    for row in rows:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    return counts
