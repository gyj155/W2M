def mr_summary(rows):
    def scores(items):
        union = sum(r["union"] for r in items)
        return dict(
            count=len(items),
            cIoU=100 * sum(r["intersection"] for r in items) / union if union else None,
            gIoU=100 * sum(r["iou"] for r in items) / len(items),
            failure_percent=100
            * sum(not r["format_valid"] for r in items)
            / len(items),
        )

    result = scores(rows)
    sources = sorted({r["source"] for r in rows})
    result["per_source"] = {
        s: scores([r for r in rows if r["source"] == s]) for s in sources
    }
    result["rounds"] = {}
    for turn in sorted({r["turn"] for r in rows}):
        by_source = {
            s: scores([r for r in rows if r["source"] == s and r["turn"] == turn])
            for s in sources
            if any(r["source"] == s and r["turn"] == turn for r in rows)
        }
        values = [v["cIoU"] for v in by_source.values() if v["cIoU"] is not None]
        result["rounds"][str(turn + 1)] = dict(
            per_source=by_source,
            sources=len(values),
            mean_cIoU=sum(values) / len(values)
            if len(values) == len(sources)
            else None,
        )
    return result
