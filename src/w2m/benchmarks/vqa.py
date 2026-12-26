import re
from collections import defaultdict


def choice(text, options):
    text = text.strip()
    if text in options:
        return text
    m = re.fullmatch(r"(?:[Aa]nswer\s*:\s*)?\(?([A-Z])\)?[.!]?", text)
    if m and m[1] in options:
        return m[1]
    m = re.fullmatch(r"(?:[Aa]nswer\s*:\s*)?\(?([A-Z])\)?[.:]\s*(.+)", text)
    if (
        m
        and m[1] in options
        and m[2].rstrip(".").casefold() == options[m[1]].rstrip(".").casefold()
    ):
        return m[1]
    matches = [k for k, v in options.items() if text.casefold() == v.casefold()]
    return matches[0] if len(matches) == 1 else None


def score(row, text):
    if row["kind"] == "mcq":
        pred = choice(text, row["options"])
        return pred, pred == row["answer"], pred is None
    if row["kind"] == "yn":
        m = re.match(r"^\s*(yes|no)\b", text, re.I)
        pred = m[1].lower() if m else None
        return pred, pred == row["answer"].lower(), pred is None
    from w2m.vendor.mmmu.mmmu_eval_utils import eval_open, parse_open_response

    pred = parse_open_response(text)
    return pred, eval_open(row["answer"], pred), not bool(pred)


def summarize(rows, dataset, protocol):
    if not rows:
        raise ValueError("Empty predictions")
    groups = defaultdict(list)
    cats = defaultdict(list)
    for r in rows:
        groups[(r["category"], r["group"])].append(r)
        cats[r["category"]].append(r)
    result = dict(
        records=len(rows),
        accuracy=100 * sum(r["correct"] for r in rows) / len(rows),
        parse_failures=sum(r["parse_failure"] for r in rows),
        truncated=sum(r["truncated"] for r in rows),
        categories={
            k: dict(n=len(v), accuracy=100 * sum(r["correct"] for r in v) / len(v))
            for k, v in cats.items()
        },
    )
    if dataset == "mme":
        if any(
            len(v) != 2 or {r["answer"].lower() for r in v} != {"yes", "no"}
            for v in groups.values()
        ):
            raise ValueError(
                "MME requires complete yes/no image pairs within each category"
            )
        scores = {
            k: 100 * sum(r["correct"] for r in v) / len(v)
            + 100
            * sum(
                all(r["correct"] for r in g) for (c, _), g in groups.items() if c == k
            )
            / sum(c == k for c, _ in groups)
            for k, v in cats.items()
        }
        result["category_acc_plus_accplus"] = scores
        perception = {
            "existence",
            "count",
            "position",
            "color",
            "posters",
            "celebrity",
            "scene",
            "landmark",
            "artwork",
            "OCR",
        }
        result["perception_partial_sum"] = sum(
            v for k, v in scores.items() if k in perception
        )
        result["cognition_partial_sum"] = sum(
            v for k, v in scores.items() if k not in perception
        )
        result["complete_14_categories"] = len(cats) == 14
    if dataset == "mmbench" and protocol == "circular":
        for g in groups.values():
            expected = g[0].get("circular_group_size", len(g[0]["options"]))
            if len(g) != expected:
                raise ValueError("Incomplete MMBench rotations")
            if "circular_source_ids" in g[0] and {r["source_id"] for r in g} != set(
                g[0]["circular_source_ids"]
            ):
                raise ValueError("Released MMBench rotation IDs differ")
            if len({tuple(r["options"].values()) for r in g}) != len(g):
                raise ValueError("Duplicate MMBench rotations")
            if len({r["options"][r["answer"]] for r in g}) != 1:
                raise ValueError("Inconsistent rotated answer")
        result["circular_accuracy"] = (
            100
            * sum(all(r["correct"] for r in g) for g in groups.values())
            / len(groups)
        )
    return result
