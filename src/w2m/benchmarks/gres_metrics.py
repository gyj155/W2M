"""GRES metrics adapted from ReLA (henghuiding/ReLA, gres_model/evaluation/refer_evaluation.py)."""


def text_no_target(text):
    text = text.strip()
    if text.startswith("No matching object for "):
        return True
    if text.startswith("Here is "):
        return False
    return None


def aggregate(rows, decision="mask_empty"):
    if decision not in ("mask_empty", "generated_text"):
        raise ValueError("Unknown no-target decision")
    total = len(rows)
    if not total:
        raise ValueError("Empty GRES evaluation")
    intersection = union = score = 0.0
    null = positive = null_correct = target_correct = invalid = 0
    precision = {threshold: 0 for threshold in (0.7, 0.8, 0.9)}
    for row in rows:
        gt_null = row["gt_null"]
        pred_null = row[decision]
        valid = row["format_valid"] and pred_null is not None
        null += gt_null
        positive += not gt_null
        i, u = row["intersection"], row["union"]
        if not valid:
            invalid += 1
            i = 0
            value = 0.0
        elif gt_null:
            if pred_null:
                null_correct += 1
                i = 0
                u = 0
                value = 1.0
            else:
                i = 0
                value = 0.0
        else:
            if pred_null:
                i = 0
            else:
                target_correct += 1
            value = i / u if u else 0.0
        intersection += i
        union += u
        score += value
        if not gt_null:
            for threshold in precision:
                precision[threshold] += value >= threshold
    return dict(
        records=total,
        gIoU=100 * score / total,
        cIoU=100 * intersection / union if union else None,
        N_acc=null_correct / null if null else None,
        T_acc=target_correct / positive if positive else None,
        null_count=null,
        positive_count=positive,
        invalid_outputs=invalid,
        **{
            f"Pr@{threshold:.1f}": 100 * value / positive if positive else None
            for threshold, value in precision.items()
        },
    )
