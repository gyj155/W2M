import math


def learning_rate_scale(step, recipe):
    """Return the learning rate multiplier for a zero-based update index."""
    warmup = recipe.get("warmup_steps", 0)
    update = step + 1
    if update <= warmup:
        return update / warmup
    schedule = recipe.get("lr_schedule", "constant")
    if schedule == "constant":
        return 1.0
    if schedule != "cosine":
        raise ValueError("Unknown learning-rate schedule: " + schedule)
    total = recipe["steps"]
    floor = recipe["min_lr_ratio"]
    if not 0 <= floor <= 1 or not 0 <= warmup < total:
        raise ValueError("Invalid cosine schedule")
    progress = min(1.0, max(0.0, (update - warmup) / (total - warmup)))
    return floor + (1 - floor) * (1 + math.cos(math.pi * progress)) / 2
