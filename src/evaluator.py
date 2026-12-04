from .models import MinimalSource

IOU = 0.05


def iou(a: MinimalSource, b: MinimalSource) -> float:
    if a.file_path != b.file_path:
        return 0.0
    a0, a1 = a.first_character_index, a.last_character_index + 1
    b0, b1 = b.first_character_index, b.last_character_index + 1
    inter = min(a1, b1) - max(a0, b0)
    if inter <= 0:
        return 0.0
    union = (a1 - a0) + (b1 - b0) - inter
    return inter / union


def question_recall(
    retrieved: list[MinimalSource], truth: list[MinimalSource]
) -> float:
    if len(truth) == 0:
        return 0.0

    found = 0
    for t in truth:
        for r in retrieved:
            if iou(r, t) >= IOU:
                found += 1
                break

    return found / len(truth)
