from .models import MinimalSource

IOU = 0.05


def iou(a: MinimalSource, b: MinimalSource) -> float:
    """Calculate character-span Intersection over Union (IoU)
        between two sources.

    Returns 0.0 immediately if the two sources belong to different files or
    their inclusive character ranges do not overlap.

    Args:
        a: First source span.
        b: Second source span.

    Returns:
        The IoU score in the range `[0.0, 1.0]`.
    """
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
    """Compute the fraction of ground-truth sources
        matched by retrieved sources.

    A ground-truth source counts as matched if at least one retrieved source
    achieves an IoU score greater than or equal to `IOU` (`0.05`).

    Args:
        retrieved: List of source spans returned by the retriever.
        truth: List of ground-truth source spans for the question.

    Returns:
        Recall score in `[0.0, 1.0]`, or `0.0` if `truth` is empty.
    """
    if len(truth) == 0:
        return 0.0

    found = 0
    for t in truth:
        for r in retrieved:
            if iou(r, t) >= IOU:
                found += 1
                break

    return found / len(truth)
