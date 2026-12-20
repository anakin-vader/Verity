"""Fakeddit v2 label contracts, preserving the supplied TSV integer labels.

Integer mappings were checked against the local six-way/subreddit cross-tabs and
the category descriptions in Nakamura et al. (2020), section 3.3. The paper does
not publish every integer mapping, so that cross-tab verification matters.
"""

LABELS_2 = {0: "Fake", 1: "True"}
LABELS_3 = {0: "True", 1: "Fake with true text", 2: "Fake with false text"}
LABELS_6 = {
    0: "True",
    1: "Satire / parody",
    2: "False connection",
    3: "Imposter content",
    4: "Manipulated content",
    5: "Misleading content",
}

LABEL_SOURCE_URLS = [
    "https://github.com/entitize/Fakeddit",
    "https://arxiv.org/html/1911.03854#S3.SS3",
]

TASK_ALIASES = {
    "binary": "binary", "2": "binary", "2_way": "binary",
    "three_class": "three_class", "three": "three_class", "3": "three_class",
    "3_way": "three_class",
    "six_class": "six_class", "six": "six_class", "6": "six_class",
    "6_way": "six_class", "multiclass": "six_class",
}
TASK_COLUMNS = {
    "binary": "2_way_label",
    "three_class": "3_way_label",
    "six_class": "6_way_label",
}


def canonical_task(task: str) -> str:
    try:
        return TASK_ALIASES[task.lower()]
    except KeyError as exc:
        raise ValueError(f"Unsupported task {task!r}; use binary, three_class or six_class") from exc


def label_map(task: str = "binary") -> dict[int, str]:
    return {"binary": LABELS_2, "three_class": LABELS_3, "six_class": LABELS_6}[
        canonical_task(task)
    ].copy()


def parse_label(value: str | int | float | None, classes: int) -> int | None:
    """Accept integer fields and pandas-style 0.0, but never truncate floats."""
    if value is None:
        return None
    value = str(value).strip()
    try:
        result = int(value)
    except ValueError:
        try:
            number = float(value)
            if not number.is_integer():
                return None
            result = int(number)
        except (ValueError, OverflowError):
            return None
    return result if 0 <= result < classes else None


def labels_consistent(label2: int | None, label3: int | None, label6: int | None) -> bool:
    """Check observable taxonomy invariants; six-way 5 permits three-way 1 or 2."""
    if label2 is None or label3 is None or label6 is None:
        return False
    if label6 == 0:
        return label2 == 1 and label3 == 0
    if label2 != 0:
        return False
    if label6 == 5:
        return label3 in (1, 2)
    return label3 == 2
