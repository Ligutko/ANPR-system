"""Plate text normalisation and matching against the allowed list.

Ukrainian plates use 12 Cyrillic letters that look like Latin ones (А В Е І К М Н О Р С Т Х).
Everything is reduced to one Latin form so OCR output, the list and manual input compare equally.
"""
import re

CYR_TO_LAT = str.maketrans({
    "А": "A", "В": "B", "Е": "E", "І": "I", "К": "K", "М": "M",
    "Н": "H", "О": "O", "Р": "P", "С": "C", "Т": "T", "Х": "X",
    "а": "A", "в": "B", "е": "E", "і": "I", "к": "K", "м": "M",
    "н": "H", "о": "O", "р": "P", "с": "C", "т": "T", "х": "X",
})

UA_STANDARD = re.compile(r"^[A-Z]{2}\d{4}[A-Z]{2}$")

# In the standard format positions 0,1,6,7 are letters and 2-5 are digits; fix typical OCR swaps.
TO_LETTER = str.maketrans({"0": "O", "1": "I", "8": "B", "4": "A", "7": "T"})  # only into valid UA letters
TO_DIGIT = str.maketrans({"O": "0", "D": "0", "Q": "0", "I": "1", "L": "1", "B": "8", "S": "5", "Z": "2", "A": "4", "T": "7", "G": "6"})


def normalize(text: str) -> str:
    """Upper-case, Cyrillic to Latin, keep only A-Z and 0-9; repair letter/digit swaps for 8-char plates."""
    if not text:
        return ""
    s = re.sub(r"[^A-Z0-9]", "", text.translate(CYR_TO_LAT).upper())
    if len(s) == 8:
        s = s[:2].translate(TO_LETTER) + s[2:6].translate(TO_DIGIT) + s[6:].translate(TO_LETTER)
    return s


def distance(a: str, b: str) -> int:
    """Levenshtein distance."""
    if a == b:
        return 0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def is_standard(plate: str) -> bool:
    return bool(UA_STANDARD.match(plate))


def match(plate: str, allowed: set[str], max_distance: int = 1) -> tuple[str, str | None]:
    """Return (status, matched_plate).

    status: "allowed" (exact or one character off a listed plate, only one candidate),
            "denied" (read as a valid plate, not in the list),
            "unreadable" (too short / not plate-like / ambiguous).
    """
    p = normalize(plate)
    if p in allowed:
        return "allowed", p
    if len(p) < 6:
        return "unreadable", None
    near = [a for a in allowed if distance(p, a) <= max_distance]
    if len(near) == 1:
        return "allowed", near[0]
    if len(near) > 1:
        return "unreadable", None
    return ("denied", None) if is_standard(p) or len(p) >= 7 else ("unreadable", None)


def search_digits(digits: str, allowed: set[str]) -> list[str]:
    """Manual fallback: plates from the list that contain these digits."""
    d = re.sub(r"\D", "", digits)
    return sorted(a for a in allowed if d and d in a)
