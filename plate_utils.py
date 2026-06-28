import re


VALID_STATE_CODES = {
    "AN", "AP", "AR", "AS", "BR", "CH", "CG", "DD", "DL", "DN", "GA",
    "GJ", "HP", "HR", "JH", "JK", "KA", "KL", "LA", "LD", "MH", "ML",
    "MN", "MP", "MZ", "NL", "OD", "OR", "PB", "PY", "RJ", "SK", "TN",
    "TR", "TS", "UK", "UP", "WB",
}

STANDARD_PLATE_RE = re.compile(r"^([A-Z]{2})([0-9]{1,2})([A-Z]{1,3})([0-9]{3,4})$")
BH_PLATE_RE = re.compile(r"^([0-9]{2})BH([0-9]{4})([A-Z]{1,2})$")


DIGIT_FIXES = str.maketrans({
    
})
DIGIT_FIX_CHARS = set("OQDILSTZB")

LETTER_FIXES = str.maketrans({
    
})
LETTER_FIX_CHARS = set("018")




def clean_plate_text(value):
    text = re.sub(r"[^A-Z0-9]", "", str(value or "").upper())
    text = text.replace("INDIA", "")
    text = text.replace("IND", "")
    return text


def _letters(value):
    return value.translate(LETTER_FIXES)


def _series_letters(value, state, district):
    letters = _letters(value)

    # HSRP fonts often make N look like M/R to EasyOCR on embossed plates.
    if state == "KA" and district == "41" and letters.startswith("E"):
        letters = "E" + "".join("N" if char in {"M", "R"} else char for char in letters[1:])

    return letters


def _digits(value):
    return value.translate(DIGIT_FIXES)


def _district_digits(value):
    if not value:
        return ""

    chars = list(value)

    if chars[0] == "L":
        chars[0] = "4"

    return "".join(chars).translate(DIGIT_FIXES)


def _digit_correction_count(value):
    return sum(1 for char in value if char in DIGIT_FIX_CHARS)


def _letter_correction_count(value):
    return sum(1 for char in value if char in LETTER_FIX_CHARS)


def _raw_match_bonus(text, plate, district_len, series_len):
    series_start = 2 + district_len
    number_start = series_start + series_len
    bonus = 0

    for index, char in enumerate(text):
        if index >= len(plate):
            continue

        if char == plate[index]:
            bonus += 3
        elif index >= number_start and char.isdigit() and plate[index].isdigit():
            bonus += 1
        elif series_start <= index < number_start and char.isalpha() and plate[index].isalpha():
            bonus += 1

    return bonus


def is_valid_indian_plate(value, require_four_digit_number=False):
    text = clean_plate_text(value)

    standard_match = STANDARD_PLATE_RE.fullmatch(text)
    if standard_match:
        state, _, series, number = standard_match.groups()
        if state not in VALID_STATE_CODES:
            return False
        if require_four_digit_number and len(number) != 4:
            return False
        if len(series) == 1 and len(number) != 4:
            return False
        return True

    return BH_PLATE_RE.fullmatch(text) is not None


def normalize_indian_plate(value, require_four_digit_number=False):
    text = clean_plate_text(value)
    if not text:
        return ""

    candidates = []

    for district_len in (2, 1):
        for series_len in (1, 2, 3):
            series_start = 2 + district_len
            number_start = series_start + series_len
            number_len = len(text) - number_start

            if number_len > 4:
                continue

            if require_four_digit_number and number_len != 4:
                continue

            if series_len == 1 and number_len != 4:
                continue

            if series_len > 1 and number_len < 3:
                continue

            state = _letters(text[:2])

            if district_len == 1 and state != "DL":
                continue

            district_raw = text[2:series_start]
            series_raw = text[series_start:number_start]
            number_raw = text[number_start:]

            plate = (
                state
                + _district_digits(district_raw)
                + _series_letters(series_raw, state, _district_digits(district_raw))
                + _digits(number_raw)
            )

            if is_valid_indian_plate(plate, require_four_digit_number):
                correction_count = (
                    _letter_correction_count(text[:2])
                    + _digit_correction_count(district_raw)
                    + _letter_correction_count(series_raw)
                    + _digit_correction_count(number_raw)
                )
                if district_len == 1:
                    series_priority = {1: 0, 2: 1, 3: 2}[series_len]
                else:
                    series_priority = {2: 0, 3: 1, 1: 2}[series_len]
                district_priority = 0 if district_len == 2 else 1
                candidates.append((
                    correction_count,
                    district_priority,
                    series_priority,
                    -_raw_match_bonus(text, plate, district_len, series_len),
                    -number_len,
                    plate,
                ))

    if len(text) >= 6:
        for suffix_len in (2, 1):
            number_start = 4
            suffix_start = len(text) - suffix_len
            number_len = suffix_start - number_start

            if number_len != 4:
                continue

            year_raw = text[:2]
            bh_raw = text[2:4]
            number_raw = text[number_start:suffix_start]
            suffix_raw = text[suffix_start:]
            plate = _digits(year_raw) + _letters(bh_raw) + _digits(number_raw) + _letters(suffix_raw)

            if BH_PLATE_RE.fullmatch(plate):
                correction_count = (
                    _digit_correction_count(year_raw)
                    + _letter_correction_count(bh_raw)
                    + _digit_correction_count(number_raw)
                    + _letter_correction_count(suffix_raw)
                )
                candidates.append((
                    correction_count,
                    0,
                    -1,
                    -number_len,
                    0,
                    plate,
                ))

    if candidates:
        return sorted(candidates)[0][-1]

    return text if is_valid_indian_plate(text, require_four_digit_number) else ""


def find_indian_plate_candidates(value, require_four_digit_number=False):
    text = clean_plate_text(value)
    candidates = []

    for size in range(8, 12):
        if len(text) < size:
            continue

        for start in range(0, len(text) - size + 1):
            plate = normalize_indian_plate(
                text[start:start + size],
                require_four_digit_number=require_four_digit_number,
            )
            if plate and plate not in candidates:
                candidates.append(plate)

    return candidates
