from anpr.plates import distance, match, normalize, search_digits

ALLOWED = {"AI5255EI", "AT6883CM", "AX2756EK", "BC3496HC"}


def test_cyrillic_and_spaces_become_latin():
    assert normalize("ах 2756 ек") == "AX2756EK"
    assert normalize("АХ-2756-ЕК") == "AX2756EK"


def test_letter_digit_swaps_repaired_in_standard_format():
    assert normalize("0B1234C0") == "OB1234CO"   # 0 in letter slots -> O
    assert normalize("AAI2B4BB") == "AA1284BB"   # I/B in digit slots -> 1/8


def test_distance():
    assert distance("AT6883CM", "AT6883CM") == 0
    assert distance("TT6883CM", "AT6883CM") == 1
    assert distance("T6883CM", "AT6883CM") == 1


def test_exact_match_allowed():
    assert match("AT6883CM", ALLOWED) == ("allowed", "AT6883CM")


def test_one_char_off_allowed():
    assert match("TT6883CM", ALLOWED) == ("allowed", "AT6883CM")


def test_clear_foreign_plate_denied():
    # broken variant for the "allowed" rule: a valid plate that is not listed must NOT pass
    assert match("KA9999AA", ALLOWED) == ("denied", None)


def test_garbage_is_unreadable_not_denied():
    assert match("A12", ALLOWED) == ("unreadable", None)
    assert match("", ALLOWED) == ("unreadable", None)


def test_ambiguous_near_match_is_unreadable():
    allowed = {"AA1234BB", "AA1234BC"}
    assert match("AA1234BX", allowed) == ("unreadable", None)


def test_manual_digit_search():
    assert search_digits("6883", ALLOWED) == ["AT6883CM"]
    assert search_digits("", ALLOWED) == []
