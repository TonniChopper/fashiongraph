"""The profile file and size matching (no network, no models)."""
import pytest

from fg import profile

W = {"gender": "women", "sizes": {"clothes": "M", "shoes": "38", "waist": "28"}}
M = {"gender": "men", "sizes": {"clothes": "M", "shoes": "43", "waist": "32"}}


@pytest.mark.parametrize("sizes, slot, who, want", [
    (("S", "M", "L"), "top", W, True),
    (("S", "L"), "top", W, False),
    (("38", "40"), "top", W, True),                 # plain numbers in womenswear: DE/EU, M = 38
    (("40 IT", "42 IT"), "top", W, False),          # Italian 44 is an M
    (("44 IT",), "top", W, True),
    (("48", "50"), "top", M, True),                 # menswear numbers are Italian: M = 48–50
    (("52",), "top", M, False),
    (("38.5",), "shoes", W, True),
    (("39",), "shoes", W, False),
    (("ONE SIZE",), "bag", W, True),
    ((), "top", W, None),                           # the shop does not say
    (("28/32", "30/32"), "bottom", W, True),        # jeans by waist
    (("31/32",), "bottom", M, False),
    (("M",), "top", {"sizes": {}}, None),           # no size in the profile
])
def test_fits(sizes, slot, who, want):
    assert profile.fits(sizes, slot, who) is want


def test_save_merges_and_cleans():
    assert profile.load()["sizes"] == {"clothes": "", "shoes": "", "waist": ""}
    got = profile.save({"sizes": {"clothes": "m"}, "budget": "600", "gender": "robot", "learn": 1, "junk": 1})
    assert got["sizes"]["clothes"] == "m" and got["budget"] == 600 and got["gender"] is None and got["learn"] is True
    assert "junk" not in got and got["freedom"] == "balanced"
    assert profile.save({"freedom": "free"})["freedom"] == "free" and profile.save({"freedom": "wild"})["freedom"] == "balanced"
    profile.save({"sizes": {"shoes": "41"}})
    assert profile.load()["sizes"] == {"clothes": "m", "shoes": "41", "waist": ""}
    assert profile.as_text() == "sizes: clothes m, shoes 41; usual outfit budget 600 EUR"
