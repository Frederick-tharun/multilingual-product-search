from prodsearch.text import FeatureHasher, normalize, product_text, tokenize


def test_normalize_full_width_and_case():
    assert normalize("ＡＢＣ Ｄｅｆ") == "abc def"
    assert normalize(None) == ""


def test_latin_words_and_accents():
    assert tokenize("Zapatillas de Niño, talla 32") == ["zapatillas", "de", "niño", "talla", "32"]


def test_japanese_runs_become_bigrams_and_latin_words_stay():
    toks = tokenize("ワイヤレスイヤホン iPhone用")
    assert toks[:3] == ["ワイ", "イヤ", "ヤレ"]
    assert "iphone" in toks
    assert "用" in toks


def test_hasher_is_deterministic_and_in_range():
    h1, h2 = FeatureHasher(n_buckets=1000), FeatureHasher(n_buckets=1000)
    ids = h1.ids("stainless steel water bottle")
    assert ids == h2.ids("stainless steel water bottle")
    assert all(1 <= i < 1000 for i in ids)
    assert h1.ids("") == [0]


def test_hasher_respects_max_features():
    h = FeatureHasher(n_buckets=2**16, max_features=10)
    assert len(h.ids("one two three four five six seven eight nine ten eleven")) == 10


def test_encode_many_offsets():
    flat, off = FeatureHasher(n_buckets=2**10).encode_many(["a b", "", "c"])
    assert off.tolist()[0] == 0 and len(off) == 3
    assert flat[off[1]] == 0  # empty text maps to padding id


def test_product_text_skips_empty_fields():
    assert product_text("Mug", "", "red") == "Mug red"
