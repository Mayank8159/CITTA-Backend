from training.v2_data import filter_text, fit, pack, quality


def test_byte_and_filter():
    s = "This is a long sample sentence about the history of language."
    assert list(filter_text([s, s.upper(), s + " a@b.com"])) == [s]
    assert not list(filter_text([s + " extra"], [s]))
    tok = fit([s], vocab=512)
    for text in ["Saññā ∫ λ", "x = 3 ** 2", "नमस्ते"]:
        assert tok.decode(tok.encode(text).ids) == text
    assert quality(tok, [s])["unknown_fraction"] == 0
    assert pack(tok, [s])[-1].tolist() == [2, 1, 0]
