from corpus import build_vocab, decode, encode, load_dataset, load_text


def test_round_trip():
    text = "hello world"
    _, stoi, itos = build_vocab(text)
    assert decode(encode(text, stoi), itos) == text


def test_vocab_size_matches_unique_chars():
    text = "aabbbcccc"
    chars, stoi, itos = build_vocab(text)
    assert chars == ["a", "b", "c"]
    assert len(stoi) == len(itos) == 3


def test_load_dataset_splits_and_round_trips():
    train, val, stoi, itos = load_dataset(val_fraction=0.1)
    full_text = load_text()
    assert len(train) + len(val) == len(full_text)
    assert decode(train.tolist(), itos) == full_text[: len(train)]
