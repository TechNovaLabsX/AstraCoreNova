from astracorenova.tokenizer import EnglishBPETokenizer


def test_round_trip(tmp_path):
    tokenizer = EnglishBPETokenizer.train([
        "AstraCoreNova is an original local English language model.",
        "Predicting the next token is its training objective.",
    ])
    sample = "AstraCoreNova uses 4096 tokens."
    ids = tokenizer.encode(sample, add_bos=True, add_eos=True)
    assert 0 not in ids
    assert tokenizer.decode(ids) == sample


def test_save_load(tmp_path):
    tokenizer = EnglishBPETokenizer.train(["English text for a local learning model."])
    tokenizer.save(str(tmp_path))
    loaded = EnglishBPETokenizer.load(str(tmp_path))
    sample = "English only."
    assert loaded.decode(loaded.encode(sample)) == sample
