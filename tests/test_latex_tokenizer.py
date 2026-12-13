import pytest

from src.data.latex_tokenizer import (
    VOCAB,
    canonical_tokens,
    decode,
    encode,
    in_vocab,
    structure_skeleton,
    structure_type,
    to_latex,
    tokenize,
)


def test_vocab_is_the_agreed_small_size():
    # ~35 tokens agreed: 24 symbols + 5 structural + 4 special.
    assert len(VOCAB) == 33
    assert "\\sqrt" not in VOCAB and "=" not in VOCAB


def test_tokenize_commands_and_single_chars():
    assert tokenize("x^{2}+\\frac{a}{b}") == ["x", "^", "{", "2", "}", "+", "\\frac", "{", "a", "}", "{", "b", "}"]


@pytest.mark.parametrize(
    "a, b",
    [
        ("x^2", "x^{2}"),                     # unbraced script
        ("x_{1}^{2}", "x^{2}_{1}"),           # script order
        ("\\frac12", "\\frac{1}{2}"),         # unbraced frac args
        ("a \\lt b", "a<b"),                  # synonym
        ("\\left[ x \\right]", "[x]"),        # sizing commands
        ("\\mbox{z}+1", "z+1"),               # CROHME font wrapper
        ("{x}+{y}", "x+y"),                   # purely-grouping braces
        ("$x ^ { 2 }$", "x^{2}"),             # math-mode dollars, spacing
    ],
)
def test_equivalent_latex_canonicalizes_equal(a, b):
    assert canonical_tokens(a) == canonical_tokens(b)


def test_in_vocab_rejects_unsupported_symbols():
    assert in_vocab(canonical_tokens("x^{2}+\\frac{a}{b}"))
    assert not in_vocab(canonical_tokens("x=1"))
    assert not in_vocab(canonical_tokens("\\sqrt{x}"))


def test_encode_decode_round_trip():
    toks = canonical_tokens("\\frac{x^{2}}{3}-\\infty")
    assert decode(encode(toks)) == toks


def test_to_latex_separates_commands_from_letters():
    assert to_latex(["\\times", "x"]) == "\\times x"
    assert to_latex(["x", "^", "{", "2", "}"]) == "x^{2}"


@pytest.mark.parametrize(
    "latex, expected",
    [
        ("a+b", "flat"),
        ("x^{2}+y_{1}", "script"),
        ("x^{2^{3}}", "nested_script"),
        ("a_{b_{c}}", "nested_script"),
        ("x^{2}_{1}", "script"),  # sup + sub on one base is not nesting
        ("\\frac{a}{b}", "fraction"),
        ("\\frac{x^{2}}{y}", "fraction"),
    ],
)
def test_structure_type(latex, expected):
    assert structure_type(canonical_tokens(latex)) == expected


def test_structure_skeleton_ignores_symbol_identity():
    assert structure_skeleton(canonical_tokens("x^{2}")) == structure_skeleton(canonical_tokens("y^{3}"))
    assert structure_skeleton(canonical_tokens("x^{2}")) != structure_skeleton(canonical_tokens("x_{2}"))


# ---- v2: full-vocabulary canonicalization and data-derived vocabularies ----


@pytest.mark.parametrize(
    "latex, expected",
    [
        ("\\sqrt[3]{x+1}", ["\\sqrt", "[", "3", "]", "{", "x", "+", "1", "}"]),
        ("\\sqrt x", ["\\sqrt", "{", "x", "}"]),
        ("\\hat\\alpha", ["\\hat", "{", "\\alpha", "}"]),
        ("\\mathbb{R}^{n}", ["\\mathbb", "{", "R", "}", "^", "{", "n", "}"]),
        ("(\\begin{matrix}a&b\\\\ c&d\\end{matrix})",
         ["(", "\\begin{matrix}", "a", "&", "b", "\\\\", "c", "&", "d", "\\end{matrix}", ")"]),
    ],
)
def test_v2_argument_commands_and_matrices(latex, expected):
    assert canonical_tokens(latex) == expected


@pytest.mark.parametrize(
    "a, b",
    [
        ("\\sin x", "sinx"),                       # CROHME \sin == MathWriting's letters
        ("\\lim_{x \\to 0}", "lim_{x\\rightarrow0}"),
        ("a \\leq b \\neq c", "a\\le b\\ne c"),
        ("1+\\ldots+n", "1+...+n"),
        ("\\int\\limits_{0}^{1}", "\\int_{0}^{1}"),
        ("\\big( x \\big)", "(x)"),
        ("\\varepsilon", "\\epsilon"),
    ],
)
def test_v2_cross_source_spellings_canonicalize_equal(a, b):
    assert canonical_tokens(a) == canonical_tokens(b)


def test_v2_structure_type_and_skeleton():
    m = canonical_tokens("\\begin{matrix}1&2\\end{matrix}")
    assert structure_type(m) == "matrix"
    assert structure_skeleton(canonical_tokens("\\sqrt{x}")) == structure_skeleton(canonical_tokens("\\sqrt{y}"))
    assert "\\sqrt" in structure_skeleton(canonical_tokens("\\sqrt{x}"))


def test_vocab_keeps_special_ids_fixed_and_round_trips(tmp_path):
    from src.data.latex_tokenizer import LEGACY, SPECIAL_TOKENS, Vocab

    v = Vocab(SPECIAL_TOKENS + ["=", "x", "\\sqrt", "{", "}"])
    assert [v.index[t] for t in SPECIAL_TOKENS] == [LEGACY.index[t] for t in SPECIAL_TOKENS] == [0, 1, 2, 3]
    toks = canonical_tokens("\\sqrt{x}=x")
    assert v.covers(toks) and not LEGACY.covers(toks)
    assert v.decode(v.encode(toks)) == toks
    v.save(tmp_path / "vocab.json")
    assert Vocab.load(tmp_path / "vocab.json").tokens == v.tokens
    with pytest.raises(ValueError):
        Vocab(["x", *SPECIAL_TOKENS])


def test_build_vocab_uses_document_frequency_threshold():
    from src.data.build_dataset_v2 import build_vocab

    labels = [["x", "=", "1"], ["x", "=", "2"], ["x", "\\pi"]]
    v = build_vocab(labels, min_df=2)
    assert v.tokens[4:] == ["x", "="]  # most frequent first; "1", "2", "\pi" appear once
