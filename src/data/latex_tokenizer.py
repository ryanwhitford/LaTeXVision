"""LaTeX-aware tokenizer shared by the expression datasets, the transformer
recognizer, and the expression benchmark.

Vocabularies are data, not code (`Vocab`). v1 used the fixed 33-token
`LEGACY_VOCAB`: the 24 symbol classes the CNN encoder was pretrained on plus
the script/fraction structure tokens. v2 builds its vocabulary from token
frequencies in the labeled training data (src/data/build_vocab.py) and saves
it next to the model, so every checkpoint decodes with the vocabulary it was
trained on. Special tokens always occupy ids 0-3 in every vocabulary.

Canonicalization matters as much as tokenization: the three data sources
write the same expression differently (`x^2` vs `x^{2}`, `\\lt` vs `<`,
`\\left[` vs `[`, stray grouping braces). Every label and every model
output passes through `canonicalize` before comparison, so a match is a
match regardless of which source's conventions produced it.
"""

from __future__ import annotations

import re

PAD, BOS, EOS, UNK = "<pad>", "<bos>", "<eos>", "<unk>"
SPECIAL_TOKENS = [PAD, BOS, EOS, UNK]
STRUCTURAL_TOKENS = ["^", "_", "{", "}", "\\frac"]
SYMBOL_TOKENS = (
    [str(d) for d in range(10)]
    + ["a", "b", "c", "x", "y", "z"]
    + ["+", "-", "\\times", "<", ">"]
    + ["[", "]"]
    + ["\\infty"]
)
LEGACY_VOCAB = SPECIAL_TOKENS + STRUCTURAL_TOKENS + SYMBOL_TOKENS
VOCAB = LEGACY_VOCAB  # v1 name, kept for compatibility
TOKEN_TO_ID = {tok: i for i, tok in enumerate(VOCAB)}

# Layout tokens across all vocabularies: what `structure_skeleton` keeps and
# what the benchmark's error buckets don't count as symbols.
MATRIX_OPEN, MATRIX_CLOSE, COL_SEP, ROW_SEP = "\\begin{matrix}", "\\end{matrix}", "&", "\\\\"
LAYOUT_TOKENS = frozenset(STRUCTURAL_TOKENS) | {"\\sqrt", MATRIX_OPEN, MATRIX_CLOSE, COL_SEP, ROW_SEP}

# Environments become one token each (`\begin{matrix}`), not \begin + braces
# + the letters of the environment name.
_TOKEN_RE = re.compile(r"\\(?:begin|end)\{[a-zA-Z*]+\}|\\[a-zA-Z]+|\\.|[{}^_]|\S")

# Tokens that carry no meaning for handwriting (sizing/spacing/math-mode,
# and font-style wrappers like CROHME's `\mbox{z}` -- an upright z is
# handwritten exactly like an italic one). Dropping a wrapper leaves its
# `{...}` as a plain grouping brace, which `_canonical` then unwraps.
_DROP = {
    "\\left",
    "\\right",
    "$",
    "~",
    "\\displaystyle",
    "\\textstyle",
    "\\scriptstyle",
    "\\,",
    "\\;",
    "\\!",
    "\\ ",
    "\\:",
    "\\quad",
    "\\qquad",
    "\\mbox",
    "\\mathrm",
    "\\text",
    "\\mathit",
    "\\rm",
    "\\mathbf",
    "\\boldsymbol",
    "\\bf",
    "\\it",
    "\\operatorname",
    "\\limits",
    "\\nolimits",
    "\\big",
    "\\Big",
    "\\bigg",
    "\\Bigg",
    "\\bigl",
    "\\bigr",
    "\\Bigl",
    "\\Bigr",
    "\\biggl",
    "\\biggr",
}
# Spellings that render (and are handwritten) identically. Targets follow
# MathWriting's normalized labels, the largest source.
_SYNONYMS = {
    "\\lt": "<",
    "\\gt": ">",
    "\\lbrack": "[",
    "\\rbrack": "]",
    "\\dfrac": "\\frac",
    "\\tfrac": "\\frac",
    "\\leq": "\\le",
    "\\geq": "\\ge",
    "\\neq": "\\ne",
    "\\to": "\\rightarrow",
    "\\gets": "\\leftarrow",
    "\\lbrace": "\\{",
    "\\rbrace": "\\}",
    "\\vert": "|",
    "\\mid": "|",
    "\\lvert": "|",
    "\\rvert": "|",
    "\\Vert": "\\|",
    "\\varepsilon": "\\epsilon",
    "\\land": "\\wedge",
    "\\lor": "\\vee",
    "\\lnot": "\\neg",
    "\\implies": "\\Rightarrow",
}
# One token -> several. MathWriting spells function names as letters
# ("sin"), CROHME as commands (\sin); handwriting is the letters either way.
# Ellipses become three dots, as MathWriting writes them.
_FUNCTION_NAMES = (
    "sin",
    "cos",
    "tan",
    "cot",
    "sec",
    "csc",
    "sinh",
    "cosh",
    "tanh",
    "arcsin",
    "arccos",
    "arctan",
    "log",
    "ln",
    "lg",
    "exp",
    "lim",
    "max",
    "min",
    "sup",
    "inf",
    "det",
    "arg",
    "deg",
    "dim",
    "ker",
    "gcd",
    "Pr",
)
_EXPAND = {f"\\{name}": list(name) for name in _FUNCTION_NAMES} | {
    "\\ldots": [".", ".", "."],
    "\\cdots": [".", ".", "."],
    "\\dots": [".", ".", "."],
}
# Commands that take arguments: their arguments are always braced in
# canonical form, never unwrapped as plain grouping.
_ARITY = {
    "\\frac": 2,
    "\\sqrt": 1,
    "\\hat": 1,
    "\\overline": 1,
    "\\tilde": 1,
    "\\vec": 1,
    "\\dot": 1,
    "\\ddot": 1,
    "\\underline": 1,
    "\\mathbb": 1,
    "\\bar": 1,
    "\\widehat": 1,
    "\\widetilde": 1,
    "\\check": 1,
    "\\mathcal": 1,
    "\\overrightarrow": 1,
}


def tokenize(latex: str) -> list[str]:
    """Split a LaTeX string into tokens (commands, structural chars, single
    characters). No canonicalization -- see `canonicalize`."""
    return _TOKEN_RE.findall(latex)


def _match(tokens: list[str], i: int, open_tok: str, close_tok: str) -> int:
    """Index of the token closing the bracket opened at i (len(tokens) if
    unbalanced, so an unclosed group takes the rest)."""
    depth = 0
    for j in range(i, len(tokens)):
        if tokens[j] == open_tok:
            depth += 1
        elif tokens[j] == close_tok:
            depth -= 1
            if depth == 0:
                return j
    return len(tokens)


def _read_arg(tokens: list[str], i: int) -> tuple[list[str], int]:
    """One argument starting at i, canonicalized: a `{...}` group's content
    (without the braces), a command together with its own arguments, or a
    single token. Returns (canonical_tokens, next_index)."""
    if i >= len(tokens):
        return [], i
    if tokens[i] == "{":
        j = _match(tokens, i, "{", "}")
        return _canonical(tokens[i + 1 : j]), j + 1
    if tokens[i] in _ARITY:
        return _read_command(tokens, i)
    return [tokens[i]], i + 1


def _read_command(tokens: list[str], i: int) -> tuple[list[str], int]:
    """An argument-taking command at i, with every argument braced. `\\sqrt`
    keeps an optional `[index]` (the brackets only mean "index" right after
    `\\sqrt`; elsewhere `[` is a literal bracket)."""
    cmd = tokens[i]
    out, i = [cmd], i + 1
    if cmd == "\\sqrt" and i < len(tokens) and tokens[i] == "[":
        j = _match(tokens, i, "[", "]")
        out += ["[", *_canonical(tokens[i + 1 : j]), "]"]
        i = j + 1
    for _ in range(_ARITY[cmd]):
        arg, i = _read_arg(tokens, i)
        out += ["{", *arg, "}"]
    return out, i


def _canonical(tokens: list[str]) -> list[str]:
    out: list[str] = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok in ("^", "_"):
            scripts = {}
            while i < len(tokens) and tokens[i] in ("^", "_") and tokens[i] not in scripts:
                marker = tokens[i]
                scripts[marker], i = _read_arg(tokens, i + 1)
            # x_{1}^{2} and x^{2}_{1} are the same expression; fix one order
            # (superscript first).
            for marker in ("^", "_"):
                if marker in scripts:
                    out += [marker, "{", *scripts[marker], "}"]
        elif tok in _ARITY:
            group, i = _read_command(tokens, i)
            out += group
        elif tok == "{":
            # A brace group that isn't a script or command argument is just
            # grouping -- it has no rendered meaning, so unwrap it.
            group, i = _read_arg(tokens, i)
            out += group
        elif tok == "}":
            i += 1  # stray closing brace
        else:
            out.append(tok)
            i += 1
    return out


def canonicalize(tokens: list[str]) -> list[str]:
    """Normalize a token list so equivalent LaTeX compares equal: drop
    spacing/sizing/font tokens, map synonyms, spell function names as
    letters, brace every script and command argument, and unwrap
    purely-grouping braces."""
    cleaned = []
    for t in tokens:
        if t in _DROP:
            continue
        t = _SYNONYMS.get(t, t)
        cleaned.extend(_EXPAND.get(t, [t]))
    return _canonical(cleaned)


def canonical_tokens(latex: str) -> list[str]:
    return canonicalize(tokenize(latex))


class Vocab:
    """An ordered token list with the four special tokens first, so
    <pad>/<bos>/<eos>/<unk> have the same ids (0-3) in every vocabulary."""

    def __init__(self, tokens: list[str]) -> None:
        if list(tokens[:4]) != SPECIAL_TOKENS:
            raise ValueError("a vocabulary must start with the special tokens " + str(SPECIAL_TOKENS))
        if len(set(tokens)) != len(tokens):
            raise ValueError("duplicate tokens in vocabulary")
        self.tokens = list(tokens)
        self.index = {tok: i for i, tok in enumerate(self.tokens)}

    def __len__(self) -> int:
        return len(self.tokens)

    def covers(self, tokens: list[str]) -> bool:
        return all(t in self.index and t not in SPECIAL_TOKENS for t in tokens)

    def encode(self, tokens: list[str], add_bos_eos: bool = True) -> list[int]:
        ids = [self.index.get(t, self.index[UNK]) for t in tokens]
        return [self.index[BOS], *ids, self.index[EOS]] if add_bos_eos else ids

    def decode(self, ids: list[int]) -> list[str]:
        """Ids -> tokens, stopping at <eos> and dropping <bos>/<pad>."""
        out = []
        for i in ids:
            tok = self.tokens[i]
            if tok == EOS:
                break
            if tok in (BOS, PAD):
                continue
            out.append(tok)
        return out

    def save(self, path) -> None:
        import json
        from pathlib import Path

        Path(path).write_text(json.dumps(self.tokens, ensure_ascii=False, indent=0))

    @classmethod
    def load(cls, path) -> Vocab:
        import json
        from pathlib import Path

        return cls(json.loads(Path(path).read_text()))


LEGACY = Vocab(LEGACY_VOCAB)


def in_vocab(tokens: list[str], vocab: Vocab = LEGACY) -> bool:
    return vocab.covers(tokens)


def encode(tokens: list[str], add_bos_eos: bool = True, vocab: Vocab = LEGACY) -> list[int]:
    return vocab.encode(tokens, add_bos_eos)


def decode(ids: list[int], vocab: Vocab = LEGACY) -> list[str]:
    return vocab.decode(ids)


def to_latex(tokens: list[str]) -> str:
    """Tokens -> a LaTeX string. Commands followed by a letter need a space
    (`\\times x`, not `\\timesx`); everything else is joined directly."""
    parts = []
    for tok in tokens:
        if parts and parts[-1].startswith("\\") and parts[-1][1:].isalpha() and tok[:1].isalpha():
            parts.append(" ")
        parts.append(tok)
    return "".join(parts)


STRUCTURE_TYPES = ["flat", "script", "nested_script", "fraction", "matrix"]


def structure_type(tokens: list[str]) -> str:
    """Bucket a canonical token list by structural complexity, used to
    stratify the benchmark: matrix > fraction > nested_script > script > flat."""
    if MATRIX_OPEN in tokens:
        return "matrix"
    if "\\frac" in tokens:
        return "fraction"
    depth_stack: list[bool] = []  # True for each open brace that belongs to a script
    pending_script = False
    for tok in tokens:
        if tok in ("^", "_"):
            if any(depth_stack):
                return "nested_script"
            pending_script = True
        elif tok == "{":
            depth_stack.append(pending_script)
            pending_script = False
        elif tok == "}":
            if depth_stack:
                depth_stack.pop()
    return "script" if ("^" in tokens or "_" in tokens) else "flat"


def structure_skeleton(tokens: list[str]) -> list[str]:
    """Replace every symbol with a placeholder, keeping only layout. Two
    outputs with equal skeletons got the *structure* right even if some
    symbols were misclassified -- separates decoding errors from
    classification errors."""
    return [t if t in LAYOUT_TOKENS else "S" for t in tokens]
