"""Run src.evaluation.expression_benchmark with a filtered manifest, without editing repo code.

The PC bundle lacks data/processed/expressions/images/hasy_synth/test (v1's raw canvases),
so:
  --mode human     : benchmark everything except hasy_synth (unchanged pipeline)
  --mode hasy_norm : benchmark only hasy_synth, reading its pre-normalized images_norm copy
Remaining args are passed through to expression_benchmark.
"""

import sys

from src.evaluation import expression_benchmark as eb

mode = sys.argv[1].split("=", 1)[1] if sys.argv[1].startswith("--mode=") else None
assert mode in ("human", "hasy_norm"), "first arg must be --mode=human or --mode=hasy_norm"
sys.argv = [sys.argv[0]] + sys.argv[2:]

_orig = eb.load_manifest


def filtered(*a, **kw):
    recs = _orig(*a, **kw)
    if mode == "human":
        return [r for r in recs if r["source"] != "hasy_synth"]
    out = []
    for r in recs:
        if r["source"] == "hasy_synth":
            r = dict(r, image=r["norm_image"])
            out.append(r)
    return out


eb.load_manifest = filtered
eb.main()
