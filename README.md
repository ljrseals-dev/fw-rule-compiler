# fw-rule-compiler

A small standalone compiler for **fast-weight update rules** (the write/erase rules of Fast Weight
Programmers and linear Transformers). It needs only NumPy and has no connection to any model or benchmark.

A rule is a few lines, run in **source order** (never reordered):

```
err = v - erase * read(W, f)      # erase part of what address f already holds
W   = W + beta * outer(err, f)    # write the new value
```

Pipeline: tokenize -> parse -> type-check (S scalar / V vector / M matrix) -> three-address IR -> interpreter.
The source is **never executed as Python** (no `exec`/`eval`); only `+ - *`, `read(M, V)` and `outer(V, V)`
exist, so a rule cannot touch files or the network.

## Use

```python
import numpy as np
from fw_rule_compiler import compile_rule, BUILTIN_RULES

rule = compile_rule(BUILTIN_RULES["write_erase"], "write_erase")
print(rule.dump())                      # ordered, typed steps with source lines
print(rule.to_numpy_source())           # equivalent NumPy text, for reading only
W = np.zeros((2, 8, 16))                # (heads, value_dim, feature_dim)
W = rule.step(W, f=np.ones((2, 16)) / 4, v=np.ones((2, 8)), beta=1.0, erase=0.2)
```

```bash
python -m fw_rule_compiler --builtin write_erase --numpy
python -m fw_rule_compiler -e "W = W + beta * outer(v, g)"     # -> error: line 1: name 'g' ... (exit 1)
```

## Language

| | |
|---|---|
| inputs | `W` (matrix, assignable), `f`, `v` (vectors), `beta`, `erase`, `decay` (scalars) |
| operators | `+ - *` and unary `-`, parentheses, numbers; scalars broadcast over vectors/matrices |
| functions | `read(M, V) -> V` (= M f), `outer(V, V) -> M` (= a bᵀ) |
| rules | names defined before use; inputs other than `W` are read-only; the program must assign `W` a matrix |

Built-ins in `BUILTIN_RULES`: `outer_product`, `delta_rule`, `gated_outer_product`, `write_erase`
(`write_erase` with `erase=0` is the outer product and with `erase=1` the delta rule).
Errors raise `CompileError` with the line number; warnings (unused locals, `W` never read) are in `rule.warnings`.

Shapes at run time are batched over heads: `W (H, dv, dphi)`, `f (H, dphi)`, `v (H, dv)`; `step` returns a
new `W` and never modifies its inputs.

## Install / test

```bash
pip install -e .          # needs numpy
pytest -q
python examples/demo.py
```

MIT licensed.
