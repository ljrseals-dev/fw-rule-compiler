import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
from fw_rule_compiler import BUILTIN_RULES, CompileError, compile_rule

rule = compile_rule(BUILTIN_RULES["write_erase"], "write_erase")
print(rule.dump(), "\n")
rng = np.random.default_rng(0)
f = rng.standard_normal((1, 16)); f /= np.linalg.norm(f)
v = rng.standard_normal((1, 8))
W = rule.step(np.zeros((1, 8, 16)), f, v, beta=1.0, erase=1.0)      # erase=1 on empty memory: stores v at f
print("stored value recovered:", np.allclose(np.einsum("hvp,hp->hv", W, f), v))
try:
    compile_rule("W = W + beta * outer(v, g)")
except CompileError as e:
    print("compile error ->", e)
