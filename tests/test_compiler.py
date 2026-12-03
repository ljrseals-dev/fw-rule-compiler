import numpy as np
import pytest

from fw_rule_compiler import BUILTIN_RULES, CompileError, compile_rule
from fw_rule_compiler.__main__ import main

rng = np.random.default_rng(0)
W = rng.standard_normal((3, 5, 7)); F = rng.standard_normal((3, 7)); Vv = rng.standard_normal((3, 5))
beta, erase, decay = 0.7, 0.3, 0.9
pred = np.einsum("hvp,hp->hv", W, F)
out = lambda a, b: np.einsum("hv,hp->hvp", a, b)
REFERENCE = {
    "outer_product": W + beta * out(Vv, F),
    "delta_rule": W + beta * out(Vv - pred, F),
    "gated_outer_product": decay * W + beta * out(Vv, F),
    "write_erase": W + beta * out(Vv - erase * pred, F),
}


@pytest.mark.parametrize("rule", sorted(REFERENCE))
def test_builtins_match_independent_reference(rule):
    got = compile_rule(BUILTIN_RULES[rule], rule).step(W, F, Vv, beta=beta, erase=erase, decay=decay)
    assert np.allclose(got, REFERENCE[rule], atol=1e-12)


def test_write_erase_limits():
    r = compile_rule(BUILTIN_RULES["write_erase"])
    assert np.allclose(r.step(W, F, Vv, beta=1, erase=0), W + out(Vv, F))
    assert np.allclose(r.step(W, F, Vv, beta=1, erase=1), W + out(Vv - pred, F))


def test_inputs_not_modified():
    W0 = W.copy(); compile_rule(BUILTIN_RULES["delta_rule"]).step(W, F, Vv)
    assert np.array_equal(W, W0)


def test_source_order_and_text_only_numpy_dump():
    r = compile_rule("a = v\nW = W + outer(a, f)")
    lines = [op.line for op in r.ops]
    assert lines == sorted(lines)
    assert "np.einsum" in r.to_numpy_source() and "exec(" not in r.to_numpy_source()


@pytest.mark.parametrize("src", [
    "W = W + beta * outer(v, g)", "W = v * f", "v = f", "x = W + v", "x = v", "W = f",
    "W = W + foo(v, f)", "W = W + outer(v)", "W = W ** 2", "W = __import__('os')", "", "W = W +",
    "outer = v", "W = read(W)", "W = W + outer(f, v) / 2",
])
def test_compile_errors(src):
    with pytest.raises(CompileError):
        compile_rule(src)


def test_error_has_line_number():
    with pytest.raises(CompileError) as e:
        compile_rule("a = v\nW = W + outer(a, nope)")
    assert e.value.line == 2


def test_warnings():
    r = compile_rule("unused = v\nW = outer(v, f)")
    assert any("unused" in w for w in r.warnings) and any("never read" in w for w in r.warnings)


def test_semicolons_and_comments():
    r = compile_rule("err = v - erase*read(W, f); W = W + beta*outer(err, f)  # write")
    assert np.allclose(r.step(W, F, Vv, beta=beta, erase=erase), REFERENCE["write_erase"], atol=1e-12)


def test_cli(capsys):
    assert main(["--builtin", "write_erase", "--numpy"]) == 0
    assert "np.einsum" in capsys.readouterr().out
    assert main(["-e", "W = W + beta * outer(v, g)"]) == 1
    assert "line 1" in capsys.readouterr().err
