"""fw_rule_compiler: a tiny, standalone compiler for fast-weight update rules.

A rule is a few lines in **source order** (the order is the evaluation order and is
never reordered)::

    err = v - erase * read(W, f)      # erase part of what address f already holds
    W   = W + beta * outer(err, f)    # write the new value

Pipeline: tokenize -> parse -> type-check (S scalar / V vector / M matrix) -> three-address
IR -> interpreter.  Safety: the source is NEVER executed as Python (no ``exec``/``eval``);
only the whitelisted operations below exist, so a rule cannot touch files, the network or
anything outside NumPy arrays.  ``to_numpy_source()`` returns text for inspection only.

Names:   inputs ``W`` (M, the memory; assignable), ``f`` (V, phi(key)), ``v`` (V, value);
         scalars ``beta`` (learning-rate schedule), ``erase`` (formerly ``pull``), ``decay``;
         anything else you assign is a local.
Syntax:  numbers, names, ``+ - *`` (unary ``-``), parentheses, ``read(M, V) -> V``
         (= M f), ``outer(V, V) -> M`` (= a bᵀ).  Scalars broadcast over V and M.
Rules:   every name is defined before use; the program must assign ``W`` a matrix.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

__all__ = ["CompileError", "CompiledRule", "compile_rule", "BUILTIN_RULES"]

S, V, M = "S", "V", "M"
INPUT_TYPES = {"W": M, "f": V, "v": V, "beta": S, "erase": S, "decay": S}
READ_ONLY = {"f", "v", "beta", "erase", "decay"}
FUNCS = {"read": ((M, V), V), "outer": ((V, V), M)}

BUILTIN_RULES: Dict[str, str] = {
    "outer_product": "W = W + beta * outer(v, f)",
    "delta_rule": "W = W + beta * outer(v - read(W, f), f)",
    "gated_outer_product": "W = decay * W + beta * outer(v, f)",
    "write_erase": "err = v - erase * read(W, f)\nW = W + beta * outer(err, f)",
}


class CompileError(ValueError):
    """Raised with a line number for any syntax, name or type problem."""

    def __init__(self, line: int, msg: str):
        super().__init__(f"line {line}: {msg}")
        self.line, self.msg = line, msg


_TOK = re.compile(r"\s*(?:(?P<num>\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)|(?P<name>[A-Za-z_]\w*)|(?P<sym>[-+*(),=]))")


def _tokenize(text: str, line: int) -> List[Tuple[str, str]]:
    toks, pos = [], 0
    text = text.split("#", 1)[0].rstrip()
    while pos < len(text):
        m = _TOK.match(text, pos)
        if not m:
            raise CompileError(line, f"unexpected character {text[pos:].strip()[:1]!r} "
                                     "(allowed: numbers, names, + - * ( ) , =)")
        kind = m.lastgroup
        toks.append((kind, m.group(kind)))
        pos = m.end()
    return toks


@dataclass
class Op:
    dst: str
    kind: str            # const copy neg add sub mul read outer
    args: tuple
    type: str
    line: int

    def text(self) -> str:
        a = ", ".join(str(x) for x in self.args)
        return f"{self.dst} = {self.kind}({a})" if self.kind != "const" else f"{self.dst} = {self.args[0]!r}"


@dataclass
class CompiledRule:
    name: str
    source: str
    ops: List[Op]
    warnings: List[str] = field(default_factory=list)

    # -------- inspection
    def dump(self) -> str:
        rows = [f"rule {self.name}: {len(self.ops)} ops, executed in source order"]
        rows += [f"  {i:2d}: {op.text():34s} : {op.type}   (line {op.line})" for i, op in enumerate(self.ops)]
        rows += [f"  warning: {w}" for w in self.warnings]
        return "\n".join(rows)

    def to_numpy_source(self) -> str:
        """Equivalent NumPy text, for reading only (this module never executes it)."""
        sym = {"add": "+", "sub": "-", "mul": "*"}
        out = [f"def step(W, f, v, beta, erase, decay):   # {self.name}; W (H,dv,dphi), f (H,dphi), v (H,dv)"]
        for op in self.ops:
            a = [x if isinstance(x, str) else repr(x) for x in op.args]
            if op.kind == "const": e = a[0]
            elif op.kind == "copy": e = a[0]
            elif op.kind == "neg": e = f"-{a[0]}"
            elif op.kind in sym: e = f"{a[0]} {sym[op.kind]} {a[1]}"
            elif op.kind == "read": e = f"np.einsum('hvp,hp->hv', {a[0]}, {a[1]})"
            else: e = f"np.einsum('hv,hp->hvp', {a[0]}, {a[1]})"
            out.append(f"    {op.dst} = {e}")
        out.append("    return W")
        return "\n".join(out)

    # -------- execution
    def step(self, W: np.ndarray, f: np.ndarray, v: np.ndarray, *, beta: float = 1.0,
             erase: float = 0.5, decay: float = 0.95) -> np.ndarray:
        """One write. W (H,dv,dphi), f (H,dphi), v (H,dv). Returns the new W (inputs untouched)."""
        env = {"W": W, "f": f, "v": v, "beta": float(beta), "erase": float(erase), "decay": float(decay)}
        get = lambda x: env[x] if isinstance(x, str) else x
        with np.errstate(all="ignore"):
            for op in self.ops:
                k, a = op.kind, [get(x) for x in op.args]
                if k in ("const", "copy"): r = a[0]
                elif k == "neg": r = -a[0]
                elif k == "add": r = a[0] + a[1]
                elif k == "sub": r = a[0] - a[1]
                elif k == "mul": r = a[0] * a[1]
                elif k == "read": r = np.einsum("hvp,hp->hv", a[0], a[1])
                else: r = np.einsum("hv,hp->hvp", a[0], a[1])
                env[op.dst] = r
        return env["W"]

    __call__ = step


class _Parser:
    def __init__(self, toks, line, types, ops, used, counter):
        self.t, self.i, self.line = toks, 0, line
        self.types, self.ops, self.used, self.c = types, ops, used, counter

    def peek(self): return self.t[self.i] if self.i < len(self.t) else (None, None)
    def take(self):
        tok = self.peek(); self.i += 1; return tok
    def err(self, msg): raise CompileError(self.line, msg)

    def emit(self, kind, args, typ):
        self.c[0] += 1
        dst = f"t{self.c[0]}"
        self.ops.append(Op(dst, kind, tuple(args), typ, self.line))
        self.types[dst] = typ
        return dst, typ

    def expr(self):
        left = self.term()
        while self.peek()[1] in ("+", "-"):
            op = self.take()[1]; right = self.term()
            left = self.binary("add" if op == "+" else "sub", left, right)
        return left

    def term(self):
        left = self.unary()
        while self.peek()[1] == "*":
            self.take(); left = self.binary("mul", left, self.unary())
        return left

    def unary(self):
        if self.peek()[1] == "-":
            self.take(); a = self.unary()
            return self.emit("neg", [a[0]], a[1])
        return self.atom()

    def binary(self, kind, a, b):
        (x, tx), (y, ty) = a, b
        if kind == "mul":
            if tx == S: return self.emit("mul", [x, y], ty)
            if ty == S: return self.emit("mul", [x, y], tx)
            self.err(f"cannot multiply {tx} by {ty} with '*' (use read(M, V) or outer(V, V))")
        if tx != ty:
            self.err(f"cannot {'add' if kind == 'add' else 'subtract'} {tx} and {ty}")
        return self.emit(kind, [x, y], tx)

    def atom(self):
        kind, text = self.take()
        if kind == "num":
            return self.emit("const", [float(text)], S)
        if kind == "name":
            if self.peek()[1] == "(":
                return self.call(text)
            if text in FUNCS: self.err(f"{text} is a function; call it as {text}(...)")
            if text not in self.types: self.err(f"name {text!r} is used before it is defined")
            self.used.add(text)
            return text, self.types[text]
        if text == "(":
            e = self.expr()
            if self.take()[1] != ")": self.err("missing ')'")
            return e
        self.err("expected a number, a name or '('" if kind else "unexpected end of line")

    def call(self, fname):
        if fname not in FUNCS: self.err(f"unknown function {fname!r} (available: read, outer)")
        self.take()                                   # '('
        args = []
        while self.peek()[1] != ")":
            args.append(self.expr())
            if self.peek()[1] == ",": self.take()
            elif self.peek()[1] != ")": self.err("expected ',' or ')'")
        self.take()                                   # ')'
        want, ret = FUNCS[fname]
        if len(args) != len(want): self.err(f"{fname} takes {len(want)} arguments, got {len(args)}")
        for i, ((_, ty), w) in enumerate(zip(args, want)):
            if ty != w: self.err(f"{fname} argument {i + 1} must be {w}, got {ty}")
        return self.emit(fname, [a[0] for a in args], ret)


def compile_rule(source: str, name: str = "custom") -> CompiledRule:
    """Compile ``source`` (see module docstring) into a :class:`CompiledRule`."""
    types: Dict[str, str] = dict(INPUT_TYPES)
    ops: List[Op] = []
    used: set = set()
    counter = [0]
    assigned_local: Dict[str, int] = {}
    w_assigned = False
    stmts = []
    for n, raw in enumerate(source.splitlines(), 1):
        for part in raw.split(";"):
            if part.split("#", 1)[0].strip():
                stmts.append((n, part))
    if not stmts:
        raise CompileError(1, "empty rule")
    for n, text in stmts:
        toks = _tokenize(text, n)
        if len(toks) < 3 or toks[0][0] != "name" or toks[1][1] != "=":
            raise CompileError(n, "each statement must look like  name = expression")
        target = toks[0][1]
        if target in READ_ONLY: raise CompileError(n, f"{target!r} is an input and cannot be assigned")
        if target in FUNCS: raise CompileError(n, f"{target!r} is a function name")
        p = _Parser(toks[2:], n, types, ops, used, counter)
        val, ty = p.expr()
        if p.i != len(p.t): raise CompileError(n, f"unexpected {p.peek()[1]!r}")
        if target in types and types[target] != ty:
            raise CompileError(n, f"{target!r} has type {types[target]} and cannot be reassigned type {ty}")
        ops.append(Op(target, "copy", (val,), ty, n))
        types[target] = ty
        if target == "W": w_assigned = True
        elif target not in INPUT_TYPES: assigned_local.setdefault(target, n)
    if not w_assigned:
        raise CompileError(stmts[-1][0], "the rule never assigns W")
    warnings = []
    for local, ln in assigned_local.items():
        if local not in used: warnings.append(f"local {local!r} (line {ln}) is never used")
    if "W" not in used:
        warnings.append("W is never read: the rule overwrites memory without using its old contents")
    return CompiledRule(name=name, source=source, ops=ops, warnings=warnings)
