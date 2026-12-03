"""Command line:  python -m fw_rule_compiler FILE        compile a rule file and print its ordered IR
                 python -m fw_rule_compiler -e "W = W + beta * outer(v, f)" --numpy
                 python -m fw_rule_compiler --builtin write_erase
Exit status 1 on a compile error (message includes the line number)."""
import argparse
import sys

from .compiler import BUILTIN_RULES, CompileError, compile_rule


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="fw_rule_compiler", description=__doc__.splitlines()[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("file", nargs="?", help="rule source file")
    g.add_argument("-e", "--expr", help="rule source given inline (use ';' or newlines between statements)")
    g.add_argument("--builtin", choices=sorted(BUILTIN_RULES), help="compile a built-in rule")
    ap.add_argument("--numpy", action="store_true", help="also print equivalent NumPy text (never executed)")
    a = ap.parse_args(argv)
    if a.builtin:
        src, name = BUILTIN_RULES[a.builtin], a.builtin
    elif a.expr is not None:
        src, name = a.expr, "inline"
    else:
        with open(a.file, encoding="utf-8") as fh:
            src, name = fh.read(), a.file
    try:
        rule = compile_rule(src, name)
    except CompileError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(rule.dump())
    if a.numpy:
        print("\n" + rule.to_numpy_source())
    return 0


if __name__ == "__main__":
    sys.exit(main())
