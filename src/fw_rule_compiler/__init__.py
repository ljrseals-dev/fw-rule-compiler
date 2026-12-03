"""fw_rule_compiler: standalone compiler for fast-weight update rules (needs only NumPy)."""
from .compiler import BUILTIN_RULES, CompileError, CompiledRule, compile_rule

__version__ = "0.1.0"
__all__ = ["compile_rule", "CompiledRule", "CompileError", "BUILTIN_RULES"]
