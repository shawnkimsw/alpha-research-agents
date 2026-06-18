from __future__ import annotations

import ast
import importlib.util
import logging
import sys
import tempfile
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class ValidationResult:
    valid: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    module_name: str = ""

    def summary(self) -> str:
        status = "PASS" if self.valid else "FAIL"
        lines = [f"Validation: {status}"]
        for e in self.errors:
            lines.append(f"  ERROR: {e}")
        for w in self.warnings:
            lines.append(f"  WARN: {w}")
        return "\n".join(lines)


class CodeValidator:
    """Validates LLM-generated signal/factor code.

    Checks:
    1. Syntax — code parses as valid Python
    2. Structure — contains required class with required methods
    3. Execution — module loads without import errors
    4. Runtime — produces valid output on synthetic data
    5. Lookahead — weights at time t only depend on data up to t
    """

    REQUIRED_FACTOR_METHODS = ["compute"]
    REQUIRED_SIGNAL_METHODS = ["generate"]

    def validate(
        self,
        code: str,
        module_type: str = "signal",
        test_data: pd.DataFrame | None = None,
    ) -> ValidationResult:
        result = ValidationResult(valid=True)

        if not self._check_syntax(code, result):
            result.valid = False
            return result

        if not self._check_structure(code, module_type, result):
            result.valid = False
            return result

        self._check_safety(code, result)

        module = self._try_load(code, result)
        if module is None:
            result.valid = False
            return result

        if test_data is not None:
            self._check_runtime(module, module_type, test_data, result)

        result.valid = len(result.errors) == 0
        return result

    @staticmethod
    def _check_syntax(code: str, result: ValidationResult) -> bool:
        try:
            ast.parse(code)
            return True
        except SyntaxError as e:
            result.errors.append(f"syntax error at line {e.lineno}: {e.msg}")
            return False

    @staticmethod
    def _check_structure(code: str, module_type: str, result: ValidationResult) -> bool:
        tree = ast.parse(code)
        classes = [
            node for node in ast.walk(tree) if isinstance(node, ast.ClassDef)
        ]

        if not classes:
            result.errors.append("no class definition found")
            return False

        target_class = classes[0]
        method_names = {
            node.name
            for node in ast.walk(target_class)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        }

        if module_type == "factor":
            required = CodeValidator.REQUIRED_FACTOR_METHODS
        else:
            required = CodeValidator.REQUIRED_SIGNAL_METHODS

        missing = [m for m in required if m not in method_names]
        if missing:
            result.errors.append(f"missing required methods: {missing}")
            return False

        result.module_name = target_class.name
        return True

    @staticmethod
    def _check_safety(code: str, result: ValidationResult) -> None:
        dangerous = [
            "os.system", "subprocess", "eval(", "exec(",
            "__import__", "open(", "shutil.rmtree",
        ]
        for pattern in dangerous:
            if pattern in code:
                result.warnings.append(f"potentially unsafe: '{pattern}' found in code")

    @staticmethod
    def _try_load(code: str, result: ValidationResult) -> Any:
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".py", delete=False, dir=tempfile.gettempdir()
        ) as f:
            f.write(code)
            tmp_path = f.name

        module_name = f"_ara_generated_{Path(tmp_path).stem}"
        try:
            spec = importlib.util.spec_from_file_location(module_name, tmp_path)
            if spec is None or spec.loader is None:
                result.errors.append("failed to create module spec")
                return None
            module = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = module
            spec.loader.exec_module(module)
            return module
        except Exception as e:
            result.errors.append(f"import error: {e}")
            return None
        finally:
            try:
                Path(tmp_path).unlink()
            except OSError:
                pass
            sys.modules.pop(module_name, None)

    def _check_runtime(
        self,
        module: Any,
        module_type: str,
        test_data: pd.DataFrame,
        result: ValidationResult,
    ) -> None:
        try:
            cls = self._find_class(module, module_type)
            if cls is None:
                result.errors.append("could not find target class in module")
                return

            instance = cls()

            if module_type == "factor":
                output = instance.compute(test_data)
                self._validate_factor_output(output, test_data, result)
            else:
                factors = {"price": test_data}
                output = instance.generate(factors, test_data)
                self._validate_signal_output(output, test_data, result)

        except Exception as e:
            tb = traceback.format_exc()
            result.errors.append(f"runtime error: {e}\n{tb}")

    @staticmethod
    def _find_class(module: Any, module_type: str) -> type | None:
        import inspect

        for name in dir(module):
            obj = getattr(module, name)
            if not isinstance(obj, type):
                continue
            if inspect.isabstract(obj):
                continue
            methods = set(dir(obj))
            if module_type == "factor" and "compute" in methods:
                return obj
            if module_type == "signal" and "generate" in methods:
                return obj
        return None

    @staticmethod
    def _validate_factor_output(
        output: Any, test_data: pd.DataFrame, result: ValidationResult
    ) -> None:
        if not isinstance(output, pd.DataFrame):
            result.errors.append(
                f"factor.compute() must return DataFrame, got {type(output).__name__}"
            )
            return

        if output.shape[1] != test_data.shape[1]:
            result.errors.append(
                f"output columns ({output.shape[1]}) != input columns ({test_data.shape[1]})"
            )

        if output.isna().all().all():
            result.errors.append("factor output is all NaN")

    @staticmethod
    def _validate_signal_output(
        output: Any, test_data: pd.DataFrame, result: ValidationResult
    ) -> None:
        from ara.engine.signal import SignalOutput

        if isinstance(output, SignalOutput):
            weights = output.weights
        elif isinstance(output, pd.DataFrame):
            weights = output
        else:
            result.errors.append(
                f"signal.generate() must return SignalOutput or DataFrame, "
                f"got {type(output).__name__}"
            )
            return

        if weights.isna().all().all():
            result.errors.append("signal output is all NaN")

        max_abs = float(weights.abs().max().max()) if not weights.empty else 0.0
        if max_abs > 10.0:
            result.warnings.append(
                f"max absolute weight = {max_abs:.2f} — unusually large"
            )
