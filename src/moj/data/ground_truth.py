"""Ground-truth checking for verifiable domains (math answer match, code tests)."""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

# ---------------- math ----------------

_BOXED = re.compile(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}")


def extract_final_answer(text: str) -> str | None:
    """Pull a final answer out of a model response or MATH reference solution."""
    boxed = _BOXED.findall(text)
    if boxed:
        return boxed[-1].strip()
    m = re.search(r"####\s*(.+?)\s*$", text, re.MULTILINE)
    if m:
        return m.group(1).strip()
    # Stop at a sentence-ending period, but keep decimal points ("3.5" not "3")
    m = re.search(
        r"(?:final answer|answer)(?:\s*(?:is|:))\s*(.+?)(?=\.\s|\.$|$|\n)", text, re.IGNORECASE
    )
    if m:
        return m.group(1).strip()
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
    return nums[-1] if nums else None


def _norm(ans: str) -> str:
    ans = ans.strip().strip("$").replace(",", "").replace(" ", "")
    ans = re.sub(r"\\text\{[^}]*\}", "", ans)
    ans = ans.rstrip(".")
    try:
        return str(float(ans)).rstrip("0").rstrip(".")
    except ValueError:
        return ans.lower()


def math_correct(response: str, reference: str) -> bool:
    """reference may be a bare answer (GSM8K) or a full solution with \\boxed{} (MATH)."""
    ref = extract_final_answer(reference) or reference.strip()
    got = extract_final_answer(response)
    return got is not None and _norm(got) == _norm(ref)


# ---------------- code ----------------

_CODE_BLOCK = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL)


def extract_code(text: str) -> str:
    blocks = _CODE_BLOCK.findall(text)
    return blocks[-1] if blocks else text


def code_correct(response: str, tests: list[str], timeout: float = 10.0) -> bool:
    """Run extracted code + assert-style tests in a subprocess. Local/Modal use only —
    executes untrusted model code; do not run on a machine you care about without a sandbox."""
    program = extract_code(response) + "\n\n" + "\n".join(tests) + "\n"
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "prog.py"
        path.write_text(program)
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(path)],
                check=False,
                env={"PATH": os.defpath},
                capture_output=True,
                timeout=timeout,
                cwd=td,
            )
            return proc.returncode == 0
        except subprocess.TimeoutExpired:
            return False
