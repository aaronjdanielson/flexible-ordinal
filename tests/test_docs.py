"""The Python examples in README.md and docs/user-guide.md run as written.

Each file's ``python`` code blocks run in order in one namespace, the way a
reader would paste them into a session. They train real models and need
scikit-learn and pandas, so they run only when FLEXIBLE_ORDINAL_DOC_TESTS=1;
CI sets it in one job.
"""

import os
import re
import warnings
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCUMENTS = ["README.md", "docs/user-guide.md"]

pytestmark = pytest.mark.skipif(
    os.environ.get("FLEXIBLE_ORDINAL_DOC_TESTS") != "1",
    reason="set FLEXIBLE_ORDINAL_DOC_TESTS=1 to run the documentation examples",
)


def _python_blocks(text):
    return re.findall(r"^```python\n(.*?)^```", text, flags=re.DOTALL | re.MULTILINE)


@pytest.mark.parametrize("document", DOCUMENTS)
def test_documentation_examples_run(document, tmp_path, monkeypatch):
    pytest.importorskip("sklearn")
    pytest.importorskip("pandas")
    path = ROOT / document
    if not path.exists():
        pytest.skip(f"{document} is not in this source tree")
    blocks = _python_blocks(path.read_text(encoding="utf-8"))
    assert blocks, f"no python blocks found in {document}"
    monkeypatch.chdir(tmp_path)  # examples write artifacts/ relative to the working directory
    namespace = {"__name__": "__documentation__"}
    with warnings.catch_warnings():
        # A short example budget may end training at the cap; that is not a failure here.
        warnings.filterwarnings("ignore", message="Training of .* reached the epoch limit")
        for number, block in enumerate(blocks, 1):
            exec(compile(block, f"{document}, python block {number}", "exec"), namespace)
