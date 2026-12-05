"""Execute notebooks/stt_ctc_overfit.ipynb cleanly and save all cell outputs."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import nbformat
from nbclient import NotebookClient


def execute_notebook(nb_path: str | Path = "notebooks/stt_ctc_overfit.ipynb") -> None:
    tmp_root = Path(tempfile.mkdtemp(prefix="jupyter_exec_"))
    os.environ["JUPYTER_CONFIG_DIR"] = str(tmp_root / "config")
    os.environ["JUPYTER_DATA_DIR"] = str(tmp_root / "data")
    os.environ["JUPYTER_RUNTIME_DIR"] = str(tmp_root / "runtime")
    os.environ["IPYTHONDIR"] = str(tmp_root / "ipython")
    os.environ["MPLCONFIGDIR"] = str(tmp_root / "mpl")

    path = Path(nb_path)
    with path.open("r", encoding="utf-8") as f:
        nb = nbformat.read(f, as_version=4)

    client = NotebookClient(
        nb,
        timeout=600,
        kernel_name="python3",
        resources={"metadata": {"path": str(path.parent.resolve())}},
    )
    client.execute()

    with path.open("w", encoding="utf-8") as f:
        nbformat.write(nb, f)
    print(f"Executed and saved notebook with all outputs: {path}")


if __name__ == "__main__":
    execute_notebook()
