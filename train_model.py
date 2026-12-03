"""Rebuild every result by executing the notebook (about 5 minutes).

The notebook is the only place where models are selected and trained, so the
report, the saved model and the app can never disagree.
"""
import subprocess
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

PATH = Path(__file__).resolve().parent / "notebooks" / "final_ml_project.ipynb"

if __name__ == "__main__":
    notebook = nbformat.read(PATH, as_version=4)
    NotebookClient(notebook, timeout=1800, resources={"metadata": {"path": str(PATH.parent)}}).execute()
    nbformat.write(notebook, PATH)
    # The 3D claim map depends on the saved model, so rebuild it afterwards.
    subprocess.run([sys.executable, str(PATH.parents[1] / "scripts" / "create_claim_map.py")], check=True)
    print("Done: models/, reports/ and the notebook outputs are up to date.")
