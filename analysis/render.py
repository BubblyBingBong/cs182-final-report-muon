"""Generate the empirical plots and tables from the results/ tree in a working directory."""
import os
from pathlib import Path
import subprocess
import sys


def render(directory, stdout=None):
    # Run each plot with its own Matplotlib settings. Module lookup stays in this checkout.
    repo = Path(__file__).resolve().parents[1]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(repo), os.environ.get("PYTHONPATH", "")])}
    for module in ("plots.input_spectrum", "plots.loss_curves", "plots.damping",
                   "plots.snowflake_diagnosis", "analysis.tables"):
        subprocess.run([sys.executable, "-m", module], cwd=directory, env=env, stdout=stdout, check=True)


if __name__ == "__main__":
    render(Path.cwd())
