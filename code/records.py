"""Result files and sanity checks shared by all tasks."""
import csv
import json

import numpy as np


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_figure(fig, folder, name):
    import matplotlib.pyplot as plt
    folder.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(folder / f"{name}.{ext}", dpi=160)
    plt.close(fig)


def require_finite(*arrays):
    if not all(np.isfinite(np.asarray(a)).all() for a in arrays):
        raise FloatingPointError("Nonfinite state or update")
