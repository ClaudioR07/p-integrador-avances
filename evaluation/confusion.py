"""Figuras de matriz 6×6 exportables, orden fijo y sin unidades supuestas."""
from pathlib import Path
import numpy as np

from datasets.loader import CLASS_NAMES


def save_confusion(matrix, title, directory, stem):
    import os
    os.environ.setdefault("MPLCONFIGDIR",str(Path("artifacts/results/matplotlib_cache").resolve()))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    directory = Path(directory)
    directory.mkdir(parents=True,exist_ok=True)
    values = np.asarray(matrix,dtype=float)
    for normalized in (False,True):
        shown = values / np.maximum(values.sum(axis=1,keepdims=True),1) if normalized else values
        fig,axis = plt.subplots(figsize=(6.5,5.5),layout="constrained")
        image = axis.imshow(shown,cmap="Blues",vmin=0,vmax=1 if normalized else None)
        for row in range(6):
            for column in range(6):
                text = f"{shown[row,column]:.2f}" if normalized else str(int(shown[row,column]))
                axis.text(column,row,text,ha="center",va="center",color="white" if shown[row,column]>shown.max()*.6 else "black")
        axis.set_xticks(range(6),CLASS_NAMES)
        axis.set_yticks(range(6),CLASS_NAMES)
        axis.set_xlabel("Clase predicha")
        axis.set_ylabel("Clase real")
        axis.set_title(title+(" — normalizada por clase" if normalized else " — conteos"),fontsize=11)
        fig.colorbar(image,ax=axis,shrink=.75)
        prefix = directory/(stem+("_normalized" if normalized else "_counts"))
        fig.savefig(prefix.with_suffix(".png"),dpi=180)
        fig.savefig(prefix.with_suffix(".pdf"),metadata={"CreationDate":None,"ModDate":None})
        plt.close(fig)
