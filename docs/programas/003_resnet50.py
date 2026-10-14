"""Programa 003: delega en el módulo central, sin duplicar código."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from experiments.exp02_resnet_svm_rf import main

if __name__ == "__main__":
    main()
