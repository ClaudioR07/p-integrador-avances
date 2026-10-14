"""Programa 002: delega en el módulo central, sin duplicar código."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from experiments.exp01_baseline_directo import main

if __name__ == "__main__":
    main()
