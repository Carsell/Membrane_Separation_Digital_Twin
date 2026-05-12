"""Central configuration for the Membrane Separation Digital Twin project.

Keep physical constants, unit conventions, file paths, and model settings in
this module so experiments are reproducible and easy to audit.
"""

from pathlib import Path


PROJECT_NAME = "Membrane Separation Digital Twin"
RANDOM_SEED = 42

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_RAW_DIR = ROOT_DIR / "data" / "raw"
DATA_PROCESSED_DIR = ROOT_DIR / "data" / "processed"
MODEL_DIR = ROOT_DIR / "models"
FIGURE_DIR = ROOT_DIR / "reports" / "figures"

# TODO: Add membrane area, fluid-property assumptions, unit definitions, and
# baseline operating envelopes for synthetic process simulations.
