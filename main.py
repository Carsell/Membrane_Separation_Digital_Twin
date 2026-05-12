"""Command-line entry point for the Membrane Separation Digital Twin project.

Run this module to rebuild the main project artifacts from scratch: synthetic
raw data, model-ready features, trained models, anomaly charts and performance
summary reports.
"""

from src.config import PROJECT_NAME
from src.anomaly_detection import run_anomaly_detection_pipeline
from src.data_generator import generate_synthetic_dataset
from src.feature_engineering import prepare_model_ready_dataset
from src.train_flux_model import train_flux_model
from src.train_permeability_model import train_permeability_model
from src.train_quality_model import train_quality_model


def main() -> None:
    """Run the reproducible end-to-end digital twin build pipeline."""
    print(f"Building {PROJECT_NAME} artifacts...")

    raw_data = generate_synthetic_dataset()
    print(f"Generated raw synthetic process data: {len(raw_data):,} hourly rows")

    processed_data = prepare_model_ready_dataset()
    print(f"Prepared model-ready data: {len(processed_data):,} rows")

    flux_model = train_flux_model()
    permeability_model = train_permeability_model()
    quality_model = train_quality_model()
    anomaly_results = run_anomaly_detection_pipeline()

    print("Training complete.")
    print(f"Best flux model: {flux_model['best_model_name']}")
    print(f"Best permeability model: {permeability_model['best_model_name']}")
    print(f"Best quality classifier: {quality_model['best_classification_model_name']}")
    print(f"Anomaly detector F1-score: {anomaly_results['metrics']['F1']:.3f}")
    print("Artifacts are available in data/, models/ and reports/.")


if __name__ == "__main__":
    main()
