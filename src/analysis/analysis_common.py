import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PHASE2_RUN = ROOT / "phase2_results" / "20261214_011948"

SINGLE_CONDITIONS = [
    "baseline",
    "noise",
    "blur",
    "brightness",
    "compression",
]
COMBINATION_CONDITIONS = [
    "noise_blur",
    "noise_brightness",
    "compression_blur",
    "compression_brightness",
]
CONDITION_LABELS = {
    "baseline": "Baseline",
    "noise": "Gaussian Noise",
    "blur": "Gaussian Blur",
    "brightness": "Brightness/Contrast",
    "compression": "JPEG Compression",
    "noise_blur": "Noise + Blur",
    "noise_brightness": "Noise + Brightness/Contrast",
    "compression_blur": "JPEG + Blur",
    "compression_brightness": "JPEG + Brightness/Contrast",
}


@dataclass
class AnalysisContext:
    phase2_run: Path
    combination_run: Path | None
    conditions: list[str]
    labels: list[str]
    seeds: list[int]
    epochs: int
    figures_dir: Path
    tables_dir: Path

    def run_for_condition(self, condition):
        if condition in COMBINATION_CONDITIONS:
            if self.combination_run is None:
                raise ValueError(
                    f"{condition} requires --combination-run")
            return self.combination_run
        return self.phase2_run

    @property
    def result_runs(self):
        runs = [self.phase2_run]
        if self.combination_run is not None:
            runs.append(self.combination_run)
        return runs


def _read_config(run_dir):
    config_path = run_dir / "config.json"
    if not config_path.is_file():
        return {}
    with open(config_path) as file:
        return json.load(file)


def create_context(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--phase2-run",
        type=Path,
        default=DEFAULT_PHASE2_RUN,
        help="single-augmentation Phase 2 result directory",
    )
    parser.add_argument(
        "--combination-run",
        type=Path,
        help="combination result directory to include in the analysis",
    )
    args = parser.parse_args()
    phase2_run = args.phase2_run.resolve()
    combination_run = (
        args.combination_run.resolve() if args.combination_run else None
    )

    if not phase2_run.is_dir():
        raise FileNotFoundError(f"Phase 2 run directory not found: {phase2_run}")
    base_config = _read_config(phase2_run)
    base_conditions = base_config.get("conditions", SINGLE_CONDITIONS)
    seeds = sorted(int(seed) for seed in base_config.get("seeds", [0, 1, 2]))
    epochs = int(base_config.get("epochs", 40))

    if combination_run is not None:
        if not combination_run.is_dir():
            raise FileNotFoundError(
                f"Combination run directory not found: {combination_run}")
        combination_config = _read_config(combination_run)
        if not combination_config:
            raise FileNotFoundError(
                f"Missing config.json in {combination_run}")
        combination_conditions = combination_config.get("conditions", [])
        if not combination_conditions:
            raise ValueError(
                f"No conditions configured in {combination_run / 'config.json'}")
        combination_seeds = sorted(
            int(seed) for seed in combination_config.get("seeds", []))
        if combination_seeds != seeds:
            raise ValueError(
                "The single-augmentation and combination runs must use the "
                f"same seeds; got {seeds} and {combination_seeds}.")
        combination_epochs = int(combination_config.get("epochs", epochs))
        if combination_epochs != epochs:
            raise ValueError(
                "The single-augmentation and combination runs must use the "
                f"same epoch count; got {epochs} and {combination_epochs}.")
        unknown_conditions = set(combination_conditions) - set(
            COMBINATION_CONDITIONS)
        if unknown_conditions:
            raise ValueError(
                "Unexpected conditions in combination run: "
                f"{sorted(unknown_conditions)}")
        conditions = list(dict.fromkeys(
            [*base_conditions, *combination_conditions]))
        output_dir = ROOT / "analysis_results" / "combination_models"
    else:
        combination_conditions = []
        conditions = list(base_conditions)
        output_dir = ROOT / "analysis_results"

    unknown_base_conditions = set(base_conditions) - set(SINGLE_CONDITIONS)
    if unknown_base_conditions:
        raise ValueError(
            f"Unexpected conditions in Phase 2 run: "
            f"{sorted(unknown_base_conditions)}")

    figures_dir = output_dir / "figures"
    tables_dir = output_dir / "tables"
    figures_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    return AnalysisContext(
        phase2_run=phase2_run,
        combination_run=combination_run,
        conditions=conditions,
        labels=[CONDITION_LABELS[condition] for condition in conditions],
        seeds=seeds,
        epochs=epochs,
        figures_dir=figures_dir,
        tables_dir=tables_dir,
    )


def read_result_rows(context, filename):
    rows = []
    for run_dir in context.result_runs:
        path = run_dir / filename
        if not path.is_file():
            raise FileNotFoundError(f"Analysis input not found: {path}")
        with open(path, newline="") as file:
            rows.extend(csv.DictReader(file))
    return rows
