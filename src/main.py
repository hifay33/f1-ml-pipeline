import argparse
import json
from src.config import ExperimentConfig
from src.pipeline import F1RaceWinPipeline
from src.strategies import get_model_strategy

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run reproducible F1 ML classification pipeline.")
    parser.add_argument("--model", type=str, default="logreg", help="Model name: logreg or rf")
    parser.add_argument("--seed", type=int, default=42, help="Random state seed")
    parser.add_argument(
        "--output",
        type=str,
        default="artifacts/logreg_report.json",
        help="Path to output JSON report",
    )
    return parser.parse_args()

def main() -> None:
    args = parse_args()
    config = ExperimentConfig(
        random_state=args.seed,
        model_name=args.model,
        output_path=args.output,
    )
    strategy = get_model_strategy(config.model_name, random_state=config.random_state)
    pipeline = F1RaceWinPipeline(config=config, model_strategy=strategy)
    report = pipeline.run()
    print(json.dumps(report, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()
