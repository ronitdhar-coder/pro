import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agrivision.disease_model import train_disease_model
from src.agrivision.ripeness import train_ripeness_model
from src.agrivision.yield_model import train_yield_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Train AgriVision AI models")
    parser.add_argument("--module", choices=("disease", "ripeness", "yield"), required=True)
    parser.add_argument("--train-dir")
    parser.add_argument("--validation-dir")
    parser.add_argument("--records")
    parser.add_argument("--target")
    parser.add_argument("--model-dir", default="models")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--architecture", default="MobileNetV2")
    parser.add_argument("--xgboost", action="store_true")
    args = parser.parse_args()

    if args.module in ("disease", "ripeness"):
        if not args.train_dir or not args.validation_dir:
            parser.error("--train-dir and --validation-dir are required")
        if args.module == "disease":
            result = train_disease_model(
                args.train_dir,
                args.validation_dir,
                args.model_dir,
                args.architecture,
                args.epochs,
            )
        else:
            result = train_ripeness_model(
                args.train_dir,
                args.validation_dir,
                args.model_dir,
                args.epochs,
            )
        print(result)
        return

    if not args.records or not args.target:
        parser.error("--records and --target are required")
    import pandas as pd

    records = pd.read_csv(args.records).to_dict(orient="records")
    result = train_yield_model(
        records,
        args.target,
        args.model_dir,
        use_xgboost=args.xgboost,
    )
    print(result)


if __name__ == "__main__":
    main()
