import argparse
import time
from pathlib import Path

import torch

from core import (
    ACTIVATIONS, H_2D_LIST, H_LIST, SEEDS,
    export_model, make_1d_data, make_2d_data, to_tensors, train_model,
)


def run_1d(epochs, lr, seeds):
    tensors = to_tensors(*make_1d_data())
    models, losses, test_mse = {}, {}, {}

    for act in ACTIVATIONS:
        for h in H_LIST:
            best = None
            for seed in seeds:
                run = train_model(1, h, act, *tensors, epochs=epochs, lr=lr, seed=seed)
                if best is None or run[2][-1] < best[2][-1]:
                    best = run

            model, mse, history = best
            key = f"{act}/{h}"
            models[key] = export_model(model)
            losses[key] = torch.tensor(history)
            test_mse[key] = mse
            print(f"1D  {act:<8} H={h:<3d} test MSE = {mse:.6f}")

    return {"models": models, "losses": losses, "test_mse": test_mse}


def run_2d(epochs, lr):
    tensors = to_tensors(*make_2d_data())
    models, losses, test_mse = {}, {}, {}

    for h in H_2D_LIST:
        model, mse, history = train_model(2, h, "tanh", *tensors, epochs=epochs, lr=lr, seed=42)
        key = str(h)
        models[key] = export_model(model)
        losses[key] = torch.tensor(history)
        test_mse[key] = mse
        print(f"2D  tanh     H={h:<3d} test MSE = {mse:.6f}")

    return {"models": models, "losses": losses, "test_mse": test_mse}


def main():
    parser = argparse.ArgumentParser(description="Train all models used by the Streamlit app.")
    parser.add_argument("--epochs-1d", type=int, default=4000)
    parser.add_argument("--epochs-2d", type=int, default=5000)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--out", type=Path, default=Path("artifacts/experiments.pt"))
    args = parser.parse_args()

    torch.set_num_threads(1)
    start = time.time()

    results = {
        "config": {
            "epochs_1d": args.epochs_1d,
            "epochs_2d": args.epochs_2d,
            "lr": args.lr,
            "seeds": args.seeds,
        },
        "1d": run_1d(args.epochs_1d, args.lr, args.seeds),
        "2d": run_2d(args.epochs_2d, args.lr),
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(results, args.out)
    print(f"\nSaved {args.out} in {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
