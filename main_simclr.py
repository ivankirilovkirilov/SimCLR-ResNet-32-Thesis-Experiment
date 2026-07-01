import os
import argparse
import random
import torch
import matplotlib.pyplot as plt
import json
import numpy as np

# Local base directory (this folder)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# local models folder inside resnet32
models_dir = os.path.join(BASE_DIR, 'models')
os.makedirs(models_dir, exist_ok=True)

from models import SimCLRModel
from data import DataLoaderFactory
from trainers import SimCLRTrainer


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def main(args):
    set_seed(args.seed)

    # Resolve device
    device = torch.device(args.device if args.device else ('cuda' if torch.cuda.is_available() else 'cpu'))
    print(f"Using device: {device}")

    train_loader = DataLoaderFactory.create_simclr_loader_full(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    # Model
    model = SimCLRModel(args.projection_dim, args.hidden_dim)

    # Optionally load a pretrained checkpoint
    if args.pretrained_checkpoint:
        pretrained_path = os.path.join(models_dir, args.pretrained_checkpoint)
        if os.path.exists(pretrained_path):
            model.load_state_dict(torch.load(pretrained_path, map_location='cpu'))
            print(f"Loaded pre-trained SimCLR model weights from {pretrained_path}.")
        else:
            print(f"Pretrained model not found at {pretrained_path}; starting from scratch.")

    # Trainer
    trainer = SimCLRTrainer(model, learning_rate=args.lr, temperature=args.temperature, epochs=args.epochs, device=device)

    # Pre-training
    print("Starting SimCLR pre-training...")
    training_results = trainer.train(train_loader)

    # Plot training loss
    plt.plot(training_results['losses'])
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('SimCLR Training Loss')
    plt.savefig(os.path.join(models_dir, 'simclr_loss.png'))
    plt.close()

    # Save final model
    continued_path = os.path.join(models_dir, 'continued_simclr_model.pth')
    torch.save(model.state_dict(), continued_path)
    print(f"Saved continued SimCLR model to {continued_path}.")

    # Save results to JSON
    results = {
        "experiment": "simclr_continued_training",
            "config": {
            "batch_size": args.batch_size,
            "epochs": args.epochs,
            "learning_rate": args.lr,
            "temperature": args.temperature,
            "projection_dim": args.projection_dim,
            "num_workers": args.num_workers,
                "seed": args.seed,
        },
        "training_results": training_results
    }

    json_path = os.path.join(models_dir, 'simclr_training_results.json')
    with open(json_path, 'w') as f:
        json.dump(results, f, indent=4)
    print(f"Training results saved to {json_path}")


if __name__ == "__main__":
    """
    Example usage:
    python main_simclr.py --batch-size 256 --epochs 200  --num-workers 6 --device cuda

    python main_simclr.py --num-workers 6 --device cuda
    """
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--epochs', type=int, default=400)
    parser.add_argument('--lr', type=float, default=0.005)
    parser.add_argument('--temperature', type=float, default=0.5)
    parser.add_argument('--projection-dim', type=int, default=128)
    parser.add_argument('--hidden-dim', type=int, default=512)
    parser.add_argument('--num-workers', type=int, default=6)
    parser.add_argument('--device', type=str, default=None, help='device string (e.g. cuda or cuda:0)')
    parser.add_argument('--pretrained-checkpoint', type=str, default='', help='optional pretrained checkpoint filename in models_dir')
    parser.add_argument('--seed', type=int, default=42, help='Global random seed')
    args = parser.parse_args()

    main(args)
