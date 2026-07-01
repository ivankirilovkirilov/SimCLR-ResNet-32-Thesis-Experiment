import os
import random
import torch
import torchvision
import argparse
import json
import numpy as np
from torch.utils.data import random_split, DataLoader, Subset

# Local base directory and models folder inside this package
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
models_dir = os.path.join(BASE_DIR, 'models')
DATA_ROOT = os.path.join(BASE_DIR, 'data')
os.makedirs(models_dir, exist_ok=True)

from models import SimCLRModel, ClassifierModel, LinearClassifier
from data import DataLoaderFactory
from trainers import ClassifierTrainer

# Hyperparameters
BATCH_SIZE = 256
CLASSIFIER_EPOCHS = 50
NUM_WORKERS = 0

# Device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def main(model_path, seed=42):
    set_seed(seed)

    # Load trained SimCLR model
    model = SimCLRModel().to(device)
    model.load_state_dict(torch.load(model_path, map_location='cpu'))
    print(f"Loaded SimCLR model from {model_path}.")

    # Data
    train_dataset = torchvision.datasets.CIFAR10(root=DATA_ROOT, train=True, download=True, transform=DataLoaderFactory.get_eval_transform())
    test_dataset = torchvision.datasets.CIFAR10(root=DATA_ROOT, train=False, download=True, transform=DataLoaderFactory.get_eval_transform())

    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

    # Train sizes
    train_sizes = [500, 1000, 5000, 10000]
    results = {}

    for size in train_sizes:
        print(f"\nTraining classifier with {size} samples...")
        # Subset
        subset_indices = torch.randperm(len(train_dataset), generator=torch.Generator().manual_seed(seed))[:size]
        subset = Subset(train_dataset, subset_indices)

        # Split
        val_size = max(1, size // 10)
        train_size = size - val_size
        train_subset, val_subset = random_split(subset, [train_size, val_size], generator=torch.Generator().manual_seed(42))

        # Loaders
        train_loader = DataLoader(train_subset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True)
        val_loader = DataLoader(val_subset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

        # Classifier
        classifier = LinearClassifier().to(device)
        trainer = ClassifierTrainer(model, classifier, epochs=CLASSIFIER_EPOCHS, device=device, freeze_encoder=True)

        # Train
        train_results = trainer.train(train_loader, val_loader)
        accuracy = trainer.evaluate(test_loader)

        # Save
        classifier_path = os.path.join(models_dir, f'best_classifier_{size}.pth')
        torch.save(classifier.state_dict(), classifier_path)
        print(f"Saved classifier to {classifier_path}")
        print(f"RESULT: {model_path} {size} {accuracy:.2f}")

        results[size] = {
            'test_accuracy': accuracy,
            'training_metrics': train_results
        }

    # Save results to JSON
    output_results = {
        "experiment": "linear_evaluation",
        "model_path": model_path,
        "config": {
            "batch_size": BATCH_SIZE,
            "epochs": CLASSIFIER_EPOCHS,
            "seed": seed,
        },
        "results": results
    }

    # Use only the base filename (without extension) to avoid creating nested dirs
    safe_model_path = os.path.splitext(os.path.basename(model_path))[0]
    # Replace any remaining path separators with underscores (defensive)
    safe_model_path = safe_model_path.replace(os.sep, '_').replace('/', '_').replace('\\', '_')
    json_filename = os.path.join(models_dir, f'linear_eval_{safe_model_path}_results.json')
    with open(json_filename, 'w') as f:
        json.dump(output_results, f, indent=4)
    print(f"Results saved to {json_filename}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train classifier on SimCLR model')
    parser.add_argument('model_path', type=str, help='Path to the SimCLR model file')
    parser.add_argument('--seed', type=int, default=42, help='Global random seed for subset sampling and training')
    args = parser.parse_args()
    main(args.model_path, seed=args.seed)
