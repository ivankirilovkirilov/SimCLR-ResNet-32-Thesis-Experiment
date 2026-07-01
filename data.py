import os
import torch
from torch.utils.data import DataLoader, Dataset
import torchvision
import torchvision.transforms as transforms
from PIL import Image

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_ROOT = os.path.join(BASE_DIR, 'data')


def build_loader_kwargs(num_workers: int) -> dict:
    kwargs = {
        'num_workers': num_workers,
        'pin_memory': True,
    }
    if num_workers > 0:
        kwargs['persistent_workers'] = True
        kwargs['prefetch_factor'] = 2
    return kwargs

class ContrastiveTransform:
    """Data augmentation for contrastive learning."""
    def __init__(self, base_transforms):
        self.base_transforms = base_transforms

    def __call__(self, x):
        # Apply two different augmentations to the same image
        return self.base_transforms(x), self.base_transforms(x)

class CombinedCIFAR10Contrastive(Dataset):
    """CIFAR-10 contrastive dataset using both train and test sets (60k images)."""
    def __init__(self, root=None, download=True, transform=None):
        dataset_root = root or DATA_ROOT
        self.train_cifar = torchvision.datasets.CIFAR10(root=dataset_root, train=True, download=download, transform=None)
        self.test_cifar = torchvision.datasets.CIFAR10(root=dataset_root, train=False, download=download, transform=None)
        
        # Combine data and targets
        self.data = [Image.fromarray(img) for img in self.train_cifar.data] + [Image.fromarray(img) for img in self.test_cifar.data]
        self.targets = self.train_cifar.targets + self.test_cifar.targets
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img = self.data[idx]
        if self.transform:
            return self.transform(img)
        return img

class DataLoaderFactory:
    """Factory for creating data loaders."""
    @staticmethod
    def get_contrastive_transform():
        return transforms.Compose([
            transforms.RandomResizedCrop(32, scale=(0.2, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomApply([transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8),
            transforms.RandomGrayscale(p=0.2),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ])

    @staticmethod
    def get_eval_transform():
        return transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ])

    @staticmethod
    def get_supervised_transform():
        return transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ])

    @staticmethod
    def get_aug_transform(level: str):
        """Return train-time transform by augmentation level: 'low', 'medium', or 'high'."""
        if level == 'low':
            return DataLoaderFactory.get_eval_transform()
        elif level == 'medium':
            return DataLoaderFactory.get_supervised_transform()
        elif level == 'high':
            return DataLoaderFactory.get_contrastive_transform()
        else:
            raise ValueError(f"Unknown augmentation level '{level}'. Use 'low', 'medium', or 'high'.")

    @staticmethod
    def create_simclr_loader_full(batch_size=256, num_workers=0, root=None):
        """
        Create a SimCLR dataloader. Augmentations are generated on-the-fly by the DataLoader workers.
        """
        transform = ContrastiveTransform(DataLoaderFactory.get_contrastive_transform())
        dataset = CombinedCIFAR10Contrastive(root=root or DATA_ROOT, transform=transform)

        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            drop_last=True,
            **build_loader_kwargs(num_workers),
        )

    @staticmethod
    def create_eval_loader(train=True, batch_size=256, num_workers=0, root=None):
        transform = DataLoaderFactory.get_eval_transform()
        dataset = torchvision.datasets.CIFAR10(root=root or DATA_ROOT, train=train, download=True, transform=transform)
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            **build_loader_kwargs(num_workers),
        )

    @staticmethod
    def create_supervised_loader(train=True, batch_size=256, num_workers=0, root=None):
        transform = DataLoaderFactory.get_supervised_transform()
        dataset = torchvision.datasets.CIFAR10(root=root or DATA_ROOT, train=train, download=True, transform=transform)
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            **build_loader_kwargs(num_workers),
        )
