import copy
import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm
from models import SimCLRModel, ClassifierModel, LinearClassifier
from losses import NTXentLoss, CrossEntropyLoss

# Use a local models/ directory inside this package
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
models_dir = os.path.join(BASE_DIR, 'models')
os.makedirs(models_dir, exist_ok=True)

class SimCLRTrainer:
    """Trainer for SimCLR pre-training."""
    def __init__(self, model, learning_rate=0.0005, temperature=0.5, epochs=200, patience=20, device='cuda', best_model_path=None):
        self.model = model.to(device)
        self.device = device
        self.use_amp = str(device).startswith('cuda')
        self.amp_device_type = 'cuda' if self.use_amp else 'cpu'
        self.learning_rate = learning_rate
        self.temperature = temperature
        self.epochs = epochs
        self.patience = patience
        default_name = f'best_simclr_model_lr_{learning_rate}_epochs_{epochs}.pth'
        self.best_model_path = best_model_path or os.path.join(models_dir, default_name)
        os.makedirs(os.path.dirname(self.best_model_path), exist_ok=True)
        self.optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=epochs)
        self.scaler = torch.amp.GradScaler(self.amp_device_type, enabled=self.use_amp)
        self.loss_fn = NTXentLoss(temperature)

    def train(self, dataloader):
        self.model.train()
        losses = []
        best_loss = float('inf')
        patience_counter = 0
        learning_rates = []
        start_time = time.perf_counter()

        for epoch in range(self.epochs):
            epoch_loss = 0
            for x_i, x_j in tqdm(dataloader, desc=f"Epoch {epoch+1}/{self.epochs}"):
                x_i, x_j = x_i.to(self.device, non_blocking=True), x_j.to(self.device, non_blocking=True)

                self.optimizer.zero_grad()

                # Mixed precision forward pass
                with torch.amp.autocast(device_type=self.amp_device_type, enabled=self.use_amp):
                    _, z_i = self.model(x_i)
                    _, z_j = self.model(x_j)
                    loss = self.loss_fn(z_i, z_j)

                # Scaled backward and optimizer step
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()

                epoch_loss += loss.item()

            avg_loss = epoch_loss / len(dataloader)
            current_lr = self.scheduler.get_last_lr()[0]
            losses.append(avg_loss)
            learning_rates.append(current_lr)
            print(f"Epoch {epoch+1}, Loss: {avg_loss:.4f}, LR: {current_lr:.6f}")
            self.scheduler.step()

            # Early stopping
            if avg_loss < best_loss:
                best_loss = avg_loss
                patience_counter = 0
                torch.save(self.model.state_dict(), self.best_model_path)
                print(f"Saved best SimCLR model to {self.best_model_path} with loss: {best_loss:.4f}")
            else:
                patience_counter += 1
                if patience_counter >= self.patience:
                    print(f"Early stopping at epoch {epoch+1}, best loss: {best_loss:.4f}")
                    break

        duration_seconds = time.perf_counter() - start_time

        return {
            'losses': losses,
            'learning_rates': learning_rates,
            'best_loss': best_loss,
            'epochs_trained': len(losses),
            'duration_seconds': round(duration_seconds, 3),
            'mean_epoch_seconds': round(duration_seconds / max(1, len(losses)), 3),
        }

class ClassifierTrainer:
    """Trainer for linear evaluation or supervised training."""
    def __init__(self, model, classifier=None, learning_rate=0.001, epochs=50, patience=10, device='cuda', freeze_encoder=True):
        self.model = model.to(device)
        self.classifier = classifier.to(device) if classifier else None
        self.device = device
        self.use_amp = str(device).startswith('cuda')
        self.amp_device_type = 'cuda' if self.use_amp else 'cpu'
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.patience = patience
        self.freeze_encoder = freeze_encoder
        self.loss_fn = CrossEntropyLoss()
        self.scaler = torch.amp.GradScaler(self.amp_device_type, enabled=self.use_amp)

        if self.freeze_encoder and self.classifier:
            # Freeze encoder for linear evaluation
            for param in self.model.encoder.parameters():
                param.requires_grad = False
            self.optimizer = optim.Adam(self.classifier.parameters(), lr=learning_rate)
        else:
            # Train entire model for supervised
            self.optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)

        # Add learning rate scheduler (CosineAnnealingLR for consistency)
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=epochs)

    def train(self, train_loader, val_loader):
        if self.freeze_encoder and self.classifier:
            self.model.eval()
            self.classifier.train()
        else:
            self.model.train()

        best_val_acc = 0.0
        patience_counter = 0
        best_state = None
        train_losses = []
        train_accuracies = []
        val_losses = []
        val_accuracies = []
        start_time = time.perf_counter()

        for epoch in range(self.epochs):
            train_loss = 0
            train_correct = 0
            train_total = 0
            for images, labels in train_loader:
                images, labels = images.to(self.device, non_blocking=True), labels.to(self.device, non_blocking=True)
                self.optimizer.zero_grad()
                with torch.amp.autocast(device_type=self.amp_device_type, enabled=self.use_amp):
                    if self.freeze_encoder and self.classifier:
                        with torch.no_grad():
                            features, _ = self.model(images)
                        outputs = self.classifier(features)
                    else:
                        outputs = self.model(images)
                    loss = self.loss_fn(outputs, labels)
                self.scaler.scale(loss).backward()
                nn.utils.clip_grad_norm_(self.model.parameters() if not self.freeze_encoder else self.classifier.parameters(), max_norm=1.0)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                train_loss += loss.item()
                _, predicted = torch.max(outputs, 1)
                train_correct += (predicted == labels).sum().item()
                train_total += labels.size(0)
            train_loss /= len(train_loader)
            train_acc = 100 * train_correct / train_total

            # Scheduler step
            current_lr = self.scheduler.get_last_lr()[0]
            print(f"Epoch {epoch+1}, Loss: {train_loss:.4f}, LR: {current_lr:.6f}")
            self.scheduler.step()

            # Validate
            if self.freeze_encoder and self.classifier:
                self.classifier.eval()
            else:
                self.model.eval()
            val_correct = 0
            val_total = 0
            val_loss = 0
            with torch.no_grad():
                for images, labels in val_loader:
                    images, labels = images.to(self.device, non_blocking=True), labels.to(self.device, non_blocking=True)
                    if self.freeze_encoder and self.classifier:
                        features, _ = self.model(images)
                        outputs = self.classifier(features)
                    else:
                        outputs = self.model(images)
                    loss = self.loss_fn(outputs, labels)
                    val_loss += loss.item()
                    _, predicted = torch.max(outputs, 1)
                    val_total += labels.size(0)
                    val_correct += (predicted == labels).sum().item()
                    val_loss /= max(1, len(val_loader))
            val_acc = 100 * val_correct / val_total if val_total > 0 else 0.0
            train_losses.append(train_loss)
            train_accuracies.append(train_acc)
            val_losses.append(val_loss)
            val_accuracies.append(val_acc)

            # Check for improvement
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                patience_counter = 0
                if self.freeze_encoder and self.classifier:
                    best_state = copy.deepcopy(self.classifier.state_dict())
                else:
                    best_state = copy.deepcopy(self.model.state_dict())
            else:
                patience_counter += 1
                if patience_counter >= self.patience:
                    print(f"Early stopping at epoch {epoch+1}, best val acc: {best_val_acc:.2f}%")
                    break
            if self.freeze_encoder and self.classifier:
                self.classifier.train()
            else:
                self.model.train()

        # Load best state
        if best_state:
            if self.freeze_encoder and self.classifier:
                self.classifier.load_state_dict(best_state)
            else:
                self.model.load_state_dict(best_state)

        duration_seconds = time.perf_counter() - start_time

        return {
            'best_val_acc': best_val_acc,
            'train_losses': train_losses,
            'train_accuracies': train_accuracies,
            'val_losses': val_losses,
            'val_accuracies': val_accuracies,
            'epochs_trained': len(train_losses),
            'duration_seconds': round(duration_seconds, 3),
            'mean_epoch_seconds': round(duration_seconds / max(1, len(train_losses)), 3),
        }

    def evaluate(self, test_loader):
        correct = 0
        total = 0
        self.model.eval()
        if self.classifier:
            self.classifier.eval()
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(self.device, non_blocking=True), labels.to(self.device, non_blocking=True)
                if self.freeze_encoder and self.classifier:
                    features, _ = self.model(images)
                    outputs = self.classifier(features)
                else:
                    outputs = self.model(images)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        accuracy = 100 * correct / total if total > 0 else 0.0
        print(f"Final test accuracy: {accuracy:.2f}%")
        return accuracy
