import torch
import torch.nn as nn

class NTXentLoss(nn.Module):
    """NT-Xent loss for SimCLR."""
    def __init__(self, temperature=0.5):
        super(NTXentLoss, self).__init__()
        self.temperature = temperature

    def forward(self, z_i, z_j):
        batch_size = z_i.shape[0]
        z = torch.cat([z_i, z_j], dim=0)
        z = nn.functional.normalize(z, dim=1)

        # Compute similarity matrix
        sim = torch.mm(z, z.t()) / self.temperature

        # Mask out self-similarities
        mask = torch.eye(2 * batch_size, dtype=torch.bool, device=z.device)
        sim = sim.masked_fill(mask, float('-inf'))

        # Labels: positives for first half are in second half, and vice versa
        labels = torch.cat([torch.arange(batch_size, 2 * batch_size), torch.arange(batch_size)], dim=0).to(z.device)

        # Compute cross-entropy loss
        loss = nn.functional.cross_entropy(sim, labels)
        return loss

class CrossEntropyLoss(nn.Module):
    """Standard cross-entropy loss."""
    def __init__(self):
        super(CrossEntropyLoss, self).__init__()
        self.loss = nn.CrossEntropyLoss()

    def forward(self, outputs, targets):
        return self.loss(outputs, targets)
