import torch
import torch.nn as nn
import torch.nn.functional as F

class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)

        self.downsample = None
        if stride != 1 or in_planes != planes * self.expansion:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_planes, planes * self.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * self.expansion),
            )

    def forward(self, x):
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            x = self.downsample(x)

        out += x
        out = self.relu(out)
        return out


class ResNetCIFAR(nn.Module):
    def __init__(self, block, num_blocks, num_classes=10):
        super(ResNetCIFAR, self).__init__()
        self.in_planes = 16

        # For CIFAR: initial conv 3x3, no maxpool
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        self.relu = nn.ReLU(inplace=True)

        # Stages (feature map sizes 32x32 -> 16x16 -> 8x8)
        self.layer1 = self._make_layer(block, 16, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 32, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 64, num_blocks[2], stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(64 * block.expansion, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(block(self.in_planes, planes, s))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)

        out = self.avgpool(out)
        out = torch.flatten(out, 1)
        out = self.fc(out)
        return out


# Convenience factory for ResNet32 (depth = 6n + 2 -> n=5 for 32)
def resnet32(num_classes=10):
    return ResNetCIFAR(BasicBlock, [5, 5, 5], num_classes=num_classes)


# Compatible Encoder/Model classes matching original repo API
class Encoder(nn.Module):
    """ResNet-32 encoder without the final classification layer."""
    def __init__(self, pretrained=False):
        super(Encoder, self).__init__()
        self.model = resnet32()
        # remove final fc so encoder returns feature vector
        self.model.fc = nn.Identity()

    def forward(self, x):
        return self.model(x)


class ProjectionHead(nn.Module):
    """Projection head for SimCLR."""
    def __init__(self, input_dim=64, hidden_dim=512, output_dim=128):
        super(ProjectionHead, self).__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, x):
        return self.layers(x)


class SimCLRModel(nn.Module):
    """Full SimCLR model: Encoder + Projection Head."""
    def __init__(self, projection_dim=128, hidden_dim=512, pretrained=False):
        super(SimCLRModel, self).__init__()
        self.encoder = Encoder(pretrained=pretrained)
        self.projection_head = ProjectionHead(64, hidden_dim, projection_dim)

    def forward(self, x):
        h = self.encoder(x)
        z = self.projection_head(h)
        return h, z


class ClassifierHead(nn.Module):
    """Classifier head for supervised learning."""
    def __init__(self, input_dim=64, num_classes=10):
        super(ClassifierHead, self).__init__()
        self.linear = nn.Linear(input_dim, num_classes)

    def forward(self, x):
        return self.linear(x)


class ClassifierModel(nn.Module):
    """Full classifier model: Encoder + Classifier Head."""
    def __init__(self, num_classes=10, pretrained=False):
        super(ClassifierModel, self).__init__()
        self.encoder = Encoder(pretrained=pretrained)
        self.classifier_head = ClassifierHead(64, num_classes)

    def forward(self, x):
        h = self.encoder(x)
        out = self.classifier_head(h)
        return out


class LinearClassifier(nn.Module):
    """Linear classifier for evaluation (no encoder)."""
    def __init__(self, input_dim=64, num_classes=10):
        super(LinearClassifier, self).__init__()
        self.linear = nn.Linear(input_dim, num_classes)

    def forward(self, x):
        return self.linear(x)
