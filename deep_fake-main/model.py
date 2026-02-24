import torch.nn as nn
import torchvision.models as models

class CNN(nn.Module):
    def __init__(self, pretrained=True):
        super(CNN, self).__init__()
        self.model = models.resnet18(pretrained=pretrained)
        num_ftrs = self.model.fc.in_features
        self.model.fc = nn.Linear(num_ftrs, 2)

    def forward(self, x):
        return self.model(x)
