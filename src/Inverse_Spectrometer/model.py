import torch
import torch.nn as nn

class RegressionModel(nn.Module):
    def __init__(self, input_shape, output_shape=3):
        super().__init__()
        cin = input_shape[0]

        def block(cin, cout):
            return nn.Sequential(
                nn.Conv2d(cin, cout, kernel_size=3, stride=1, padding=1),
                nn.BatchNorm2d(cout),
                nn.ReLU(),
                nn.MaxPool2d(kernel_size=2, stride=2),
            )

        self.CNN = nn.Sequential(
            block(cin, 16),
            block(16, 32),
            block(32, 64),
            nn.AdaptiveAvgPool2d((8, 8)),
            nn.Flatten(),
        )

        with torch.no_grad():
            n_flat = self.CNN(torch.zeros(1, *input_shape)).shape[1]

        self.Classifier = nn.Sequential(
            nn.Linear(n_flat, 128),
            nn.ReLU(),
            nn.Linear(128, output_shape),
        )

    def forward(self, x):
        return self.Classifier(self.CNN(x))

class FeaturesExtractor(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        cin = input_shape[0]

        def block(cin, cout):
            return nn.Sequential(
                nn.Conv2d(cin, cout, kernel_size=3, stride=1, padding=1),
                nn.BatchNorm2d(cout),
                nn.ReLU(),
                nn.MaxPool2d(kernel_size=2, stride=2),
            )

        self.CNN = nn.Sequential(
            block(cin, 16),
            block(16, 32),
            block(32, 64),
            nn.AdaptiveAvgPool2d((8, 8)),
            nn.Flatten(),
        )
    def forward(self, X):
        return self.CNN(X)

class Regressor(nn.Module):
    def __init__(self, input_shape, output_shape=3):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_shape, 128),
            nn.ReLU(),
            nn.Linear(128, output_shape),
        )

    def forward(self, X):
        return self.network(X)

class Discriminator(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_shape, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )

    def forward(self, X):
        return torch.sigmoid(self.network(X))

class DomainAdaptationModel(nn.Module):
    def __init__(self, input_shape, output_dim):
        super().__init__()
        self.features_extractor = FeaturesExtractor(input_shape)
        with torch.no_grad():
            n_flat = self.features_extractor(torch.zeros(1, *input_shape)).shape[1]
        self.regressor = Regressor(n_flat, output_dim)
        self.discriminator = Discriminator(n_flat)

    def forward(self, X):
        features = self.features_extractor(X)
        xyz = self.regressor(features)
        label = self.discriminator(features)
        return xyz, label
