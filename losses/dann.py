"""Domain-adversarial utilities for source-source DANN training."""
from torch import nn
from torch.autograd import Function


class GradientReversalFunction(Function):
    @staticmethod
    def forward(ctx, x, lambda_):
        ctx.lambda_ = float(lambda_)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg().mul(ctx.lambda_), None


class GradientReversalLayer(nn.Module):
    def __init__(self, lambda_=1.0):
        super().__init__()
        self.lambda_ = float(lambda_)

    def forward(self, x, lambda_=None):
        coeff = self.lambda_ if lambda_ is None else float(lambda_)
        return GradientReversalFunction.apply(x, coeff)


class DomainClassifier(nn.Module):
    def __init__(self, feature_dim, num_domains, dropout=0.25):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feature_dim, feature_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(feature_dim, num_domains),
        )

    def forward(self, features):
        return self.net(features)
