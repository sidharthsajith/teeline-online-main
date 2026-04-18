import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms

IMG_SIZE = 84

if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")

# class_0..class_19 maps numerically to these 20 words (alphabetical = same order con.py used)
WORD_CLASSES = [
    "am", "are", "food", "hand", "happy", "help", "hi", "i", "is", "my",
    "name", "need", "our", "talk", "thank", "this", "want", "water", "we", "you",
]
IDX_TO_WORD = {i: w for i, w in enumerate(WORD_CLASSES)}

val_transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
])


class ResidualBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, dropout: float = 0.1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride, 1, bias=False)
        self.bn1   = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, 1, 1, bias=False)
        self.bn2   = nn.BatchNorm2d(out_ch)
        self.drop  = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.skip  = (
            nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
            if stride != 1 or in_ch != out_ch
            else nn.Sequential()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.drop(out)
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.skip(x))


class EmbeddingNet(nn.Module):
    """ResNet-12 style encoder.  (B, 1, 84, 84) -> (B, emb_dim)"""

    def __init__(self, in_ch: int = 1, base: int = 64, emb_dim: int = 512, dropout: float = 0.1):
        super().__init__()
        self._in_planes = base
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, base, 3, 1, 1, bias=False),
            nn.BatchNorm2d(base),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout),
        )
        self.layer1 = self._make_layer(base,   1, stride=1, dropout=dropout)
        self.layer2 = self._make_layer(base*2, 1, stride=2, dropout=dropout)
        self.layer3 = self._make_layer(base*4, 1, stride=2, dropout=dropout)
        self.layer4 = self._make_layer(base*8, 1, stride=2, dropout=dropout)
        self.pool   = nn.AdaptiveAvgPool2d(1)
        self.fc     = nn.Linear(base * 8, emb_dim)
        self._init_weights()

    def _make_layer(self, planes: int, n_blocks: int, stride: int, dropout: float) -> nn.Sequential:
        layers = [ResidualBlock(self._in_planes, planes, stride, dropout)]
        self._in_planes = planes
        for _ in range(n_blocks - 1):
            layers.append(ResidualBlock(planes, planes, 1, dropout))
        return nn.Sequential(*layers)

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.pool(x).flatten(1)
        return self.fc(x)
