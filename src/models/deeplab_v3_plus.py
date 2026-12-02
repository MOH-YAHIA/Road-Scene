import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import ResNet50_Weights, resnet50


class ASPPConv(nn.Sequential):
    def __init__(self, in_channels, out_channels, dilation):
        super().__init__(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=dilation,
                dilation=dilation,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )


class ASPP(nn.Module):
    def __init__(
        self,
        in_channels=2048,
        out_channels=256,
        atrous_rates=(6, 12, 18),
    ):
        super().__init__()

        # Branch 1: 1x1 convolution.
        self.branch1 = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=1,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

        # Branches 2-4: dilated 3x3 convolutions.
        self.atrous_branches = nn.ModuleList(
            [ASPPConv(in_channels, out_channels, rate) for rate in atrous_rates]
        )

        # Branch 5: global image-level context.
        # No BatchNorm here, so batch size 1 works with 1x1 features.
        self.image_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=1,
                bias=False,
            ),
            #  nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

        # Concatenate 5 branches: 5 * 256 = 1280 channels.
        self.project = nn.Sequential(
            nn.Conv2d(
                out_channels * 5,
                out_channels,
                kernel_size=1,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
        )

    def forward(self, x):
        size = x.shape[-2:]

        features = [self.branch1(x)]

        for branch in self.atrous_branches:
            features.append(branch(x))

        pooled = self.image_pool(x)
        pooled = F.interpolate(
            pooled,
            size=size,
            mode="bilinear",
            align_corners=False,
        )
        features.append(pooled)

        x = torch.cat(features, dim=1)
        # B, 1280, H/16, W/16
        return self.project(x)  # B, 256, H/16, W/16


class Encoder(nn.Module):
    def __init__(self, n_freeze_layers):
        super().__init__()

        self.aspp = ASPP()

        resnet = resnet50(
            weights=ResNet50_Weights.DEFAULT,
            replace_stride_with_dilation=[False, False, True],
        )

        self.stem = nn.Sequential(
            resnet.conv1,
            resnet.bn1,
            resnet.relu,
        )
        self.pool = resnet.maxpool

        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4

        # Ordered list of modules that can be frozen.
        self.layers = [
            self.stem,
            self.layer1,
            self.layer2,
            self.layer3,
            self.layer4,
        ]

        for layer in self.layers[:n_freeze_layers]:
            for param in layer.parameters():
                param.requires_grad = False

    def forward(self, x):
        # Input: B, 3, H, W

        x = self.stem(x)  # B, 64, H/2, W/2
        x = self.pool(x)  # B, 64, H/4, W/4

        low_level = self.layer1(x)
        # B, 256, H/4, W/4

        x = self.layer2(low_level)
        # B, 512, H/8, W/8
        x = self.layer3(x)
        # B, 1024, H/16, W/16
        high_level = self.layer4(x)
        # B, 2048, H/16, W/16
        aspp_features = self.aspp(high_level)
        # B, 256, H/16, W/16

        # Resize to low-level resolution: H/4, W/4.
        aspp_features = F.interpolate(
            aspp_features,
            size=low_level.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        return low_level, aspp_features  # B, 256, H/4, W/4; B, 256, H/4, W/4


class Decoder(nn.Module):
    def __init__(self, num_classes):
        super().__init__()

        # Reduce low-level features from 256 to 48 channels.
        self.low_level_projection = nn.Sequential(
            nn.Conv2d(
                256,
                48,
                kernel_size=1,
                bias=False,
            ),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
        )

        # 256 ASPP channels + 48 low-level channels = 304.
        self.fusion = nn.Sequential(
            nn.Conv2d(
                304,
                256,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                256,
                256,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )

        self.classifier = nn.Conv2d(
            256,
            num_classes,
            kernel_size=1,
        )

    def forward(self, low_level, aspp_features, output_size):
        # low_level: B, 256, H/4, W/4
        # aspp_features: B, 256, H/4, W/4

        low_level = self.low_level_projection(low_level)
        # B, 48, H/4, W/4

        x = torch.cat([low_level, aspp_features], dim=1)
        # B, 48+256=304, H/4, W/4

        x = self.fusion(x)
        # B, 256, H/4, W/4

        # Restore original input resolution.
        x = F.interpolate(
            x,
            size=output_size,
            mode="bilinear",
            align_corners=False,
        )

        return self.classifier(x)


class DeepLabV3Plus(nn.Module):
    def __init__(self, num_classes, n_freeze_layers):
        super().__init__()

        self.encoder = Encoder(n_freeze_layers=n_freeze_layers)
        self.decoder = Decoder(num_classes=num_classes)

    def forward(self, x):
        output_size = x.shape[-2:]

        low_level, aspp_features = self.encoder(x)

        logits = self.decoder(
            low_level,  # B, 256, H/4, W/4
            aspp_features,  # B, 256, H/4, W/4
            output_size=output_size,
        )

        return logits  # B, num_classes, H, W
