import torch
import torch.nn as nn
from torch.nn import functional as F

# Basic convolutional block
class Conv(nn.Module):
    def __init__(self, C_in, C_out):
        super(Conv, self).__init__()
        self.layer = nn.Sequential(

            nn.Conv2d(C_in, C_out, 3, 1, 1),
            nn.BatchNorm2d(C_out),
            # Prevent overfitting
            nn.Dropout(0.3),
            nn.ReLU(),

            nn.Conv2d(C_out, C_out, 3, 1, 1),
            nn.BatchNorm2d(C_out),
            # Prevent overfitting
            nn.Dropout(0.4),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.layer(x)


# Downsampling module
class DownSampling(nn.Module):
    def __init__(self, C):
        super(DownSampling, self).__init__()
        self.Down = nn.Sequential(
            # 2x downsampling via convolution, channels unchanged
            nn.Conv2d(C, C, 3, 2, 1),
            nn.BatchNorm2d(C),
            nn.ReLU()
        )

    def forward(self, x):
        return self.Down(x)

# Upsampling module
class UpSampling(nn.Module):

    def __init__(self, C):
        super(UpSampling, self).__init__()
        # 2x spatial upsampling, halve channels
        self.Up = nn.Conv2d(C, C // 2, 1, 1)

    def forward(self, x, r):
        # Bilinear interpolation for upsampling
        up = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=True)
        x = self.Up(up)
        # Concatenate upsampled features with skip connection features
        return torch.cat((x, r), 1)

class CardioMassNet(nn.Module):

    def __init__(self):
        super(CardioMassNet, self).__init__()

        # 4 downsampling stages
        self.C1 = Conv(3, 32)
        self.D1 = DownSampling(32)
        self.global_max_pool1 = nn.AdaptiveMaxPool2d((1, 1))

        self.C2 = Conv(32, 64)
        self.D2 = DownSampling(64)
        self.global_max_pool2 = nn.AdaptiveMaxPool2d((1, 1))

        self.C3 = Conv(64, 128)
        self.D3 = DownSampling(128)
        self.global_max_pool3 = nn.AdaptiveMaxPool2d((1, 1))


        self.C4 = Conv(128, 256)
        self.D4 = DownSampling(256)
        self.global_max_pool4 = nn.AdaptiveMaxPool2d((1, 1))

        self.C5 = Conv(256, 512)
        self.global_max_pool5 = nn.AdaptiveMaxPool2d((1, 1))

        # 4 upsampling stages
        self.U1 = UpSampling(512)
        self.C6 = Conv(512, 256)
        self.global_max_pool6 = nn.AdaptiveMaxPool2d((1, 1))

        self.U2 = UpSampling(256)
        self.C7 = Conv(256, 128)
        self.global_max_pool7 = nn.AdaptiveMaxPool2d((1, 1))

        self.U3 = UpSampling(128)
        self.C8 = Conv(128, 64)
        self.global_max_pool8 = nn.AdaptiveMaxPool2d((1, 1))

        self.U4 = UpSampling(64)
        self.C9 = Conv(64, 32)
        self.global_max_pool9 = nn.AdaptiveMaxPool2d((1, 1))

        self.dropout = nn.Dropout(0.3)

        self.dense_layer = nn.Sequential(
            nn.Linear(1472, 512),
            nn.LeakyReLU(),
            nn.Linear(512, 2)
        )

        self.Th = torch.nn.Sigmoid()
        self.pred = torch.nn.Conv2d(32, 1, 1, 1)

    def forward(self, x):
        # Encoder / downsampling path
        R1 = self.C1(x)
        global_features1 = self.global_max_pool1(R1).view(-1, 32)

        R2 = self.C2(self.D1(R1))
        global_features2 = self.global_max_pool2(R2).view(-1, 64)

        R3 = self.C3(self.D2(R2))
        global_features3 = self.global_max_pool3(R3).view(-1, 128)

        R4 = self.C4(self.D3(R3))
        global_features4 = self.global_max_pool4(R4).view(-1, 256)

        Y1 = self.C5(self.D4(R4))
        global_features5 = self.global_max_pool5(Y1).view(-1, 512)

        # Decoder / upsampling path
        # Concatenate with skip connections during upsampling
        O1 = self.C6(self.U1(Y1, R4))
        global_features6 = self.global_max_pool6(O1).view(-1, 256)

        O2 = self.C7(self.U2(O1, R3))
        global_features7 = self.global_max_pool7(O2).view(-1, 128)

        O3 = self.C8(self.U3(O2, R2))
        global_features8 = self.global_max_pool8(O3).view(-1, 64)

        O4 = self.C9(self.U4(O3, R1))
        global_features9 = self.global_max_pool9(O4).view(-1, 32)

        # Concatenate multi-scale global features from different depths
        concatenated_global_features = torch.cat(
            ( global_features1,global_features2, global_features3,
             global_features4,global_features5, global_features6,
             global_features7, global_features8,global_features9
             ), dim=1)

        concatenated_features = self.dropout(concatenated_global_features)

        # Classification via dense layers
        output = self.dense_layer(concatenated_features)

        return self.Th(self.pred(O4)), output

if __name__ == '__main__':
    net = CardioMassNet()
