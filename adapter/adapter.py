import torch
import torch.nn as nn


class vladCNN(nn.Module):
    def __init__(self, num_classes=10):
        super(vladCNN, self).__init__()

        # padding ben ik nog niet heel zeker van
        self.conv1 = nn.Conv2d(
            in_channels=3, out_channels=32, kernel_size=3, dilation=1, padding=1
        )
        self.conv2 = nn.Conv2d(
            in_channels=32, out_channels=32, kernel_size=3, dilation=2, padding=2
        )
        self.conv3 = nn.Conv2d(
            in_channels=32, out_channels=32, kernel_size=3, dilation=4, padding=4
        )
        self.conv4 = nn.Conv2d(
            in_channels=32, out_channels=32, kernel_size=3, dilation=8, padding=8
        )
        self.conv5 = nn.Conv2d(
            in_channels=32, out_channels=32, kernel_size=3, dilation=16, padding=16
        )
        self.conv6 = nn.Conv2d(
            in_channels=32, out_channels=32, kernel_size=3, dilation=32, padding=32
        )
        self.conv7 = nn.Conv2d(
            in_channels=32, out_channels=32, kernel_size=3, dilation=64, padding=64
        )
        self.conv8 = nn.Conv2d(
            in_channels=32, out_channels=32, kernel_size=3, dilation=128, padding=128
        )
        self.conv9 = nn.Conv2d(
            in_channels=32, out_channels=32, kernel_size=3, dilation=1, padding=1
        )
        self.pred = nn.Conv2d(
            in_channels=32, out_channels=3, kernel_size=1, dilation=1, padding=0
        )

        # geen idee wat die dirac doet, zou identiteit moeten zijn, maar je hebt ook eye_
        # misschien ook de bias nul maken
        nn.init.dirac_(self.conv1.weight)
        nn.init.dirac_(self.conv2.weight)
        nn.init.dirac_(self.conv3.weight)
        nn.init.dirac_(self.conv4.weight)
        nn.init.dirac_(self.conv5.weight)
        nn.init.dirac_(self.conv6.weight)
        nn.init.dirac_(self.conv7.weight)
        nn.init.dirac_(self.conv8.weight)
        nn.init.dirac_(self.conv9.weight)

        self.batch1 = nn.BatchNorm2d(32)
        self.batch2 = nn.BatchNorm2d(32)
        self.batch3 = nn.BatchNorm2d(32)
        self.batch4 = nn.BatchNorm2d(32)
        self.batch5 = nn.BatchNorm2d(32)
        self.batch6 = nn.BatchNorm2d(32)
        self.batch7 = nn.BatchNorm2d(32)
        self.batch8 = nn.BatchNorm2d(32)
        self.batch9 = nn.BatchNorm2d(32)

        self.w1_0, self.w1_1 = nn.Parameter(torch.tensor(1.0)), nn.Parameter(
            torch.tensor(0.0)
        )
        self.w2_0, self.w2_1 = nn.Parameter(torch.tensor(1.0)), nn.Parameter(
            torch.tensor(0.0)
        )
        self.w3_0, self.w3_1 = nn.Parameter(torch.tensor(1.0)), nn.Parameter(
            torch.tensor(0.0)
        )
        self.w4_0, self.w4_1 = nn.Parameter(torch.tensor(1.0)), nn.Parameter(
            torch.tensor(0.0)
        )
        self.w5_0, self.w5_1 = nn.Parameter(torch.tensor(1.0)), nn.Parameter(
            torch.tensor(0.0)
        )
        self.w6_0, self.w6_1 = nn.Parameter(torch.tensor(1.0)), nn.Parameter(
            torch.tensor(0.0)
        )
        self.w7_0, self.w7_1 = nn.Parameter(torch.tensor(1.0)), nn.Parameter(
            torch.tensor(0.0)
        )
        self.w8_0, self.w8_1 = nn.Parameter(torch.tensor(1.0)), nn.Parameter(
            torch.tensor(0.0)
        )
        self.w9_0, self.w9_1 = nn.Parameter(torch.tensor(1.0)), nn.Parameter(
            torch.tensor(0.0)
        )

        self.lrelu = nn.LeakyReLU(0.2)

    def forward(self, x):
        x = self.conv1(x)
        x = self.w1_0 * x + self.w1_1 * self.batch1(x)
        x = self.lrelu(x)

        x = self.conv2(x)
        x = self.w2_0 * x + self.w2_1 * self.batch2(x)
        x = self.lrelu(x)

        x = self.conv3(x)
        x = self.w3_0 * x + self.w3_1 * self.batch3(x)
        x = self.lrelu(x)

        x = self.conv4(x)
        x = self.w4_0 * x + self.w4_1 * self.batch4(x)
        x = self.lrelu(x)

        x = self.conv5(x)
        x = self.w5_0 * x + self.w5_1 * self.batch5(x)
        x = self.lrelu(x)

        x = self.conv6(x)
        x = self.w6_0 * x + self.w6_1 * self.batch6(x)
        x = self.lrelu(x)

        x = self.conv7(x)
        x = self.w7_0 * x + self.w7_1 * self.batch7(x)
        x = self.lrelu(x)

        x = self.conv8(x)
        x = self.w8_0 * x + self.w8_1 * self.batch8(x)
        x = self.lrelu(x)

        x = self.conv9(x)
        x = self.w9_0 * x + self.w9_1 * self.batch9(x)
        x = self.lrelu(x)

        x = self.pred(x)

        return x


class vladCNNHalf(nn.Module):
    def __init__(self, num_classes=10):
        super(vladCNNHalf, self).__init__()

        # padding ben ik nog niet heel zeker van
        self.conv1 = nn.Conv2d(
            in_channels=3, out_channels=32, kernel_size=3, dilation=1, padding=1
        )
        self.conv2 = nn.Conv2d(
            in_channels=32, out_channels=32, kernel_size=3, dilation=2, padding=2
        )
        self.conv3 = nn.Conv2d(
            in_channels=32, out_channels=32, kernel_size=3, dilation=4, padding=4
        )
        self.conv4 = nn.Conv2d(
            in_channels=32, out_channels=32, kernel_size=3, dilation=8, padding=8
        )
        self.pred = nn.Conv2d(
            in_channels=32, out_channels=3, kernel_size=1, dilation=1, padding=0
        )

        # geen idee wat die dirac doet, zou identiteit moeten zijn, maar je hebt ook eye_
        # misschien ook de bias nul maken
        nn.init.dirac_(self.conv1.weight)
        nn.init.dirac_(self.conv2.weight)
        nn.init.dirac_(self.conv3.weight)
        nn.init.dirac_(self.conv4.weight)
        nn.init.dirac_(self.conv5.weight)
        nn.init.dirac_(self.conv6.weight)
        nn.init.dirac_(self.conv7.weight)
        nn.init.dirac_(self.conv8.weight)
        nn.init.dirac_(self.conv9.weight)

        self.batch1 = nn.BatchNorm2d(32)
        self.batch2 = nn.BatchNorm2d(32)
        self.batch3 = nn.BatchNorm2d(32)
        self.batch4 = nn.BatchNorm2d(32)
        self.batch5 = nn.BatchNorm2d(32)
        self.batch6 = nn.BatchNorm2d(32)
        self.batch7 = nn.BatchNorm2d(32)
        self.batch8 = nn.BatchNorm2d(32)
        self.batch9 = nn.BatchNorm2d(32)

        self.w1_0, self.w1_1 = nn.Parameter(torch.tensor(1.0)), nn.Parameter(
            torch.tensor(0.0)
        )
        self.w2_0, self.w2_1 = nn.Parameter(torch.tensor(1.0)), nn.Parameter(
            torch.tensor(0.0)
        )
        self.w3_0, self.w3_1 = nn.Parameter(torch.tensor(1.0)), nn.Parameter(
            torch.tensor(0.0)
        )
        self.w4_0, self.w4_1 = nn.Parameter(torch.tensor(1.0)), nn.Parameter(
            torch.tensor(0.0)
        )
        self.w5_0, self.w5_1 = nn.Parameter(torch.tensor(1.0)), nn.Parameter(
            torch.tensor(0.0)
        )
        self.w6_0, self.w6_1 = nn.Parameter(torch.tensor(1.0)), nn.Parameter(
            torch.tensor(0.0)
        )
        self.w7_0, self.w7_1 = nn.Parameter(torch.tensor(1.0)), nn.Parameter(
            torch.tensor(0.0)
        )
        self.w8_0, self.w8_1 = nn.Parameter(torch.tensor(1.0)), nn.Parameter(
            torch.tensor(0.0)
        )
        self.w9_0, self.w9_1 = nn.Parameter(torch.tensor(1.0)), nn.Parameter(
            torch.tensor(0.0)
        )

        self.lrelu = nn.LeakyReLU(0.2)

    def forward(self, x):
        x = self.conv1(x)
        x = self.w1_0 * x + self.w1_1 * self.batch1(x)
        x = self.lrelu(x)

        x = self.conv2(x)
        x = self.w2_0 * x + self.w2_1 * self.batch2(x)
        x = self.lrelu(x)

        x = self.conv3(x)
        x = self.w3_0 * x + self.w3_1 * self.batch3(x)
        x = self.lrelu(x)

        x = self.conv4(x)
        x = self.w4_0 * x + self.w4_1 * self.batch4(x)
        x = self.lrelu(x)

        x = self.pred(x)

        return x


class vladCNNHalfResidual(nn.Module):
    def __init__(self):
        super(vladCNNHalfResidual, self).__init__()

        self.conv1 = nn.Conv2d(3, 32, 3, padding=1, dilation=1)
        self.conv2 = nn.Conv2d(32, 32, 3, padding=2, dilation=2)
        self.conv3 = nn.Conv2d(32, 32, 3, padding=4, dilation=4)
        self.conv4 = nn.Conv2d(32, 32, 3, padding=8, dilation=8)
        self.pred = nn.Conv2d(32, 3, 1, padding=0)  # residual output

        # Dirac init for convs
        for conv in [self.conv1, self.conv2, self.conv3, self.conv4]:
            nn.init.dirac_(conv.weight)
            if conv.bias is not None:
                nn.init.zeros_(conv.bias)

        # BatchNorm layers
        self.bn1 = nn.BatchNorm2d(32)
        self.bn2 = nn.BatchNorm2d(32)
        self.bn3 = nn.BatchNorm2d(32)
        self.bn4 = nn.BatchNorm2d(32)

        # Residual scaling parameters
        self.w1_0, self.w1_1 = nn.Parameter(torch.tensor(1.0)), nn.Parameter(
            torch.tensor(0.0)
        )
        self.w2_0, self.w2_1 = nn.Parameter(torch.tensor(1.0)), nn.Parameter(
            torch.tensor(0.0)
        )
        self.w3_0, self.w3_1 = nn.Parameter(torch.tensor(1.0)), nn.Parameter(
            torch.tensor(0.0)
        )
        self.w4_0, self.w4_1 = nn.Parameter(torch.tensor(1.0)), nn.Parameter(
            torch.tensor(0.0)
        )

        self.lrelu = nn.LeakyReLU(0.2)

    def forward(self, x):
        identity = x  # save input

        x = self.conv1(x)
        x = self.w1_0 * x + self.w1_1 * self.bn1(x)
        x = self.lrelu(x)

        x = self.conv2(x)
        x = self.w2_0 * x + self.w2_1 * self.bn2(x)
        x = self.lrelu(x)

        x = self.conv3(x)
        x = self.w3_0 * x + self.w3_1 * self.bn3(x)
        x = self.lrelu(x)

        x = self.conv4(x)
        x = self.w4_0 * x + self.w4_1 * self.bn4(x)
        x = self.lrelu(x)

        residual = self.pred(x)

        # Residual connection: output = input + predicted change
        output = identity + residual
        output = torch.clamp(output, 0, 1)  # ensure valid image range
        return output


class PixelWiseCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.net = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(32, 32, kernel_size=1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(32, 32, kernel_size=1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(32, 3, kernel_size=1),
        )

    def forward(self, x):
        return self.net(x)


class PixelWiseCNNRes(nn.Module):
    def __init__(self):
        super().__init__()

        hidden_channels = 32 
    
        self.net = nn.Sequential(
            nn.Conv2d(3, hidden_channels, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(hidden_channels, 3, kernel_size=3, padding=1),
        )

    def forward(self, x):
        residual = self.net(x)
        return x + residual
