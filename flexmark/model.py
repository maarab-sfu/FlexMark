
import torch
import torch.nn as nn
from torch.nn.utils import spectral_norm
import torch.nn.functional as F



def snconv2d(in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1, bias=True):
    return spectral_norm(nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=kernel_size,
                                   stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias))
    
def sntconv2d(in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1, bias=True):
    return spectral_norm(nn.ConvTranspose2d(in_channels=in_channels, out_channels=out_channels, kernel_size=kernel_size,
                                   stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias))


def snlinear(in_features, out_features):
    return spectral_norm(nn.Linear(in_features=in_features, out_features=out_features))


def sn_embedding(num_embeddings, embedding_dim):
    return spectral_norm(nn.Embedding(num_embeddings=num_embeddings, embedding_dim=embedding_dim))


class Self_Attn(nn.Module):
    """ Self attention Layer"""

    def __init__(self, in_channels):
        super(Self_Attn, self).__init__()
        self.in_channels = in_channels
        self.snconv1x1_theta = snconv2d(in_channels=in_channels, out_channels=in_channels//8, kernel_size=1, stride=1, padding=0)
        self.snconv1x1_phi = snconv2d(in_channels=in_channels, out_channels=in_channels//8, kernel_size=1, stride=1, padding=0)
        self.snconv1x1_g = snconv2d(in_channels=in_channels, out_channels=in_channels//2, kernel_size=1, stride=1, padding=0)
        self.snconv1x1_attn = snconv2d(in_channels=in_channels//2, out_channels=in_channels, kernel_size=1, stride=1, padding=0)
        self.maxpool = nn.MaxPool2d(2, stride=2, padding=0)
        self.softmax  = nn.Softmax(dim=-1)
        self.sigma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        """
            inputs :
                x : input feature maps(B X C X W X H)
            returns :
                out : self attention value + input feature 
                attention: B X N X N (N is Width*Height)
        """
        _, ch, h, w = x.size()
        # Theta path
        theta = self.snconv1x1_theta(x)
        theta = theta.view(-1, ch//8, h*w)
        # Phi path
        phi = self.snconv1x1_phi(x)
        phi = self.maxpool(phi)
        phi = phi.view(-1, ch//8, h*w//4)
        # Attn map
        attn = torch.bmm(theta.permute(0, 2, 1), phi)
        attn = self.softmax(attn)
        # g path
        g = self.snconv1x1_g(x)
        g = self.maxpool(g)
        g = g.view(-1, ch//2, h*w//4)
        # Attn_g
        attn_g = torch.bmm(g, attn.permute(0, 2, 1))
        attn_g = attn_g.view(-1, ch//2, h, w)
        attn_g = self.snconv1x1_attn(attn_g)
        # Out
        out = x + self.sigma*attn_g
        return out


class ConditionalBatchNorm2d(nn.Module):
    # https://github.com/pytorch/pytorch/issues/8985#issuecomment-405080775
    def __init__(self, num_features, num_classes):
        super().__init__()
        self.num_features = num_features
        self.bn = nn.BatchNorm2d(num_features, momentum=0.001, affine=False)
        self.embed = nn.Embedding(num_classes, num_features * 2)
        # self.embed.weight.data[:, :num_features].normal_(1, 0.02)  # Initialise scale at N(1, 0.02)
        self.embed.weight.data[:, :num_features].fill_(1.)  # Initialize scale to 1
        self.embed.weight.data[:, num_features:].zero_()  # Initialize bias at 0

    def forward(self, x, y):
        out = self.bn(x)
        gamma, beta = self.embed(y).chunk(2, 1)
        out = gamma.view(-1, self.num_features, 1, 1) * out + beta.view(-1, self.num_features, 1, 1)
        return out


class GenBlock(nn.Module):
    def __init__(self, in_channels, out_channels, spectral_norm_flag = False):
        super(GenBlock, self).__init__()
        self.cond_bn1 = nn.BatchNorm2d(in_channels)
        self.relu = nn.ReLU(inplace=True)
        if spectral_norm_flag:
            self.snconv2d1 = snconv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=3, stride=1, padding=1)
            self.cond_bn2 = nn.BatchNorm2d(out_channels)
            self.snconv2d2 = snconv2d(in_channels=out_channels, out_channels=out_channels, kernel_size=3, stride=1, padding=1)
            self.snconv2d0 = snconv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=1, stride=1, padding=0)
        else:
            self.snconv2d1 = nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=3, stride=1, padding=1)
            self.cond_bn2 = nn.BatchNorm2d(out_channels)
            self.snconv2d2 = nn.Conv2d(in_channels=out_channels, out_channels=out_channels, kernel_size=3, stride=1, padding=1)
            self.snconv2d0 = nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        x0 = x
        x = self.cond_bn1(x)
        x = self.relu(x)
        x = F.interpolate(x, scale_factor=2, mode='nearest') # upsample
        x = self.snconv2d1(x)
        x = self.cond_bn2(x)
        x = self.relu(x)
        x = self.snconv2d2(x)
        x0 = F.interpolate(x0, scale_factor=2, mode='nearest') # upsample
        x0 = self.snconv2d0(x0)

        out = x + x0
        return out

class DoubleConv(nn.Module):
    """(convolution => [BN] => ReLU) * 2"""
    def __init__(self, in_channels, out_channels, mid_channels=None):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        self.double_conv = nn.Sequential(
            # spectral_norm(nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False)),
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            # spectral_norm(nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False)),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)


class Down(nn.Module):
    """Downscaling with maxpool then double conv"""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels)
        )

    def forward(self, x):
        return self.maxpool_conv(x)

def spatial_repeat(x, data):
    """
    This function takes a 5d tensor (with the same shape and dimension order
    as the input to Conv3d) and a 2d data tensor. For each element in the
    batch, the data vector is replicated spatially/temporally and concatenated
    to the channel dimension.
    Input: (N, C_{in}, H, W), (N, D)
    Output: (N, C_{in} + D, H, W)
    """
    N, D = data.size()
    N, _, H, W = x.size()
    x = torch.cat([
        x,
        data.view(N, D, 1, 1).expand(N, D, H, W)
    ], dim=1)
    return x

class Generator2(nn.Module):
    '''Generator for the watermarking of the image. secret message is an 'n x D' vector, and the image is of shape "n x 3 x img_size x img_size"'''

    def __init__(self, in_channel, g_conv_dim, alpha=0.01, deepmark_level = 1):
        super(Generator2, self).__init__()

        self.in_channel = in_channel
        self.g_conv_dim = g_conv_dim
        self.alpha = alpha
        self.deepmark_level = deepmark_level

        self.inc = DoubleConv(self.in_channel, self.g_conv_dim)
        self.down1 = Down(self.g_conv_dim, self.g_conv_dim * 2)
        self.self_attn1 = Self_Attn(g_conv_dim*2)
        self.down2 = Down(self.g_conv_dim * 2, self.g_conv_dim * 4)


        self.block1 = GenBlock(g_conv_dim*4, g_conv_dim*4)
        self.block2 = GenBlock(g_conv_dim*(4+2), g_conv_dim*2)

        self.block_s = nn.Conv2d(in_channels=3, out_channels=g_conv_dim*2, kernel_size=3, stride=1, padding=1)
        self.snconv2d1 = nn.Conv2d(in_channels=g_conv_dim*2, out_channels=3, kernel_size=3, stride=1, padding=1)

        self.bn = nn.BatchNorm2d(g_conv_dim*2, eps=1e-5, momentum=0.0001, affine=True)
        self.relu = nn.ReLU(inplace=True)
        
        self.tanh = nn.Tanh()

        # Weight init
        # self.apply(init_weights)

    def forward(self, img, secret):
        # img: n x 3 x H x W | secret: n x 3 x H x W

        x0 = self.inc(img) # n x g_conv_dim x H x W
        x1 = self.down1(x0) # n x (g_conv_dim*2) x H/2 x W/2
        x1 = self.self_attn1(x1) # n x (g_conv_dim*2) x H/2 x W/2
        x2 = self.down2(x1) # n x (g_conv_dim*4) x H/4 x W/4
        
        x3 = self.block1(x2) # n x (g_conv_dim*4) x H/2 x W/2
        x33 = torch.cat([x1,x3], dim=1)
        x4 = self.block2(x33) # n x (g_conv_dim*2) x H x W
        x4 = self.bn(x4)                
        x4 = self.relu(x4)

        if self.deepmark_level == 1:
            secret = secret * 2.0 - 1.0
        secret = self.block_s(secret)
        x4 = x4 + self.alpha * secret

        x4 = self.snconv2d1(x4)         # n x 3 x 128 x 128
        out = self.tanh(x4)              # n x 3 x 128 x 128
        return out


class Generator1(nn.Module):
    """Generator."""
    def __init__(self, in_channel, g_conv_dim, alpha=0.01, deepmark_level = 1):
        super(Generator1, self).__init__()

        self.in_channel = in_channel
        self.g_conv_dim = g_conv_dim
        self.alpha = alpha
        self.deepmark_level = deepmark_level

        self.inc = DoubleConv(self.in_channel, self.g_conv_dim)
        self.down1 = Down(self.g_conv_dim, self.g_conv_dim * 2)
        self.down2 = Down(self.g_conv_dim * 2, self.g_conv_dim * 4)
        self.down3 = Down(self.g_conv_dim * 4, self.g_conv_dim * 8)
        self.self_attn1 = Self_Attn(g_conv_dim*8)
        self.down4 = Down(self.g_conv_dim * 8, self.g_conv_dim * 16)
        self.down5 = Down(self.g_conv_dim * 16, self.g_conv_dim * 16)

        self.block1 = GenBlock(g_conv_dim*16, g_conv_dim*16)
        self.block2 = GenBlock(g_conv_dim*(16+16), g_conv_dim*8)
        self.block3 = GenBlock(g_conv_dim*(8+8), g_conv_dim*4)
        self.self_attn2 = Self_Attn(g_conv_dim*4)
        self.block4 = GenBlock(g_conv_dim*(4+4), g_conv_dim*2)
        self.block5 = GenBlock(g_conv_dim*(2+2), g_conv_dim)

        self.block_s = nn.Conv2d(in_channels=3, out_channels=g_conv_dim, kernel_size=3, stride=1, padding=1)
        self.snconv2d1 = nn.Conv2d(in_channels=g_conv_dim, out_channels=3, kernel_size=3, stride=1, padding=1)

        self.bn = nn.BatchNorm2d(g_conv_dim, eps=1e-5, momentum=0.0001, affine=True)
        self.relu = nn.ReLU(inplace=True)
        
        self.tanh = nn.Tanh()

        # Weight init
        # self.apply(init_weights)

    def forward(self, img, secret):
        # img: n x 3 x H x W | secret: n x 3 x H x W

        x0 = self.inc(img) # n x g_conv_dim x H x W
        x1 = self.down1(x0) # n x (g_conv_dim*2) x H/2 x W/2
        x2 = self.down2(x1) # n x (g_conv_dim*4) x H/4 x W/4
        x3 = self.down3(x2) # n x (g_conv_dim*8) x H/8 x W/8

        x3 = self.self_attn1(x3) # n x (g_conv_dim*8) x H/8 x W/8

        x4 = self.down4(x3) # n x (g_conv_dim*16) x H/16 x W/16
        x5 = self.down5(x4) # n x (g_conv_dim*16) x H/32 x W/32

        x6 = self.block1(x5) # n x (g_conv_dim*16) x H/16 x W/16
        x66 = torch.cat([x4,x6], dim=1)
        x7 = self.block2(x66) # n x (g_conv_dim*8) x H/8 x W/8
        x77 = torch.cat([x3,x7], dim=1)
        x8 = self.block3(x77) # n x (g_conv_dim*4) x H/4 x W/4

        x8 = self.self_attn2(x8)

        x88 = torch.cat([x2,x8], dim=1)
        x9 = self.block4(x88) # n x (g_conv_dim*2) x H/2 x W/2
        x99 = torch.cat([x1,x9], dim=1)
        x10 = self.block5(x99)    # n x g_conv_dim  x H x W
        x10 = self.bn(x10)                
        x10 = self.relu(x10)

        if self.deepmark_level == 1:
            secret = secret * 2.0 - 1.0
        secret = self.block_s(secret)
        x10 = x10 + self.alpha * secret

        x10 = self.snconv2d1(x10)         # n x 3 x 128 x 128
        out = self.tanh(x10)              # n x 3 x 128 x 128
        return out




class DiscOptBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(DiscOptBlock, self).__init__()
        self.snconv2d1 = snconv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=3, stride=1, padding=1)
        self.relu = nn.ReLU(inplace=True)
        self.snconv2d2 = snconv2d(in_channels=out_channels, out_channels=out_channels, kernel_size=3, stride=1, padding=1)
        self.downsample = nn.AvgPool2d(2)
        self.snconv2d0 = snconv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        x0 = x

        x = self.snconv2d1(x)
        x = self.relu(x)
        x = self.snconv2d2(x)
        x = self.downsample(x)

        x0 = self.downsample(x0)
        x0 = self.snconv2d0(x0)

        out = x + x0
        return out


class DiscBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(DiscBlock, self).__init__()
        self.relu = nn.ReLU(inplace=True)
        self.snconv2d1 = snconv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=3, stride=1, padding=1)
        self.snconv2d2 = snconv2d(in_channels=out_channels, out_channels=out_channels, kernel_size=3, stride=1, padding=1)
        self.downsample = nn.AvgPool2d(2)
        self.ch_mismatch = False
        if in_channels != out_channels:
            self.ch_mismatch = True
        self.snconv2d0 = snconv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=1, stride=1, padding=0)

    def forward(self, x, downsample=True):
        x0 = x

        x = self.relu(x)
        x = self.snconv2d1(x)
        x = self.relu(x)
        x = self.snconv2d2(x)
        if downsample:
            x = self.downsample(x)

        if downsample or self.ch_mismatch:
            x0 = self.snconv2d0(x0)
            if downsample:
                x0 = self.downsample(x0)

        out = x + x0
        return out


class Discriminator(nn.Module):
    """Discriminator."""

    def __init__(self, d_conv_dim):
        super(Discriminator, self).__init__()
        self.d_conv_dim = d_conv_dim
        self.opt_block1 = DiscOptBlock(3, d_conv_dim)
        self.block1 = DiscBlock(d_conv_dim, d_conv_dim*2)
        self.self_attn = Self_Attn(d_conv_dim*2)
        self.block2 = DiscBlock(d_conv_dim*2, d_conv_dim*4)
        self.block3 = DiscBlock(d_conv_dim*4, d_conv_dim*8)
        self.block4 = DiscBlock(d_conv_dim*8, d_conv_dim*16)
        self.block5 = DiscBlock(d_conv_dim*16, d_conv_dim*16)
        self.relu = nn.ReLU(inplace=True)
        self.snlinear1 = snlinear(in_features=d_conv_dim*16, out_features=1)
        self.sigmoid = nn.Sigmoid()
        # self.sn_embedding1 = sn_embedding(num_classes, d_conv_dim*16)

        # xavier_uniform_(self.sn_embedding1.weight)

    def forward(self, x):
        # n x 3 x 128 x 128
        h0 = self.opt_block1(x) # n x d_conv_dim   x 64 x 64
        h1 = self.block1(h0)    # n x d_conv_dim*2 x 32 x 32
        h1 = self.self_attn(h1) # n x d_conv_dim*2 x 32 x 32
        h2 = self.block2(h1)    # n x d_conv_dim*4 x 16 x 16
        h3 = self.block3(h2)    # n x d_conv_dim*8 x  8 x  8
        h4 = self.block4(h3)    # n x d_conv_dim*16 x 4 x  4
        h5 = self.block5(h4, downsample=False)  # n x d_conv_dim*16 x 4 x 4
        h5 = self.relu(h5)              # n x d_conv_dim*16 x 4 x 4
        h6 = torch.sum(h5, dim=[2,3])   # n x d_conv_dim*16
        output1 = torch.squeeze(self.snlinear1(h6)) # n
        output = self.sigmoid(output1)
        # Projection
        # h_labels = self.sn_embedding1(labels)   # n x d_conv_dim*16
        # proj = torch.mul(h6, h_labels)          # n x d_conv_dim*16
        # output2 = torch.sum(proj, dim=[1])      # n
        # Out
        # output = output1 + output2              # n
        return output

###############################
#           Decoder           #
###############################

class Decoder1(nn.Module):
    def __init__(self, input_size=2):
        super(Decoder1, self).__init__()

        # Define the layers of the CNN
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=16, kernel_size=3, stride=1, padding=1)
        self.relu1 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv3 = nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, stride=1, padding=1)
        self.relu3 = nn.ReLU()

        # Compute the sizes of the CNN layers based on the input size
        self.conv3_size = input_size  // 2 

        self.fc = nn.Linear(32 * self.conv3_size * self.conv3_size, 256)
        self.relu4 = nn.ReLU()
        self.output = nn.Linear(256, 8)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # Apply the CNN layers to the input image
        x = self.conv1(x)
        x = self.relu1(x)
        x = self.pool2(x)
        x = self.conv3(x)
        x = self.relu3(x)

        # Flatten the output of the CNN to be passed through the fully connected layers
        x = x.view(-1, 32 * self.conv3_size * self.conv3_size)
        x = self.fc(x)
        x = self.relu4(x)
        x = self.output(x)

        # Clamp the output to be between 0 and 255, and cast to uint8
        x = self.sigmoid(x)

        return x


class Decoder2(nn.Module):
    def __init__(self, in_channel, g_conv_dim, img_size = 64):
        super(Decoder2, self).__init__()
        
        self.in_channel = in_channel
        self.g_conv_dim = g_conv_dim
        self.img_size = img_size

        self.inc = DoubleConv(self.in_channel, self.g_conv_dim)
        self.down1 = Down(self.g_conv_dim, self.g_conv_dim * 2)
        self.self_attn1 = Self_Attn(g_conv_dim*2)
        self.down2 = Down(self.g_conv_dim * 2, self.g_conv_dim * 4)
        
        self.fc1 = nn.Linear((self.g_conv_dim * 4) * int(self.img_size//4) * int(self.img_size//4), 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 8)
        self.sigmoid = nn.Sigmoid()

        

    def forward(self, img):
        # img: n x 3 x H x W
        # _,_,H,W = img.shape
        # print(img.shape)
        x0 = self.inc(img) # n x g_conv_dim x H x W
        x1 = self.down1(x0) # n x (g_conv_dim*2) x H/2 x W/2
        x1 = self.self_attn1(x1) # n x (g_conv_dim*2) x H/2 x W/2
        x2 = self.down2(x1) # n x (g_conv_dim*4) x H/4 x W/4
        
        # print((self.g_conv_dim * 8) * int(self.img_size//8) * int(self.img_size//8))
        x4 = x2.reshape(-1,(self.g_conv_dim * 4) * int(self.img_size//4) * int(self.img_size//4)) # n x (g_conv_dim*8*H/8*W/8)
        # print(x4.shape)
        x5 = self.fc1(x4) # n x 120
        x6 = F.relu(self.fc2(x5)) # n x 84
        out = self.fc3(x6) # n x 8
        out = self.sigmoid(out)
          
        return out