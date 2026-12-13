import os

import numpy as np
import skimage
import torch
from torch.autograd import Variable
import torchvision.transforms.functional as F_t
from torchvision.transforms import ToPILImage, ToTensor
from PIL import Image, ImageEnhance
from random import randint, random
import torch.nn as nn
import cv2
import torch.nn.functional as F

_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def random_float(min, max):
    """
    Return a random number
    :param min:
    :param max:
    :return:
    """
    return np.random.rand() * (max - min) + min


def get_random_rectangle_inside(image, height_ratio_range, width_ratio_range):
    """
    Returns a random rectangle inside the image, where the size is random and is controlled by height_ratio_range and width_ratio_range.
    This is analogous to a random crop. For example, if height_ratio_range is (0.7, 0.9), then a random number in that range will be chosen
    (say it is 0.75 for illustration), and the image will be cropped such that the remaining height equals 0.75. In fact,
    a random 'starting' position rs will be chosen from (0, 0.25), and the crop will start at rs and end at rs + 0.75. This ensures
    that we crop from top/bottom with equal probability.
    The same logic applies to the width of the image, where width_ratio_range controls the width crop range.
    :param image: The image we want to crop
    :param height_ratio_range: The range of remaining height ratio
    :param width_ratio_range:  The range of remaining width ratio.
    :return: "Cropped" rectange with width and height drawn randomly height_ratio_range and width_ratio_range
    """
    image_height = image.shape[2]
    image_width = image.shape[3]

    remaining_height = int(np.rint(random_float(height_ratio_range[0], height_ratio_range[1]) * image_height))
    remaining_width = int(np.rint(random_float(width_ratio_range[0], width_ratio_range[0]) * image_width))

    if remaining_height == image_height:
        height_start = 0
    else:
        height_start = np.random.randint(0, image_height - remaining_height)

    if remaining_width == image_width:
        width_start = 0
    else:
        width_start = np.random.randint(0, image_width - remaining_width)

    return height_start, height_start+remaining_height, width_start, width_start+remaining_width

class Identity(nn.Module):
    def __init__(self):
        super(Identity, self).__init__()
    def forward(self, noised_and_cover):
        return noised_and_cover


class GaussianNoise(nn.Module):
    def __init__(self, Standard_deviation):
        super(GaussianNoise, self).__init__()
        self.Standard_deviation = Standard_deviation

    def forward(self, noised_and_cover):
        noised_image = noised_and_cover[0]
        batch_encoded_image = ((noised_image+1)/2).cpu().detach().numpy()
        batch_encoded_image = batch_encoded_image.transpose((0, 2, 3, 1))
        for idx in range(batch_encoded_image.shape[0]):
            encoded_image = batch_encoded_image[idx]
            noise_image = skimage.util.random_noise(encoded_image, mode= 'gaussian',clip = False, var = (self.Standard_deviation) ** 2 )
            noise_image = torch.from_numpy(noise_image.transpose((2, 0, 1))).type(torch.FloatTensor).to(_DEVICE)
            if (idx == 0):
                batch_noise_image = noise_image.unsqueeze(0)
            else:
                batch_noise_image = torch.cat((batch_noise_image, noise_image.unsqueeze(0)), 0)  # batch*H*W*C
        batch_noise_image = Variable(batch_noise_image, requires_grad=True).to(_DEVICE)  # batch*C*H*W
        noised_and_cover[0] = 2*batch_noise_image - 1
        return noised_and_cover


class SaltPepper(nn.Module):
    def __init__(self,Amount):
        super(SaltPepper, self).__init__()
        self.Amount = Amount

    def forward(self, noised_and_cover):
        noised_image = noised_and_cover[0]
        batch_encoded_image = noised_image.cpu().detach().numpy()
        batch_encoded_image = batch_encoded_image.transpose((0, 2, 3, 1))
        for idx in range(batch_encoded_image.shape[0]):
            encoded_image = batch_encoded_image[idx]
            noise_image = skimage.util.random_noise(encoded_image, mode='s&p', amount = self.Amount)
            noise_image = torch.from_numpy(noise_image.transpose((2, 0, 1))).type(torch.FloatTensor).to(_DEVICE)
            if (idx == 0):
                batch_noise_image = noise_image.unsqueeze(0)
            else:
                batch_noise_image = torch.cat((batch_noise_image, noise_image.unsqueeze(0)), 0)  # batch*H*W*C
        batch_noise_image = Variable(batch_noise_image, requires_grad=True).to(_DEVICE)  # batch*C*H*W
        noised_and_cover[0] = batch_noise_image
        return noised_and_cover

class GaussianBlur(nn.Module):
    def __init__(self, sigma):
        super(GaussianBlur, self).__init__()
        self.sigma = sigma

    def forward(self, noised_and_cover):
        noised_image = noised_and_cover[0]
        batch_encoded_image = ((noised_image+1)/2).cpu().detach().numpy() * 255
        batch_encoded_image = batch_encoded_image.transpose((0, 2, 3, 1))
        for idx in range(batch_encoded_image.shape[0]):
            encoded_image = batch_encoded_image[idx]
            noise_image = cv2.GaussianBlur(src = encoded_image,ksize = (0,0), sigmaX = self.sigma,sigmaY = self.sigma)
            noise_image = torch.from_numpy(noise_image.transpose((2, 0, 1))).type(torch.FloatTensor).to(_DEVICE)
            if (idx == 0):
                batch_noise_image = noise_image.unsqueeze(0)
            else:
                batch_noise_image = torch.cat((batch_noise_image, noise_image.unsqueeze(0)), 0)  # batch*H*W*C
        batch_noise_image = Variable(batch_noise_image, requires_grad=True).to(_DEVICE)  # batch*C*H*W
        noised_and_cover[0] = 2*batch_noise_image/255 - 1  # was (2*x - 1)/255, which shifted the range to [0, 2]
        return noised_and_cover

class MedianFilter(nn.Module):
    def __init__(self, kernel = 7):
        super(MedianFilter, self).__init__()
        self.kernel = kernel

    def forward(self, noised_and_cover):
        noised_image = noised_and_cover[0]
        batch_encoded_image = ((noised_image+1)/2).cpu().detach().numpy() * 255
        batch_encoded_image = batch_encoded_image.transpose((0, 2, 3, 1))
        for idx in range(batch_encoded_image.shape[0]):
            encoded_image = batch_encoded_image[idx]
            noise_image = cv2.medianBlur(encoded_image, self.kernel)
            noise_image = torch.from_numpy(noise_image.transpose((2, 0, 1))).type(torch.FloatTensor).to(_DEVICE)
            if (idx == 0):
                batch_noise_image = noise_image.unsqueeze(0)
            else:
                batch_noise_image = torch.cat((batch_noise_image, noise_image.unsqueeze(0)), 0)  # batch*H*W*C
        batch_noise_image = Variable(batch_noise_image, requires_grad=True).to(_DEVICE)  # batch*C*H*W
        noised_and_cover[0] = 2*batch_noise_image/255 - 1  # was (2*x - 1)/255, which shifted the range to [0, 2]
        return noised_and_cover

class AverageFilter(nn.Module):
    def __init__(self, kernel = 5):
        super(AverageFilter, self).__init__()
        self.kernel = kernel

    def forward(self, noised_and_cover):
        noised_image = noised_and_cover[0]
        batch_encoded_image = ((noised_image+1)/2).cpu().detach().numpy() * 255
        batch_encoded_image = batch_encoded_image.transpose((0, 2, 3, 1))
        for idx in range(batch_encoded_image.shape[0]):
            encoded_image = batch_encoded_image[idx]
            noise_image = cv2.blur(encoded_image, (self.kernel, self.kernel))
            noise_image = torch.from_numpy(noise_image.transpose((2, 0, 1))).type(torch.FloatTensor).to(_DEVICE)
            if (idx == 0):
                batch_noise_image = noise_image.unsqueeze(0)
            else:
                batch_noise_image = torch.cat((batch_noise_image, noise_image.unsqueeze(0)), 0)  # batch*H*W*C
        batch_noise_image = Variable(batch_noise_image, requires_grad=True).to(_DEVICE)  # batch*C*H*W
        noised_and_cover[0] = 2*batch_noise_image/255 - 1  # was (2*x - 1)/255, which shifted the range to [0, 2]
        return noised_and_cover




class DropOut(nn.Module):
    def __init__(self, prob):
        super(DropOut, self).__init__()
        self.prob = prob

    def forward(self, noised_and_cover):
        noised_image = noised_and_cover[0]
        cover_image = noised_and_cover[1]

        mask = np.random.choice([0.0, 1.0], noised_image.shape[2:], p=[1 - self.prob, self.prob])
        mask_tensor = torch.tensor(mask, device=noised_image.device, dtype=torch.float)
        mask_tensor = mask_tensor.expand_as(noised_image)
        noised_image = noised_image * mask_tensor + cover_image * (1 - mask_tensor)
        noised_and_cover[0] = noised_image
        return noised_and_cover




class Crop(nn.Module):
    """
    Randomly crops the image from top/bottom and left/right. The amount to crop is controlled by parameters
    heigth_ratio_range and width_ratio_range
    """
    def __init__(self, height_ratio_range, width_ratio_range):
        """
        :param height_ratio_range:
        :param width_ratio_range:
        """
        super(Crop, self).__init__()
        self.height_ratio_range = height_ratio_range
        self.width_ratio_range = width_ratio_range


    def forward(self, noised_and_cover):
        noised_image = noised_and_cover[0]
        # crop_rectangle is in form (from, to) where @from and @to are 2D points -- (height, width)
        crop_mask = torch.zeros_like(noised_image)
        h_start, h_end, w_start, w_end = get_random_rectangle_inside(noised_image, self.height_ratio_range, self.width_ratio_range)
        crop_mask[:, :, h_start:h_end, w_start:w_end] = 1
        noised_and_cover[0] = noised_image * crop_mask
        return noised_and_cover

class CropOut(nn.Module):
    """
    Combines the noised and cover images into a single image, as follows: Takes a crop of the noised image, and takes the rest from
    the cover image. The resulting image has the same size as the original and the noised images.
    """
    def __init__(self, height_ratio_range, width_ratio_range):
        super(CropOut, self).__init__()
        self.height_ratio_range = height_ratio_range
        self.width_ratio_range = width_ratio_range

    def forward(self, noised_and_cover):
        noised_image = noised_and_cover[0]

        cropout_mask = torch.zeros_like(noised_image)
        h_start, h_end, w_start, w_end = get_random_rectangle_inside(image=noised_image,
                                                                     height_ratio_range=self.height_ratio_range,
                                                                     width_ratio_range=self.width_ratio_range)
        cropout_mask[:, :, h_start:h_end, w_start:w_end] = 1

        # noised_and_cover[0] = noised_image * (1-cropout_mask) + cover_image * cropout_mask
        noised_and_cover[0] = noised_image * (1-cropout_mask) + 0 * cropout_mask
        return  noised_and_cover

class PixelElimination(nn.Module):
    def __init__(self, pixel_ratio):
        super(PixelElimination, self).__init__()
        self.pixel_ratio = pixel_ratio

    def forward(self, noised_and_cover):
        noised_image = noised_and_cover[0]
        _,_,H,W = noised_image.shape

        elimination_mask = torch.ones_like(noised_image)

        idx_H = np.random.randint(H, size=(int(self.pixel_ratio*H)))
        idx_W = np.random.randint(W, size=(int(self.pixel_ratio*W)))

        elimination_mask[:, :, :, idx_W] = 0
        elimination_mask[:, :, idx_H, :] = 0

        noised_and_cover[0] = noised_image * elimination_mask
        return noised_and_cover

class AdjustHue(nn.Module):
    def __init__(self, hue_factor):
        super(AdjustHue, self).__init__()
        self.hue_factor = hue_factor
    def forward(self, noised_and_cover):
        noised_image = noised_and_cover[0]
        noised_and_cover[0] = F_t.adjust_hue((noised_image + 1) / 2, self.hue_factor) * 2 - 1  # torchvision expects [0, 1]
        return  noised_and_cover

class AdjustSaturation(nn.Module):
    def __init__(self, sat_factor):
        super(AdjustSaturation, self).__init__()
        self.sat_factor = sat_factor
    def forward(self, noised_and_cover):
        noised_image = noised_and_cover[0]
        noised_and_cover[0] = F_t.adjust_saturation((noised_image + 1) / 2, self.sat_factor) * 2 - 1  # torchvision expects [0, 1]
        return  noised_and_cover

class AdjustBrightness(nn.Module):
    def __init__(self, bri_factor):
        super(AdjustBrightness, self).__init__()
        self.bri_factor = bri_factor
    
    def forward(self, noised_and_cover):
        noised_image = noised_and_cover[0]
        noised_image = (noised_image+1)/2
        batch_encoded_image = [ToPILImage()(x_) for x_ in noised_image]
        # batch_encoded_image = ((noised_image+1)/2).cpu().detach().numpy() * 255
        # batch_encoded_image = batch_encoded_image.transpose((0, 2, 3, 1))
        for idx in range(len(batch_encoded_image)):
            encoded_image = batch_encoded_image[idx]
            enhancer = ImageEnhance.Brightness(encoded_image)
            noise_image = enhancer.enhance(self.bri_factor)
            noise_image = ToTensor()(noise_image).type(torch.FloatTensor).to(_DEVICE)
            # noise_image = (noise_image*2-1).type(torch.FloatTensor).to(_DEVICE)
            # noise_image = cv2.blur(encoded_image, (self.kernel, self.kernel))
            # noise_image = torch.from_numpy(noise_image.transpose((2, 0, 1))).type(torch.FloatTensor).to(_DEVICE)
            if (idx == 0):
                batch_noise_image = noise_image.unsqueeze(0)
            else:
                batch_noise_image = torch.cat((batch_noise_image, noise_image.unsqueeze(0)), 0)  # batch*H*W*C
        batch_noise_image = Variable(batch_noise_image, requires_grad=True).to(_DEVICE)  # batch*C*H*W
        noised_and_cover[0] = (2*batch_noise_image - 1)
        return noised_and_cover

class AdjustContrast(nn.Module):
    def __init__(self, con_factor):
        super(AdjustContrast, self).__init__()
        self.con_factor = con_factor

    def forward(self, noised_and_cover):
        noised_image = noised_and_cover[0]
        noised_image = (noised_image+1)/2
        batch_encoded_image = [ToPILImage()(x_) for x_ in noised_image]
        # batch_encoded_image = ((noised_image+1)/2).cpu().detach().numpy() * 255
        # batch_encoded_image = batch_encoded_image.transpose((0, 2, 3, 1))
        for idx in range(len(batch_encoded_image)):
            encoded_image = batch_encoded_image[idx]
            enhancer = ImageEnhance.Contrast(encoded_image)
            noise_image = enhancer.enhance(self.con_factor)
            noise_image = ToTensor()(noise_image).type(torch.FloatTensor).to(_DEVICE)
            # noise_image = (noise_image*2-1).type(torch.FloatTensor).to(_DEVICE)
            # noise_image = cv2.blur(encoded_image, (self.kernel, self.kernel))
            # noise_image = torch.from_numpy(noise_image.transpose((2, 0, 1))).type(torch.FloatTensor).to(_DEVICE)
            if (idx == 0):
                batch_noise_image = noise_image.unsqueeze(0)
            else:
                batch_noise_image = torch.cat((batch_noise_image, noise_image.unsqueeze(0)), 0)  # batch*H*W*C
        batch_noise_image = Variable(batch_noise_image, requires_grad=True).to(_DEVICE)  # batch*C*H*W
        noised_and_cover[0] = (2*batch_noise_image - 1)
        return noised_and_cover

class AdjustColor(nn.Module):
    def __init__(self, col_factor):
        super(AdjustColor, self).__init__()
        self.col_factor = col_factor
    def forward(self, noised_and_cover):
        noised_image = noised_and_cover[0]
        noised_image = (noised_image+1)/2
        batch_encoded_image = [ToPILImage()(x_) for x_ in noised_image]
        # batch_encoded_image = ((noised_image+1)/2).cpu().detach().numpy() * 255
        # batch_encoded_image = batch_encoded_image.transpose((0, 2, 3, 1))
        for idx in range(len(batch_encoded_image)):
            encoded_image = batch_encoded_image[idx]
            enhancer = ImageEnhance.Color(encoded_image)
            noise_image = enhancer.enhance(self.col_factor)
            noise_image = ToTensor()(noise_image).type(torch.FloatTensor).to(_DEVICE)
            # noise_image = (noise_image*2-1).type(torch.FloatTensor).to(_DEVICE)
            # noise_image = cv2.blur(encoded_image, (self.kernel, self.kernel))
            # noise_image = torch.from_numpy(noise_image.transpose((2, 0, 1))).type(torch.FloatTensor).to(_DEVICE)
            if (idx == 0):
                batch_noise_image = noise_image.unsqueeze(0)
            else:
                batch_noise_image = torch.cat((batch_noise_image, noise_image.unsqueeze(0)), 0)  # batch*H*W*C
        batch_noise_image = Variable(batch_noise_image, requires_grad=True).to(_DEVICE)  # batch*C*H*W
        noised_and_cover[0] = (2*batch_noise_image - 1)
        return noised_and_cover

class AdjustSharpness(nn.Module):
    def __init__(self, sha_factor):
        super(AdjustSharpness, self).__init__()
        self.sha_factor = sha_factor
    def forward(self, noised_and_cover):
        noised_image = noised_and_cover[0]
        noised_image = (noised_image+1)/2
        batch_encoded_image = [ToPILImage()(x_) for x_ in noised_image]
        # batch_encoded_image = ((noised_image+1)/2).cpu().detach().numpy() * 255
        # batch_encoded_image = batch_encoded_image.transpose((0, 2, 3, 1))
        for idx in range(len(batch_encoded_image)):
            encoded_image = batch_encoded_image[idx]
            enhancer = ImageEnhance.Sharpness(encoded_image)
            noise_image = enhancer.enhance(self.sha_factor)
            noise_image = ToTensor()(noise_image).type(torch.FloatTensor).to(_DEVICE)
            # noise_image = (noise_image*2-1).type(torch.FloatTensor).to(_DEVICE)
            # noise_image = cv2.blur(encoded_image, (self.kernel, self.kernel))
            # noise_image = torch.from_numpy(noise_image.transpose((2, 0, 1))).type(torch.FloatTensor).to(_DEVICE)
            if (idx == 0):
                batch_noise_image = noise_image.unsqueeze(0)
            else:
                batch_noise_image = torch.cat((batch_noise_image, noise_image.unsqueeze(0)), 0)  # batch*H*W*C
        batch_noise_image = Variable(batch_noise_image, requires_grad=True).to(_DEVICE)  # batch*C*H*W
        noised_and_cover[0] = (2*batch_noise_image - 1)
        return noised_and_cover



def dct1(x):
    """
    Discrete Cosine Transform, Type I

    :param x: the input signal
    :return: the DCT-I of the signal over the last dimension
    """
    x_shape = x.shape
    x = x.view(-1, x_shape[-1])

    return torch.rfft(torch.cat([x, x.flip([1])[:, 1:-1]], dim=1), 1)[:, :, 0].view(*x_shape)


def idct1(X):
    """
    The inverse of DCT-I, which is just a scaled DCT-I

    Our definition if idct1 is such that idct1(dct1(x)) == x

    :param X: the input signal
    :return: the inverse DCT-I of the signal over the last dimension
    """
    n = X.shape[-1]
    return dct1(X) / (2 * (n - 1))


def dct(x, norm=None):
    """
    Discrete Cosine Transform, Type II (a.k.a. the DCT)

    For the meaning of the parameter `norm`, see:
    https://docs.scipy.org/doc/scipy-0.14.0/reference/generated/scipy.fftpack.dct.html

    :param x: the input signal
    :param norm: the normalization, None or 'ortho'
    :return: the DCT-II of the signal over the last dimension
    """
    x_shape = x.shape
    N = x_shape[-1]
    x = x.contiguous().view(-1, N)

    v = torch.cat([x[:, ::2], x[:, 1::2].flip([1])], dim=1)

    Vc = torch.view_as_real(torch.fft.fft(v, dim=1))

    k = - torch.arange(N, dtype=x.dtype, device=x.device)[None, :] * np.pi / (2 * N)
    W_r = torch.cos(k)
    W_i = torch.sin(k)

    V = Vc[:, :, 0] * W_r - Vc[:, :, 1] * W_i

    if norm == 'ortho':
        V[:, 0] /= np.sqrt(N) * 2
        V[:, 1:] /= np.sqrt(N / 2) * 2

    V = 2 * V.view(*x_shape)

    return V


def idct(X, norm=None):
    """
    The inverse to DCT-II, which is a scaled Discrete Cosine Transform, Type III

    Our definition of idct is that idct(dct(x)) == x

    For the meaning of the parameter `norm`, see:
    https://docs.scipy.org/doc/scipy-0.14.0/reference/generated/scipy.fftpack.dct.html

    :param X: the input signal
    :param norm: the normalization, None or 'ortho'
    :return: the inverse DCT-II of the signal over the last dimension
    """

    x_shape = X.shape
    N = x_shape[-1]

    X_v = X.contiguous().view(-1, x_shape[-1]) / 2

    if norm == 'ortho':
        X_v[:, 0] *= np.sqrt(N) * 2
        X_v[:, 1:] *= np.sqrt(N / 2) * 2

    k = torch.arange(x_shape[-1], dtype=X.dtype, device=X.device)[None, :] * np.pi / (2 * N)
    W_r = torch.cos(k)
    W_i = torch.sin(k)

    V_t_r = X_v
    V_t_i = torch.cat([X_v[:, :1] * 0, -X_v.flip([1])[:, :-1]], dim=1)

    V_r = V_t_r * W_r - V_t_i * W_i
    V_i = V_t_r * W_i + V_t_i * W_r

    V = torch.cat([V_r.unsqueeze(2), V_i.unsqueeze(2)], dim=2)

    v= torch.fft.irfft(torch.view_as_complex(V), n=V.shape[1], dim=1)
    x = v.new_zeros(v.shape)
    x[:, ::2] += v[:, :N - (N // 2)]
    x[:, 1::2] += v.flip([1])[:, :N // 2]

    return x.view(*x_shape)


def dct_2d(x, norm=None):
    """
    2-dimentional Discrete Cosine Transform, Type II (a.k.a. the DCT)

    For the meaning of the parameter `norm`, see:
    https://docs.scipy.org/doc/scipy-0.14.0/reference/generated/scipy.fftpack.dct.html

    :param x: the input signal
    :param norm: the normalization, None or 'ortho'
    :return: the DCT-II of the signal over the last 2 dimensions
    """
    X1 = dct(x, norm=norm)
    X2 = dct(X1.transpose(-1, -2), norm=norm)
    return X2.transpose(-1, -2)


def idct_2d(X, norm=None):
    """
    The inverse to 2D DCT-II, which is a scaled Discrete Cosine Transform, Type III

    Our definition of idct is that idct_2d(dct_2d(x)) == x

    For the meaning of the parameter `norm`, see:
    https://docs.scipy.org/doc/scipy-0.14.0/reference/generated/scipy.fftpack.dct.html

    :param X: the input signal
    :param norm: the normalization, None or 'ortho'
    :return: the DCT-II of the signal over the last 2 dimensions
    """
    x1 = idct(X, norm=norm)
    x2 = idct(x1.transpose(-1, -2), norm=norm)
    return x2.transpose(-1, -2)


def dct_3d(x, norm=None):
    """
    3-dimentional Discrete Cosine Transform, Type II (a.k.a. the DCT)

    For the meaning of the parameter `norm`, see:
    https://docs.scipy.org/doc/scipy-0.14.0/reference/generated/scipy.fftpack.dct.html

    :param x: the input signal
    :param norm: the normalization, None or 'ortho'
    :return: the DCT-II of the signal over the last 3 dimensions
    """
    X1 = dct(x, norm=norm)
    X2 = dct(X1.transpose(-1, -2), norm=norm)
    X3 = dct(X2.transpose(-1, -3), norm=norm)
    return X3.transpose(-1, -3).transpose(-1, -2)


def idct_3d(X, norm=None):
    """
    The inverse to 3D DCT-II, which is a scaled Discrete Cosine Transform, Type III

    Our definition of idct is that idct_3d(dct_3d(x)) == x

    For the meaning of the parameter `norm`, see:
    https://docs.scipy.org/doc/scipy-0.14.0/reference/generated/scipy.fftpack.dct.html

    :param X: the input signal
    :param norm: the normalization, None or 'ortho'
    :return: the DCT-II of the signal over the last 3 dimensions
    """
    x1 = idct(X, norm=norm)
    x2 = idct(x1.transpose(-1, -2), norm=norm)
    x3 = idct(x2.transpose(-1, -3), norm=norm)
    return x3.transpose(-1, -3).transpose(-1, -2)

class Compression(nn.Module):
    """
    This uses the DCT to produce a differentiable approximation of JPEG compression.
    Input: (N, 3, L, H, W)
    Output: (N, 3, L, H, W)
    """

    def __init__(self, yuv=False, min_pct=0.0, max_pct=0.5):
        super(Compression, self).__init__()
        self.yuv = yuv
        self.min_pct = min_pct
        self.max_pct = max_pct

    def forward(self, y):
        z = y[0]
        N, _, H, W = z.size()

        H = int(z.size(2) * (random() * (self.max_pct - self.min_pct) + self.min_pct))
        W = int(z.size(3) * (random() * (self.max_pct - self.min_pct) + self.min_pct))

        if self.yuv:
            z = torch.stack([
                (0.299 * z[:, 2, :, :] +
                 0.587 * z[:, 1, :, :] +
                 0.114 * z[:, 0, :, :]),
                (- 0.168736 * z[:, 2, :, :] -
                 0.331264 * z[:, 1, :, :] +
                 0.500 * z[:, 0, :, :]),
                (0.500 * z[:, 2, :, :] -
                 0.418688 * z[:, 1, :, :] -
                 0.081312 * z[:, 0, :, :]),
            ], dim=1)

        z = dct_3d(z)

        if H > 0:
            z[:, :, -H:, :] = 0.0

        if W > 0:
            z[:, :, :, -W:] = 0.0

        z = idct_3d(z)

        if self.yuv:
            z = torch.stack([
                (1.0 * z[:, 0, :, :] +
                 1.772 * z[:, 1, :, :] +
                 0.000 * z[:, 2, :, :]),
                (1.0 * z[:, 0, :, :] -
                 0.344136 * z[:, 1, :, :] -
                 0.714136 * z[:, 2, :, :]),
                (1.0 * z[:, 0, :, :] +
                 0.000 * z[:, 1, :, :] +
                 1.402 * z[:, 2, :, :]),
            ], dim=1)
        y[0]= z
        return y
    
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

class Up(nn.Module):
    """Upscaling then double conv"""

    def __init__(self, in_channels, out_channels, bilinear=True):
        super().__init__()

        # if bilinear, use the normal convolutions to reduce the number of channels
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels, in_channels // 2)
        else:
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        # input is CHW
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]

        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])
        # if you have padding issues, see
        # https://github.com/HaiyongJiang/U-Net-Pytorch-Unstructured-Buggy/commit/0e854509c2cea854e247a9c615f175f76fbb2e3a
        # https://github.com/xiaopeng-liao/Pytorch-UNet/commit/8ebac70e633bac59fc22bb5195e513d5832fb3bd
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class OutConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(OutConv, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.conv(x)



#################################
### Compression Approximation ###
#################################

class UNet(nn.Module):
    def __init__(self, n_channels = 3 , n_classes = 3, bilinear=False):
        super(UNet, self).__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.bilinear = bilinear

        self.inc = DoubleConv(n_channels, 64)
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)
        factor = 2 if bilinear else 1
        self.down4 = Down(512, 1024 // factor)
        self.up1 = Up(1024, 512 // factor, bilinear)
        self.up2 = Up(512, 256 // factor, bilinear)
        self.up3 = Up(256, 128 // factor, bilinear)
        self.up4 = Up(128, 64, bilinear)
        self.outc = OutConv(64, n_classes)

    def forward(self, y):
        x = y[0]
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        logits = self.outc(x)
        y[0] = logits
        return y



def transform(tensor, target_range):
    source_min = tensor.min()
    source_max = tensor.max()

    # normalize to [0, 1]
    tensor_target = (tensor - source_min)/(source_max - source_min)
    # move to target range
    tensor_target = tensor_target * (target_range[1] - target_range[0]) + target_range[0]
    return tensor_target


class Quantization(nn.Module):
    def __init__(self, device=None):
        super(Quantization, self).__init__()
        device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

        self.min_value = 0.0
        self.max_value = 255.0
        self.N = 10
        self.weights = torch.tensor([((-1) ** (n + 1)) / (np.pi * (n + 1)) for n in range(self.N)]).to(device)
        self.scales = torch.tensor([2 * np.pi * (n + 1) for n in range(self.N)]).to(device)
        for _ in range(4):
            self.weights.unsqueeze_(-1)
            self.scales.unsqueeze_(-1)


    def fourier_rounding(self, tensor):
        shape = tensor.shape
        z = torch.mul(self.weights, torch.sin(torch.mul(tensor, self.scales)))
        z = torch.sum(z, dim=0)
        return tensor + z


    def forward(self, noised_and_cover):
        noised_image = noised_and_cover[0]
        noised_image = transform(noised_image, (0, 255))
        # noised_image = noised_image.clamp(self.min_value, self.max_value).round()
        noised_image = self.fourier_rounding(noised_image.clamp(self.min_value, self.max_value))
        noised_image = transform(noised_image, (noised_and_cover[0].min(), noised_and_cover[0].max()))
        return [noised_image, noised_and_cover[1]]

class Resize(nn.Module):
    """
    Resize the image. The target size is original size * resize_ratio
    """
    def __init__(self, resize_ratio_range, interpolation_method='nearest'):
        super(Resize, self).__init__()
        self.resize_ratio_min = resize_ratio_range[0]
        self.resize_ratio_max = resize_ratio_range[1]
        self.interpolation_method = interpolation_method


    def forward(self, noised_and_cover):

        resize_ratio = random_float(self.resize_ratio_min, self.resize_ratio_max)
        noised_image = noised_and_cover[0]
        noised_and_cover[0] = F.interpolate(
                                    noised_image,
                                    scale_factor=(resize_ratio, resize_ratio),
                                    mode=self.interpolation_method)

        return noised_and_cover



########################
#   Distortion Layer   #
########################

class DiffJPEGLayer(nn.Module):
    """Differentiable JPEG (diffJPEG.py) for images in [-1, 1].

    An alternative to the learned 'Compression' surrogate when its weights are missing."""

    def __init__(self, quality=80):
        super().__init__()
        from diffJPEG import DiffJPEG
        self.jpeg = DiffJPEG(height=128, width=128, differentiable=True, quality=quality)
        for p in self.jpeg.parameters():
            p.requires_grad_(False)

    def forward(self, y):
        x = (y[0].clamp(-1, 1) + 1.0) * 127.5
        out = self.jpeg([x, y[1]])[0]
        y[0] = out * 2.0 - 1.0
        return y


# Folder holding the JPEG/WebP/JPEG2000 surrogate UNets (train them with
# training/train_surrogate.py). Override with FLEXMARK_SURROGATE_DIR.
SURROGATE_DIR = os.environ.get("FLEXMARK_SURROGATE_DIR", "surrogates")


def _surrogate_path(codec):
    """<codec>_model_<quality>.pth in SURROGATE_DIR (FlexMark.py used <codec>_model_95.pth)."""
    import glob
    found = sorted(glob.glob(os.path.join(SURROGATE_DIR, f"{codec}_model_*.pth")))
    if not found:
        raise FileNotFoundError(f"no {codec} surrogate in {SURROGATE_DIR!r}; train one with "
                                f"training/train_surrogate.py --codec {codec}, or use DiffJPEG instead of Compression")
    return found[-1]


class DistortionLayer(nn.Module):
    """
    This module allows to combine different noise layers into a sequential noise module. The
    configuration and the sequence of the noise layers is controlled by the noise_config parameter.
    """
    def __init__(self, noise_layers: list, infoDict, device, phase = "train"):
        super(DistortionLayer, self).__init__()
        self.noise_layers = [Identity()]
        self.phase = phase
        # self.noise_layers = JpegCompression(device)
        for layer in noise_layers:
            if type(layer) is str:
                if layer == 'Compression':
                    # self.noise_layers.append(DiffJPEG().to(device))
                    net = UNet()
                    checkpoints = torch.load(_surrogate_path("JPEG"), map_location=device)
                    net.to(device)
                    net.load_state_dict(checkpoints['net_state_dict'])
                    net.eval()
                    self.noise_layers.append(net)
                elif layer == 'WebP':
                    net = UNet()
                    checkpoints = torch.load(_surrogate_path("WebP"), map_location=device)
                    net.to(device)
                    net.load_state_dict(checkpoints['net_state_dict'])
                    net.eval()
                    self.noise_layers.append(net)
                elif layer == 'JPEG2000':
                    net2 = UNet()
                    checkpoints = torch.load(_surrogate_path("JPEG2000"), map_location=device)
                    net2.to(device)
                    net2.load_state_dict(checkpoints['net_state_dict'])
                    net2.eval()
                    self.noise_layers.append(net2)
                elif layer == 'DiffJPEG':
                    self.noise_layers.append(DiffJPEGLayer(infoDict.get('jpeg_quality', 80)).to(device))
                elif layer == 'CropOut':
                    self.noise_layers.append(CropOut(infoDict['cropout_ratio'], infoDict['cropout_ratio']))
                elif layer == 'Crop':
                    self.noise_layers.append(Crop(infoDict['crop_ratio'], infoDict['crop_ratio']))
                elif layer == 'PixelElimination':
                    self.noise_layers.append(PixelElimination(infoDict['pixel_ratio']))
                elif layer == 'DropOut':
                    self.noise_layers.append(DropOut(infoDict['prob']))
                elif layer == 'Quantization':
                    self.noise_layers.append(Quantization())
                elif layer == 'GaussianBlur':
                    self.noise_layers.append(GaussianBlur(infoDict['sigma']))
                elif layer == 'MedianFilter':
                    self.noise_layers.append(MedianFilter(infoDict['med_kernel']))
                elif layer == 'AverageFilter':
                    self.noise_layers.append(AverageFilter(infoDict['ave_kernel']))
                elif layer == 'GaussianNoise':
                    self.noise_layers.append(GaussianNoise(infoDict['Standard_deviation']))
                elif layer == 'SaltPepper':
                    self.noise_layers.append(SaltPepper(infoDict['Amount']))
                elif layer == 'AdjustHue':
                    self.noise_layers.append(AdjustHue(infoDict['hue_factor']))
                elif layer == 'AdjustSaturation':
                    self.noise_layers.append(AdjustSaturation(infoDict['sat_factor']))
                elif layer == 'AdjustColor':
                    self.noise_layers.append(AdjustColor(infoDict['col_factor']))
                elif layer == 'AdjustContrast':
                    self.noise_layers.append(AdjustContrast(infoDict['con_factor']))
                elif layer == 'AdjustSharpness':
                    self.noise_layers.append(AdjustSharpness(infoDict['sha_factor']))
                elif layer == 'AdjustBrightness':
                    self.noise_layers.append(AdjustBrightness(infoDict['bri_factor']))
                else:
                    raise ValueError(f'Wrong layer placeholder string in DistortionLayer.__init__().'
                                     f' Expected distortion layers but got {layer} instead')
            else:
                self.noise_layers.append(layer)

    def forward(self, encoded_and_cover):
        if self.phase == "train":
            random_noise_layer = np.random.choice(self.noise_layers, 1)[0]
            return random_noise_layer(encoded_and_cover)

        elif self.phase == "test":
            output = encoded_and_cover
            for layer in self.noise_layers:
                output = layer(output)
            return output