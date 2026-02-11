import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import init
import numpy as np

class ConvNet(nn.Module):
    def __init__(self,c_conv,c_deconv,c_input) -> None:
        super().__init__()
        self.norm = 'instance'
        self.conv3_1 = BasicConv2d(c_input, c_conv[0], norm=self.norm)
        self.conv4 = BasicConv2d(c_conv[0], c_conv[1], stride=2, norm=self.norm)
        self.conv4_1 = BasicConv2d(c_conv[1], c_conv[1], norm=self.norm)
        self.conv5 = BasicConv2d(c_conv[1], c_conv[2], stride=2, norm=self.norm)
        self.conv5_1 = BasicConv2d(c_conv[2], c_conv[2], norm=self.norm)
        self.conv6 = BasicConv2d(c_conv[2],c_conv[3], stride=2, norm=self.norm)
        self.conv6_1 = BasicConv2d(c_conv[3], c_conv[3], norm=self.norm)

        self.deconv5 = BasicConv2d(c_conv[3], c_deconv[0], norm=self.norm, deconv=True)
        self.deconv4 = BasicConv2d(c_deconv[0]+c_conv[2], c_deconv[1], norm=self.norm, deconv=True)
        self.deconv3 = BasicConv2d(c_deconv[1]+c_conv[1], c_deconv[2], norm=self.norm, deconv=True)
        self.predict_depth = BasicConv2d(c_deconv[2]+c_conv[0],1,norm=self.norm)


    def forward(self,x):
        out_conv3_1 = self.conv3_1(x)
        out_conv4 = self.conv4_1(self.conv4(out_conv3_1))  # 128
        out_conv5 = self.conv5_1(self.conv5(out_conv4))  # 64
        out_conv6 = self.conv6_1(self.conv6(out_conv5))  # 32
        
        out_deconv5 = self.deconv5(out_conv6)
        concat5 = torch.cat((out_conv5, out_deconv5), 1)
        out_deconv4 = self.deconv4(concat5)
        concat4 = torch.cat((out_conv4, out_deconv4), 1)
        out_deconv3 = self.deconv3(concat4)
        concat3 = torch.cat((out_conv3_1, out_deconv3), 1)
        depth = self.predict_depth(concat3)

        return depth

class ConfidenceNet(nn.Module):
    def __init__(self,c_conv,c_deconv,c_input,c_out) -> None:
        super().__init__()
        self.norm = 'instance'
        self.conv3_1 = BasicConv2d(c_input, c_conv[0], norm=self.norm)
        self.conv4 = BasicConv2d(c_conv[0], c_conv[1], stride=2, norm=self.norm)
        self.conv4_1 = BasicConv2d(c_conv[1], c_conv[1], norm=self.norm)
        self.conv5 = BasicConv2d(c_conv[1], c_conv[2], stride=2, norm=self.norm)
        self.conv5_1 = BasicConv2d(c_conv[2], c_conv[2], norm=self.norm)
        self.conv6 = BasicConv2d(c_conv[2],c_conv[3], stride=2, norm=self.norm)
        self.conv6_1 = BasicConv2d(c_conv[3], c_conv[3], norm=self.norm)

        self.deconv5 = BasicConv2d(c_conv[3], c_deconv[0], norm=self.norm, deconv=True)
        self.deconv4 = BasicConv2d(c_deconv[0]+c_conv[2], c_deconv[1], norm=self.norm, deconv=True)
        self.deconv3 = BasicConv2d(c_deconv[1]+c_conv[1], c_deconv[2], norm=self.norm, deconv=True)
        self.predict = BasicConv2d(c_deconv[2]+c_conv[0],c_out,norm=self.norm)


    def forward(self,x):
        out_conv3_1 = self.conv3_1(x)
        out_conv4 = self.conv4_1(self.conv4(out_conv3_1))  # 128
        out_conv5 = self.conv5_1(self.conv5(out_conv4))  # 64
        out_conv6 = self.conv6_1(self.conv6(out_conv5))  # 32
        
        out_deconv5 = self.deconv5(out_conv6)
        concat5 = torch.cat((out_conv5, out_deconv5), 1)
        out_deconv4 = self.deconv4(concat5)
        concat4 = torch.cat((out_conv4, out_deconv4), 1)
        out_deconv3 = self.deconv3(concat4)
        concat3 = torch.cat((out_conv3_1, out_deconv3), 1)
        confidence = self.predict(concat3)
        

        return confidence

class BasicConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, norm="instance", deconv=False, relu=True, **kwargs):
        super(BasicConv2d, self).__init__()
        self.relu = relu

        if deconv:
            self.conv = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=4, stride=2, padding=1, bias=True, **kwargs)
        else:
            self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=(kernel_size-1)//2, bias=False, **kwargs)
        
        self.norm_fn = norm
        if self.norm_fn == 'group':
            num_groups = out_channels // 8
            self.normlayer = nn.GroupNorm(num_groups, out_channels) 
        elif self.norm_fn == 'batch':
            self.normlayer = nn.BatchNorm2d(out_channels)
        elif self.norm_fn == 'instance':
            self.normlayer = nn.InstanceNorm2d(out_channels)
        elif self.norm_fn == 'none':
            self.norm_fn = None
        else:
            print("NORM ERROR")
            exit()

    def forward(self, x):
        x = self.conv(x)
        if self.norm_fn:
            x = self.normlayer(x)
        if self.relu:
            x = F.leaky_relu(x, negative_slope=0.1, inplace=True)
        return x


def init_weights(net, init_type='normal', init_gain=0.02):
    """Initialize network weights.

    Parameters:
        net (network)   -- network to be initialized
        init_type (str) -- the name of an initialization method: normal | xavier | kaiming | orthogonal
        init_gain (float)    -- scaling factor for normal, xavier and orthogonal.

    We use 'normal' in the original pix2pix and CycleGAN paper. But xavier and kaiming might
    work better for some applications. Feel free to try yourself.
    """

    def init_func(m):  # define the initialization function
        classname = m.__class__.__name__
        if hasattr(m, 'weight') and (classname.find('Conv') != -1 or classname.find('Linear') != -1):
            if init_type == 'normal':
                init.normal_(m.weight.data, 0.0, init_gain)
            elif init_type == 'xavier':
                init.xavier_normal_(m.weight.data, gain=init_gain)
            elif init_type == 'kaiming':
                init.kaiming_normal_(m.weight.data, a=0, mode='fan_in')
            elif init_type == 'orthogonal':
                init.orthogonal_(m.weight.data, gain=init_gain)
            else:
                raise NotImplementedError('initialization method [%s] is not implemented' % init_type)
            if hasattr(m, 'bias') and m.bias is not None:
                init.constant_(m.bias.data, 0.0)
        elif classname.find(
                'BatchNorm2d') != -1:  # BatchNorm Layer's weight is not a matrix; only normal distribution applies.
            init.normal_(m.weight.data, 1.0, init_gain)
            init.constant_(m.bias.data, 0.0)

    print('initialize network with %s' % init_type)
    net.apply(init_func)  # apply the initialization function <init_func>


def init_net(net, init_type='normal', init_gain=0.02, gpu_ids=[]):
    """Initialize a network: 1. register CPU/GPU device (with multi-GPU support); 2. initialize the network weights
    Parameters:
        net (network)      -- the network to be initialized
        init_type (str)    -- the name of an initialization method: normal | xavier | kaiming | orthogonal
        gain (float)       -- scaling factor for normal, xavier and orthogonal.
        gpu_ids (int list) -- which GPUs the network runs on: e.g., 0,1,2

    Return an initialized network.
    """
    if len(gpu_ids) > 0:
        assert (torch.cuda.is_available())
        net.to(gpu_ids[0])
        net = torch.nn.DataParallel(net, gpu_ids)  # multi-GPUs
    init_weights(net, init_type, init_gain=init_gain)
    return net


class CostRegNet(nn.Module):
    def __init__(self,in_channel,base_channel):
        super(CostRegNet, self).__init__()
        self.conv0 = ConvBnReLU3D(in_channel, base_channel)

        self.conv1 = ConvBnReLU3D(base_channel, base_channel *2 , stride=2)
        self.conv2 = ConvBnReLU3D(base_channel *2 , base_channel *2 )

        self.conv3 = ConvBnReLU3D(base_channel *2 , base_channel * 4, stride=2)
        self.conv4 = ConvBnReLU3D(base_channel * 4, base_channel * 4)

        self.conv5 = ConvBnReLU3D(base_channel * 4, base_channel * 8, stride=2)
        self.conv6 = ConvBnReLU3D(base_channel * 8, base_channel * 8)

        self.conv7 = nn.Sequential(
            nn.ConvTranspose3d(base_channel * 8, base_channel * 4, kernel_size=3, padding=1, output_padding=1, stride=2, bias=False),
            nn.BatchNorm3d(base_channel * 4),
            nn.ReLU(inplace=True))

        self.conv9 = nn.Sequential(
            nn.ConvTranspose3d(base_channel * 4, base_channel *2 , kernel_size=3, padding=1, output_padding=1, stride=2, bias=False),
            nn.BatchNorm3d(base_channel *2 ),
            nn.ReLU(inplace=True))

        self.conv11 = nn.Sequential(
            nn.ConvTranspose3d(base_channel *2 , base_channel, kernel_size=3, padding=1, output_padding=1, stride=2, bias=False),
            nn.BatchNorm3d(base_channel),
            nn.ReLU(inplace=True))

        self.prob = nn.Conv3d(base_channel, 1, 3, stride=1, padding=1)
        # self.prob = nn.Sequential(
        #                         Conv3d(base_channel,base_channel//2,1),
        #                         Conv3d(base_channel//2,base_channel//4,1),
        #                         Conv3d(base_channel//4,base_channel//8,1),
        #                         Conv3d(base_channel//8,1,1))  

    def forward(self, x):
        conv0 = self.conv0(x)
        conv2 = self.conv2(self.conv1(conv0))
        conv4 = self.conv4(self.conv3(conv2))
        x = self.conv6(self.conv5(conv4))
        x = conv4 + self.conv7(x)
        x = conv2 + self.conv9(x)
        x = conv0 + self.conv11(x)
        x = self.prob(x)
        #x = F.softmax(x.squeeze(1),dim=1)
        return x.squeeze(1)


class Reg2d(nn.Module):
    def __init__(self, input_channel=128, base_channel=32):
        super(Reg2d, self).__init__()
        
        self.conv0 = ConvBnReLU3D(input_channel, base_channel, kernel_size=(1,3,3), pad=(0,1,1))
        self.conv1 = ConvBnReLU3D(base_channel, base_channel*2, kernel_size=(1,3,3), stride=(1,2,2), pad=(0,1,1))
        self.conv2 = ConvBnReLU3D(base_channel*2, base_channel*2)

        self.conv3 = ConvBnReLU3D(base_channel*2, base_channel*4, kernel_size=(1,3,3), stride=(1,2,2), pad=(0,1,1))
        self.conv4 = ConvBnReLU3D(base_channel*4, base_channel*4)

        self.conv5 = ConvBnReLU3D(base_channel*4, base_channel*8, kernel_size=(1,3,3), stride=(1,2,2), pad=(0,1,1))
        self.conv6 = ConvBnReLU3D(base_channel*8, base_channel*8)

        self.conv7 = nn.Sequential(
            nn.ConvTranspose3d(base_channel*8, base_channel*4, kernel_size=(1,3,3), padding=(0,1,1), output_padding=(0,1,1), stride=(1,2,2), bias=False),
            nn.BatchNorm3d(base_channel*4),
            nn.ReLU(inplace=True))

        self.conv9 = nn.Sequential(
            nn.ConvTranspose3d(base_channel*4, base_channel*2, kernel_size=(1,3,3), padding=(0,1,1), output_padding=(0,1,1), stride=(1,2,2), bias=False),
            nn.BatchNorm3d(base_channel*2),
            nn.ReLU(inplace=True))

        self.conv11 = nn.Sequential(
            nn.ConvTranspose3d(base_channel*2, base_channel, kernel_size=(1,3,3), padding=(0,1,1), output_padding=(0,1,1), stride=(1,2,2), bias=False),
            nn.BatchNorm3d(base_channel),
            nn.ReLU(inplace=True))

        self.prob = nn.Conv3d(base_channel, 1, 1, stride=1, padding=0)

    def forward(self, x):
        conv0 = self.conv0(x)
        conv2 = self.conv2(self.conv1(conv0))
        conv4 = self.conv4(self.conv3(conv2))
        x = self.conv6(self.conv5(conv4))
        x = conv4 + self.conv7(x)
        x = conv2 + self.conv9(x)
        x = conv0 + self.conv11(x)
        x = self.prob(x)
        #x = F.softmax(x.squeeze(1),dim=1)

        return x.squeeze(1)


class CostRegNet3D(nn.Module):
    def __init__(self, in_channels, base_channel=8, log_var=False):
        super(CostRegNet3D, self).__init__()
        self.log_var = log_var
        self.conv1 = Conv3d(in_channels, base_channel * 2, kernel_size=3, stride=(1, 2, 2), padding=1)
        self.conv2 = Conv3d(base_channel * 2, base_channel * 2, padding=1)

        self.conv3 = Conv3d(base_channel * 2, base_channel * 4, kernel_size=3, stride=(1, 2, 2), padding=1)
        self.conv4 = Conv3d(base_channel * 4, base_channel * 4, padding=1)

        self.conv5 = Conv3d(base_channel * 4, base_channel * 8, kernel_size=3, stride=(1, 2, 2), padding=1)
        self.conv6 = Conv3d(base_channel * 8, base_channel * 8, padding=1)

        self.conv7 = nn.Sequential(
            nn.ConvTranspose3d(base_channel * 8, base_channel * 4, kernel_size=3, padding=1, output_padding=(0, 1, 1), stride=(1, 2, 2), bias=False),
            nn.BatchNorm3d(base_channel * 4),
            nn.ReLU(inplace=True))

        self.conv9 = nn.Sequential(
            nn.ConvTranspose3d(base_channel * 4, base_channel * 2, kernel_size=3, padding=1, output_padding=(0, 1, 1), stride=(1, 2, 2), bias=False),
            nn.BatchNorm3d(base_channel * 2),
            nn.ReLU(inplace=True))

        self.conv11 = nn.Sequential(
            nn.ConvTranspose3d(base_channel * 2, base_channel, kernel_size=3, padding=1, output_padding=(0, 1, 1), stride=(1, 2, 2), bias=False),
            nn.BatchNorm3d(base_channel),
            nn.ReLU(inplace=True))

        if in_channels != base_channel:
            self.inner = nn.Conv3d(in_channels, base_channel, 1, 1)
        else:
            self.inner = nn.Identity()

        self.prob = nn.Conv3d(base_channel, 2 if self.log_var else 1, 1, stride=1, padding=0)

    def forward(self, x, *kwargs):
        import torch.utils.checkpoint as cp

        x = cp.checkpoint(self.forward_once, x)
        return x

    def forward_once(self, x, *kwargs):
        conv0 = x
        conv2 = self.conv2(self.conv1(conv0))
        conv4 = self.conv4(self.conv3(conv2))
        x = self.conv6(self.conv5(conv4))
        x = conv4 + self.conv7(x)
        x = conv2 + self.conv9(x)
        x = self.inner(conv0) + self.conv11(x)
        x = self.prob(x)

        return x.squeeze(1)






class ConvBnReLU3D(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, pad=1):
        super(ConvBnReLU3D, self).__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size, stride=stride, padding=pad, bias=False)
        #self.bn = nn.BatchNorm3d(out_channels)
        self.bn = nn.InstanceNorm3d(out_channels)  # abl at 0611  因为2+2效果不好，想改这个3dcnn的归一化方法

    def forward(self, x):
        return F.relu(self.bn(self.conv(x)), inplace=True)
    

class Conv3d(nn.Module):
    """Applies a 3D convolution (optionally with batch normalization and relu activation)
    over an input signal composed of several input planes.

    Attributes:
        conv (nn.Module): convolution module
        bn (nn.Module): batch normalization module
        relu (bool): whether to activate by relu

    Notes:
        Default momentum for batch normalization is set to be 0.01,

    """

    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1,
                 relu=True, bn=True, bn_momentum=0.1, init_method="xavier", **kwargs):
        super(Conv3d, self).__init__()
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        # assert stride in [1, 2]
        # self.stride = stride

        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size, stride=stride,
                              bias=(not bn), **kwargs)
        self.bn = nn.BatchNorm3d(out_channels, momentum=bn_momentum) if bn else None
        self.relu = relu

        # assert init_method in ["kaiming", "xavier"]
        # self.init_weights(init_method)

    def forward(self, x):
        x = self.conv(x)
        if self.bn is not None:
            x = self.bn(x)
        if self.relu:
            x = F.relu(x, inplace=True)
        return x

    def init_weights(self, init_method):
        """default initialization"""
        init_uniform(self.conv, init_method)
        if self.bn is not None:
            init_bn(self.bn)

def init_bn(module):
    if module.weight is not None:
        nn.init.ones_(module.weight)
    if module.bias is not None:
        nn.init.zeros_(module.bias)
    return


def init_uniform(module, init_method):
    if module.weight is not None:
        if init_method == "kaiming":
            nn.init.kaiming_uniform_(module.weight)
        elif init_method == "xavier":
            nn.init.xavier_uniform_(module.weight)
    return


def depth_regression(p, depth_values):
    depth_values = depth_values.view(*depth_values.shape, 1, 1)
    depth = torch.sum(p * depth_values, 1)
    return depth

def schedule_inverse_range(depth, depth_hypo, ndepths, split_itv):
    H,W = depth.shape[-2:]
    depth = F.interpolate(depth.unsqueeze(1),(H//2,W//2),mode='bilinear').squeeze(1)
    last_depth_itv = 1. / depth_hypo[:, 2, :, :] - 1. / depth_hypo[:, 1, :, :]
    inverse_min_depth = 1 / depth + split_itv * last_depth_itv  # B h w
    inverse_max_depth = 1 / depth - split_itv * last_depth_itv  # B h w
    # cur_depth_min, (B, H, W)
    # cur_depth_max: (B, H, W)
    itv = torch.arange(0, ndepths, device=inverse_min_depth.device, dtype=inverse_min_depth.dtype,
                       requires_grad=False).reshape(1, -1, 1, 1).repeat(1, 1, H//2, W//2) / (ndepths - 1)  # 1 D h w

    inverse_depth_hypo = inverse_max_depth[:, None, :, :] + (inverse_min_depth - inverse_max_depth)[:, None, :, :] * itv  # B D h w
    inverse_depth_hypo = F.interpolate(inverse_depth_hypo.unsqueeze(1), [ndepths, H, W], mode='trilinear', align_corners=True).squeeze(1)
    return 1. / inverse_depth_hypo

def init_inverse_range(ndepths, device, dtype, H, W, B):
    inverse_depth_min = torch.zeros(B).to(device=device,dtype=dtype) + 1. / 425  # (B,)
    inverse_depth_max = torch.zeros(B).to(device=device,dtype=dtype) + 1. / 935
    itv = torch.arange(0, ndepths, device=device, dtype=dtype, requires_grad=False).reshape(1, -1, 1, 1).repeat(1, 1, H, W) / (ndepths - 1)  # 1 D H W
    inverse_depth_hypo = inverse_depth_max[:, None, None, None] + (inverse_depth_min - inverse_depth_max)[:, None, None, None] * itv
    
    return 1. / inverse_depth_hypo

if __name__ == "__main__":
    device = torch.device("cuda:0")
    mr_depth = init_inverse_range(32,device,torch.float32,128,128)
    print(mr_depth.shape)
    print(mr_depth[:,:,0,0])

    depth = torch.randint(-20,20,(1,128,128)).to(device=device) + 425
    mr_depth = schedule_inverse_range(depth, mr_depth, 24, 4)
    print(mr_depth.shape)
    print(mr_depth[:,:,0,0])

    depth = torch.randint(-20,20,(1,128,128)).to(device=device) + 425
    mr_depth = schedule_inverse_range(depth, mr_depth, 24, 4)
    print(mr_depth.shape)
    print(mr_depth[:,:,0,0])
