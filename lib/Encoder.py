import torch
import torch.nn as nn
import torch.nn.functional as F

class UNet(nn.Module):
    """Height and width need to be divided by 48, downsampled by 1/3"""

    def __init__(self, args, fpn=False):
        super(UNet, self).__init__()
        self.fpn = fpn
        #channels = [32,48,64,96]
        channels = [16,32,48,64]
        self.conv_start = nn.Sequential(
            BasicConv2d(3, channels[0], kernel_size=3, norm=args.norm),
            BasicConv2d(channels[0], channels[0], kernel_size=5, stride=1, norm=args.norm),
            BasicConv2d(channels[0], channels[0], kernel_size=3, norm=args.norm))

        self.conv1a = BasicConv2d(channels[0], channels[1], kernel_size=3, stride=2, norm=args.norm)
        self.conv2a = BasicConv2d(channels[1],channels[2], kernel_size=3, stride=2, norm=args.norm)

        self.conv3a = BasicConv2d(channels[2], channels[3], kernel_size=3, stride=2, norm=args.norm)
        self.conv4a = BasicConv2d(channels[3], 128, kernel_size=3, stride=2, norm=args.norm)

        self.deconv4a = Conv2x(128, channels[3], norm=args.norm, deconv=True)
        self.deconv3a = Conv2x(channels[3],channels[2], norm=args.norm, deconv=True)
        self.deconv2a = Conv2x(channels[2], channels[1], norm=args.norm, deconv=True)
        self.deconv1a = Conv2x(channels[1], channels[0], norm=args.norm, deconv=True)

    def forward(self, x):
        rem0 = self.conv_start(x)
        rem1 = self.conv1a(rem0)
        rem2 = self.conv2a(rem1)
        rem3 = self.conv3a(rem2)
        rem4 = self.conv4a(rem3)

        rem3d = self.deconv4a(rem4, rem3)
        rem2d = self.deconv3a(rem3d, rem2)
        rem1d = self.deconv2a(rem2d, rem1)
        rem0d = self.deconv1a(rem1d, rem0)
        
        if self.fpn:
            # b,_,h,w = x.shape
            # if h == 512:
            #     return {"64":rem3d, "128":rem2d, "256":rem1d, "512":rem0d}
            # elif h ==1024:
            #     return {"128":rem3d, "256":rem2d, "512":rem1d, "1024":rem0d}
            return [rem3d,rem2d,rem1d,rem0d]
            #return [rem2d,rem1d,rem0d]
        else:
            return rem0d


class ConvLayer(nn.Module):
    """Height and width need to be divided by 48, downsampled by 1/3"""

    def __init__(self, args, cin=32, channel=32):
        super(ConvLayer, self).__init__()

        self.conv_start = nn.Sequential(
            BasicConv2d(cin, channel, kernel_size=5, stride=1, norm=args.norm),
            BasicConv2d(channel, channel, kernel_size=3, norm=args.norm))

    def forward(self, x):
        rem0 = self.conv_start(x)
        return rem0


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


class Conv2x(nn.Module):
    def __init__(self, in_channels, out_channels, norm="instance", deconv=False, concat=True):
        super(Conv2x, self).__init__()
        self.concat = concat

        if deconv:
            kernel = 4
        else:
            kernel = 3
        self.conv1 = BasicConv2d(in_channels, out_channels, kernel_size=kernel, stride=2, norm=norm, deconv=deconv)

        if self.concat:
            self.conv2 = BasicConv2d(out_channels * 2, out_channels, kernel_size=3, stride=1, norm=norm)
        else:
            self.conv2 = BasicConv2d(out_channels, out_channels, kernel_size=3, stride=1, norm=norm)

    def forward(self, x, rem):
        x = self.conv1(x)
        assert (x.size() == rem.size())
        if self.concat:
            x = torch.cat((x, rem), 1)
        else:
            x = x + rem
        x = self.conv2(x)
        return x
    


class FeatureNet(nn.Module):
    def __init__(self, base_channels, num_stage=3, stride=4, arch_mode="unet"):
        super(FeatureNet, self).__init__()
        assert arch_mode in ["unet", "fpn"], print("mode must be in 'unet' or 'fpn', but get:{}".format(arch_mode))
        print("*************feature extraction arch mode:{}****************".format(arch_mode))
        self.arch_mode = arch_mode
        self.stride = stride
        self.base_channels = base_channels
        self.num_stage = num_stage

        self.conv0 = nn.Sequential(
            Conv2d(3, base_channels, 3, 1, padding=1),
            Conv2d(base_channels, base_channels, 3, 1, padding=1),
        )

        self.conv1 = nn.Sequential(
            Conv2d(base_channels, base_channels * 2, 5, stride=2, padding=2),
            Conv2d(base_channels * 2, base_channels * 2, 3, 1, padding=1),
            Conv2d(base_channels * 2, base_channels * 2, 3, 1, padding=1),
        )

        self.conv2 = nn.Sequential(
            Conv2d(base_channels * 2, base_channels * 4, 5, stride=2, padding=2),
            Conv2d(base_channels * 4, base_channels * 4, 3, 1, padding=1),
            Conv2d(base_channels * 4, base_channels * 4, 3, 1, padding=1),
        )

        self.out1 = nn.Conv2d(base_channels * 4, base_channels * 4, 1, bias=False)
        self.out_channels = [4 * base_channels]

        if self.arch_mode == 'unet':
            if num_stage == 3:
                self.deconv1 = DeConv2dFuse(base_channels * 4, base_channels * 2, 3)
                self.deconv2 = DeConv2dFuse(base_channels * 2, base_channels, 3)

                self.out2 = nn.Conv2d(base_channels * 2, base_channels * 2, 1, bias=False)
                self.out3 = nn.Conv2d(base_channels, base_channels, 1, bias=False)
                self.out_channels.append(2 * base_channels)
                self.out_channels.append(base_channels)

            elif num_stage == 2:
                self.deconv1 = DeConv2dFuse(base_channels * 4, base_channels * 2, 3)

                self.out2 = nn.Conv2d(base_channels * 2, base_channels * 2, 1, bias=False)
                self.out_channels.append(2 * base_channels)
        elif self.arch_mode == "fpn":
            final_chs = base_channels * 4
            if num_stage == 3:
                self.inner1 = nn.Conv2d(base_channels * 2, final_chs, 1, bias=True)
                self.inner2 = nn.Conv2d(base_channels * 1, final_chs, 1, bias=True)

                self.out2 = nn.Conv2d(final_chs, base_channels * 2, 3, padding=1, bias=False)
                self.out3 = nn.Conv2d(final_chs, base_channels, 3, padding=1, bias=False)
                self.out_channels.append(base_channels * 2)
                self.out_channels.append(base_channels)

            elif num_stage == 2:
                self.inner1 = nn.Conv2d(base_channels * 2, final_chs, 1, bias=True)

                self.out2 = nn.Conv2d(final_chs, base_channels, 3, padding=1, bias=False)
                self.out_channels.append(base_channels)

    def forward(self, x):
        conv0 = self.conv0(x)
        conv1 = self.conv1(conv0)
        conv2 = self.conv2(conv1)

        intra_feat = conv2
        outputs = []
        out = self.out1(intra_feat)
        #outputs["stage1"] = out
        outputs.append(out)
        if self.arch_mode == "unet":
            if self.num_stage == 3:
                intra_feat = self.deconv1(conv1, intra_feat)
                out = self.out2(intra_feat)
                #outputs["stage2"] = out
                outputs.append(out)

                intra_feat = self.deconv2(conv0, intra_feat)
                out = self.out3(intra_feat)
                #outputs["stage3"] = out
                outputs.append(out)

            elif self.num_stage == 2:
                intra_feat = self.deconv1(conv1, intra_feat)
                out = self.out2(intra_feat)
                #outputs["stage2"] = out
                outputs.append(out)

        elif self.arch_mode == "fpn":
            if self.num_stage == 3:
                intra_feat = F.interpolate(intra_feat, scale_factor=2, mode="nearest") + self.inner1(conv1)
                out = self.out2(intra_feat)
                #outputs["stage2"] = out
                outputs.append(out)

                intra_feat = F.interpolate(intra_feat, scale_factor=2, mode="nearest") + self.inner2(conv0)
                out = self.out3(intra_feat)
                #outputs["stage3"] = out
                outputs.append(out)

            elif self.num_stage == 2:
                intra_feat = F.interpolate(intra_feat, scale_factor=2, mode="nearest") + self.inner1(conv1)
                out = self.out2(intra_feat)
                #outputs["stage2"] = out
                outputs.append(out)

        return outputs



class Conv2d(nn.Module):
    """Applies a 2D convolution (optionally with batch normalization and relu activation)
    over an input signal composed of several input planes.

    Attributes:
        conv (nn.Module): convolution module
        bn (nn.Module): batch normalization module
        relu (bool): whether to activate by relu

    Notes:
        Default momentum for batch normalization is set to be 0.01,

    """

    def __init__(self, in_channels, out_channels, kernel_size, stride=1,
                 relu=True, bn=True, bn_momentum=0.1, init_method="xavier", gn=False, **kwargs):
        super(Conv2d, self).__init__()

        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride,
                              bias=(not bn), **kwargs)
        self.kernel_size = kernel_size
        self.stride = stride
        self.bn = nn.BatchNorm2d(out_channels, momentum=bn_momentum) if bn else None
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


class Deconv2d(nn.Module):
    """Applies a 2D deconvolution (optionally with batch normalization and relu activation)
       over an input signal composed of several input planes.

       Attributes:
           conv (nn.Module): convolution module
           bn (nn.Module): batch normalization module
           relu (bool): whether to activate by relu

       Notes:
           Default momentum for batch normalization is set to be 0.01,

       """

    def __init__(self, in_channels, out_channels, kernel_size, stride=1,
                 relu=True, bn=True, bn_momentum=0.1, init_method="xavier", **kwargs):
        super(Deconv2d, self).__init__()
        self.out_channels = out_channels
        assert stride in [1, 2]
        self.stride = stride

        self.conv = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride,
                                       bias=(not bn), **kwargs)
        self.bn = nn.BatchNorm2d(out_channels, momentum=bn_momentum) if bn else None
        self.relu = relu

        # assert init_method in ["kaiming", "xavier"]
        # self.init_weights(init_method)

    def forward(self, x):
        y = self.conv(x)
        if self.stride == 2:
            h, w = list(x.size())[2:]
            y = y[:, :, :2 * h, :2 * w].contiguous()
        if self.bn is not None:
            x = self.bn(y)
        if self.relu:
            x = F.relu(x, inplace=True)
        return x

    def init_weights(self, init_method):
        """default initialization"""
        init_uniform(self.conv, init_method)
        if self.bn is not None:
            init_bn(self.bn)



class FPN(nn.Module):
    """FPN aligncorners downsample 4x"""
    def __init__(self, base_channels, gn=False):
        super(FPN, self).__init__()
        self.base_channels = base_channels

        self.conv0 = nn.Sequential(
            Conv2d(3, base_channels, 3, 1, padding=1, gn=gn),
            Conv2d(base_channels, base_channels, 3, 1, padding=1, gn=gn),
        )

        self.conv1 = nn.Sequential(
            Conv2d(base_channels, base_channels * 2, 5, stride=2, padding=2, gn=gn),
            Conv2d(base_channels * 2, base_channels * 2, 3, 1, padding=1, gn=gn),
            Conv2d(base_channels * 2, base_channels * 2, 3, 1, padding=1, gn=gn),
        )

        self.conv2 = nn.Sequential(
            Conv2d(base_channels * 2, base_channels * 4, 5, stride=2, padding=2, gn=gn),
            Conv2d(base_channels * 4, base_channels * 4, 3, 1, padding=1, gn=gn),
            Conv2d(base_channels * 4, base_channels * 4, 3, 1, padding=1, gn=gn),
        )

        self.conv3 = nn.Sequential(
            Conv2d(base_channels * 4, base_channels * 8, 5, stride=2, padding=2, gn=gn),
            Conv2d(base_channels * 8, base_channels * 8, 3, 1, padding=1, gn=gn),
            Conv2d(base_channels * 8, base_channels * 8, 3, 1, padding=1, gn=gn),
        )

        self.out_channels = [8 * base_channels]
        final_chs = base_channels * 8

        self.inner1 = nn.Conv2d(base_channels * 4, final_chs, 1, bias=True)
        self.inner2 = nn.Conv2d(base_channels * 2, final_chs, 1, bias=True)
        self.inner3 = nn.Conv2d(base_channels * 1, final_chs, 1, bias=True)

        self.out1 = nn.Conv2d(final_chs, base_channels * 8, 1, bias=False)
        self.out2 = nn.Conv2d(final_chs, base_channels * 4, 3, padding=1, bias=False)
        self.out3 = nn.Conv2d(final_chs, base_channels * 2, 3, padding=1, bias=False)
        self.out4 = nn.Conv2d(final_chs, base_channels, 3, padding=1, bias=False)

        self.out_channels.append(base_channels * 4)
        self.out_channels.append(base_channels * 2)
        self.out_channels.append(base_channels)

    def forward(self, x):
        conv0 = self.conv0(x)
        conv1 = self.conv1(conv0)
        conv2 = self.conv2(conv1)
        conv3 = self.conv3(conv2)

        intra_feat = conv3
        outputs = []
        out1 = self.out1(intra_feat)

        intra_feat = F.interpolate(intra_feat, scale_factor=2, mode="bilinear", align_corners=True) + self.inner1(conv2)
        out2 = self.out2(intra_feat)

        intra_feat = F.interpolate(intra_feat, scale_factor=2, mode="bilinear", align_corners=True) + self.inner2(conv1)
        out3 = self.out3(intra_feat)

        intra_feat = F.interpolate(intra_feat, scale_factor=2, mode="bilinear", align_corners=True) + self.inner3(conv0)
        out4 = self.out4(intra_feat)

        outputs.append(out1)
        outputs.append(out2)
        outputs.append(out3)
        outputs.append(out4)

        return outputs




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

class DeConv2dFuse(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, relu=True, bn=True,
                 bn_momentum=0.1):
        super(DeConv2dFuse, self).__init__()

        self.deconv = Deconv2d(in_channels, out_channels, kernel_size, stride=2, padding=1, output_padding=1,
                               bn=True, relu=relu, bn_momentum=bn_momentum)

        self.conv = Conv2d(2*out_channels, out_channels, kernel_size, stride=1, padding=1,
                           bn=bn, relu=relu, bn_momentum=bn_momentum)

        # assert init_method in ["kaiming", "xavier"]
        # self.init_weights(init_method)

    def forward(self, x_pre, x):
        x = self.deconv(x)
        x = torch.cat((x, x_pre), dim=1)
        x = self.conv(x)
        return x