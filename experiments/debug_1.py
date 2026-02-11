import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
ROOT_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

import torch
import numpy as np
import torch.nn as nn 
import time

def test_FNet():
    from lib.Encoder import FeatureNet
    net = FeatureNet(16)
    x = torch.randn(1,3,480,160)
    y = net(x)
    for item in y:
        print(item.shape)
    
def test_confidence():
    from lib.net_util import ConfidenceNet
    c_conv = [128, 256, 512, 512]
    c_deconv = [256,128,96]
    c_input = 106
    net = ConfidenceNet(c_conv,c_deconv,c_input,c_out= 2* 5 )
    x = torch.randn(1,106,116,32)
    y = net(x)
    print(y.shape)

def test_reg2d():
    from lib.net_util import Reg2d
    net = Reg2d(8,8).cuda()
    x = torch.randn(1,8,8,128,128).cuda()
    y = net(x)
    print(y.shape)

def test_reg3d():
    from lib.net_util import CostRegNet3D
    net = CostRegNet3D(8,8).cuda()
    x = torch.randn(1,8,8,128,128).cuda()
    y = net(x)
    print(y.shape)

def test_FPN():
    from lib.Encoder import FPN
    net = FPN(16).cuda()
    x = torch.randn(1,3,128,128).cuda()
    y = net(x)
    for feat in y:
        print(feat.shape)

def test_costreg3d():
    from lib.net_util import CostRegNet3D
    net = CostRegNet3D()

if __name__ == "__main__":

    #test_FNet()
    #test_confidence()
    #test_reg2d()
    #test_reg3d()
    test_FPN()