import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
ROOT_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

import torch
import numpy as np
import torch.nn as nn 
import time

from lib.DeAttention import DeformableTransformerEncoderLayer,DeformableTransformerEncoder,PositionEmbeddingSine,PositionEmbeddingLearned


def get_valid_ratio(mask):
    _, H, W = mask.shape
    valid_H = torch.sum(~mask[:, :, 0], 1)
    valid_W = torch.sum(~mask[:, 0, :], 1)
    valid_ratio_h = valid_H.float() / H
    valid_ratio_w = valid_W.float() / W
    valid_ratio = torch.stack([valid_ratio_w, valid_ratio_h], -1)
    return valid_ratio



def test_dtencoder():

    channel = 64
    levels = 3
    cuda = torch.device('cuda:1')
    encoder_layer = DeformableTransformerEncoderLayer(channel, 256,
                                                          0.1, 'relu',
                                                          levels, 8, 4)
    da_imgfeat_encoder = DeformableTransformerEncoder(encoder_layer,num_layers=2).to(cuda)


    srcs = []
    masks = []
    pos_embeds = [] 

    img_size = 512


    for l in range(levels):
        size = img_size // (2**(levels-1-l))
        srcs.append(torch.randn(1,channel,size,size))
        masks.append(torch.randn(1,size,size)>0)
        pos_embeds.append(torch.randn(1,channel,size,size))

    level_embed = nn.Parameter(torch.Tensor(levels, channel))
    
    src_flatten = []
    mask_flatten = []
    lvl_pos_embed_flatten = []
    spatial_shapes = []
    for lvl, (src, mask, pos_embed) in enumerate(zip(srcs, masks, pos_embeds)):
        bs, c, h, w = src.shape
        spatial_shape = (h, w)
        spatial_shapes.append(spatial_shape)
        src = src.flatten(2).transpose(1, 2)
        mask = mask.flatten(1)
        pos_embed = pos_embed.flatten(2).transpose(1, 2)
        lvl_pos_embed = pos_embed + level_embed[lvl].view(1, 1, -1)
        lvl_pos_embed_flatten.append(lvl_pos_embed)
        src_flatten.append(src)
        mask_flatten.append(mask)
    src_flatten = torch.cat(src_flatten, 1)
    mask_flatten = torch.cat(mask_flatten, 1)
    lvl_pos_embed_flatten = torch.cat(lvl_pos_embed_flatten, 1)
    spatial_shapes = torch.as_tensor(spatial_shapes, dtype=torch.long, device=src_flatten.device)
    level_start_index = torch.cat((spatial_shapes.new_zeros((1, )), spatial_shapes.prod(1).cumsum(0)[:-1]))
    valid_ratios = torch.stack([get_valid_ratio(m) for m in masks], 1)

    start = time.time()
    memory = da_imgfeat_encoder(src_flatten.to(cuda), spatial_shapes.to(cuda), level_start_index.to(cuda), valid_ratios.to(cuda), lvl_pos_embed_flatten.to(cuda), mask_flatten.to(cuda))
    print("used time: ",time.time() - start)
    print(memory[:,100:200,32:48])

def test_pos_embd():
    pos_embd = PositionEmbeddingLearned(num_pos_feats=32,size = 128)
    x = torch.randn(1,96,128,128)
    mask = torch.randn(1,128,128) >0 
    pos_embdings = pos_embd.forward(x)
    print(pos_embdings.shape)

def test_make_grid():
    h=512
    w=512
    grid0 = np.mgrid[:h,:w] # 2*h*w  数据形状非常关键，决定了索引的意义，2内部的顺序是另外一回事。
    
    from lib.geo_util import make_coordinate_grid_np, make_coordinate_grid
    grid1 = make_coordinate_grid([h,w],type=torch.float32,znorm=False) # h*w*2

    print(grid0.shape,':::',grid1.shape)
    print(grid0[:,100,200],grid1[100,200,:])


def test_conv_net():
    from lib.net_util import ConvNet
    c_conv = [96,128,128,128]
    c_deconv = [128,64,32]
    c_input = 96
    net = ConvNet(c_conv,c_deconv,c_input).cuda()
    x = torch.randn(1,96,128,128).cuda()
    y = net(x)
    print(y.shape)

def test_basenet():
    cuda = torch.device('cuda:1')
    channel = 64
    res = 256
    x = {}
    x['input_feat'] = torch.randn(1,3,channel,res,res)
    x['depth_init'] = torch.randn(1,1,res,res)
    x['R'] = torch.randn(1,3,3,3)
    x['t'] = torch.randn(1,3,3)
    x['K'] = torch.randn(1,3,3,3)
    for key in x:
        x[key] = x[key].to(device=cuda)

    c_conv = [64,96,128,128]
    c_deconv = [128,64,32]
    c_input = channel + 2

    from lib.Network import BaseNet
    net = BaseNet(args=None,res=res,channel=channel,range=5,interval=0.1)
    net.build_convs(c_conv,c_deconv,c_input)
    net.to(cuda)
    total_params = sum(p.numel() for p in net.parameters())
    print("params of net: ",total_params)
    y = net.get_pred(x)

    print(y.shape)

def test_feature_net():
    from lib.Encoder import FeatureNet
    cuda = torch.device('cuda:1')
    f = FeatureNet(16, num_stage=3,arch_mode='fpn').to(cuda)
    x = torch.randn(1,3,512,512).to(device=cuda)
    y = f(x)
    for key in y:
        print(y[key].shape)

def test_deca_mvs_net():
    from lib.Network import DECA_MVSNet
    from lib.options import parse_config
    cuda = torch.device('cuda:1')
    opt = parse_config()
    net = DECA_MVSNet(opt).to(cuda)
    total_params = sum(p.numel() for p in net.parameters())
    print("params of HG_n: ",total_params)

    # imgs = torch.randn(1,3,3,512,512).to(cuda)
    # mvl_feat = net.filter(imgs)

    # mask = torch.randn(1,3,512,512).to(cuda) > 0
    # mvl_mask = net.prepare_multiscale_masks(mask)

    # mlv_feat = net.selfdeformable_attention(mvl_feat,mvl_mask)

    x = {}
    x['input_img'] = torch.randn(1,3,3,512,512)
    x['depth_init'] = torch.randn(1,1,512,512)
    x['mask'] = torch.randn(1,3,512,512)>0
    x['R'] = torch.randn(1,3,3,3)
    x['t'] = torch.randn(1,3,3)
    x['K'] = torch.randn(1,3,3,3)

    for key in x :
        x[key] = x[key].to(cuda)
    
    y = net(x)
    for depth in y['depth']:
        print(depth.shape)

def test_dataset():
    from data.data import DECA_MVS_Dataset
    root = '/nfsdata/datasets/3DHuman/MVHuman_DATASET/THuman2/Res1024/0418/'
    dataset = DECA_MVS_Dataset(datapath=root,dataset='THuman2',maxres=1024)
    data= dataset[200]

    depth_init = data['depth_init'].unsqueeze(0)
    R,t,K = data['R'].unsqueeze(0),data['t'].unsqueeze(0),data['K'].unsqueeze(0)
    
    Rt0toN_list = []
    from lib.geo_util import getrelRT,get_wrap
    for i in range(3): 
        Rt0toN_list.append(getrelRT(R[:,0],t[:,0],R[:,i],t[:,i]).unsqueeze(1))
    Rt0toN = torch.cat(Rt0toN_list, dim=1)
    
    for v in range(1,3):
        wrap_grid = get_wrap(depth_init,K[:,0],K[:,v],Rt0toN[:,v])
        print("grid max: ",torch.max(wrap_grid),"grid min: ",torch.min(wrap_grid))


def test_dat():
    from lib.DeAttention import DAttentionBaseline
    net = DAttentionBaseline(q_size=[512,512],kv_size=[128,128],n_heads=8,n_head_channels=16,n_groups=8,attn_drop=0.1,proj_drop=0.1,stride=2,offset_range_factor=0.1,)

def test_FNet():
    from lib.Encoder import FeatureNet
    net = FeatureNet(16)
    x = torch.randn(1,3,480,160)
    y = net(x)
    for item in y:
        print(item.shape)

if __name__ == "__main__":
    #test_dtencoder()
    #test_pos_embd()
    #test_make_grid()
    #test_conv_net()
    #test_basenet()
    #test_feature_net()
    #test_deca_mvs_net()
    #test_dataset()
    test_FNet()



