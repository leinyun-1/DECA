import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import init
import math

from .Encoder import *
#from .DeAttention import DeformableTransformerEncoderLayer,DeformableTransformerEncoder,PositionEmbeddingLearned
from .Attention import Transformer
from .Attention import get_embedder
from .geo_util import *
from .net_util import *

# n_heads = 4
# n_layers = 4  # 0309-0006 数据集使用的是 4h*3l 的组合,0311-1619 用的是 2h * 8l的组合

class BaseNet(nn.Module):
    def __init__(self,args,res=256,channel=64,range=None,interval=None,hl=[4,4]) -> None:
        super(BaseNet,self).__init__()
        self.res = res
        self.search_range = range
        self.search_interval = interval
        self.feat_channel = channel
        self.args = args
        self.posemd,_ = get_embedder(channel//2)
        self.hl = hl
        self.q_num = args.q_num
        self.patch_q = (self.q_num != 1)
        #self.cross_attention = Transformer(d_model=channel+1,d_inner=channel*2,d_k=channel//2,d_v=channel//2,n_head=hl[0],n_layers=hl[1]) # 0309 用这个
        self.cross_attention = Transformer(d_model=channel,d_inner=channel*4,d_k=channel//2,d_v=channel//2,n_head=hl[0],n_layers=hl[1]) # 对z进行位置编码后，维度不用加一。


    def build_convs(self,c_conv=[96,128,128,128],c_deconv=[128,64,16],c_input=96):
        #self.conv = ConvNet(c_conv,c_deconv,c_input)
        if self.res == self.args.multi_size[-1]: #or self.res == self.args.multi_size[3]:
            #self.conv = ConfidenceNet(c_conv,c_deconv,c_input,c_out= 2* self.search_range)
            self.conv = Reg2d(input_channel=16+self.feat_channel+2,base_channel=16)
            #self.conv = CostRegNet(in_channel=4+self.feat_channel+2,base_channel=16)
             
        elif self.res == self.args.multi_size[0]:
        #     self.conv = CostRegNet(in_channel=8+self.feat_channel+2,base_channel=16) 
              self.conv = ConfidenceNet(c_conv,c_deconv,c_input,c_out= 2* self.search_range)
    
        else: 
            self.conv = CostRegNet(in_channel=16+self.feat_channel+2,base_channel=16) 
            #self.conv = Reg2d(input_channel=16+self.feat_channel+2,base_channel=16)
            #self.conv = CostRegNet3D(in_channels=16+self.feat_channel+2,base_channel=16)


    def get_wrap(self,depth,K0,K1,Rt0to1):
        '''
        depth : B*1*H*W
        K0/K1 : B*3*3
        Rt0to1: B*4*4
        return: wraped_grid: B*H*W*2
        '''
        bs,_,h,w = depth.shape
        depth=depth.permute(0,2,3,1)  #[bs,H,W,1]
        cloud = d2c(depth, K0) #[bs,H,W,3]
        cloud_ = torch.cat([cloud, torch.ones_like(cloud[:, :, :,0:1])], 3) #[bs,H,W,4]
        cloud_in1 = torch.matmul(Rt0to1, torch.reshape(cloud_, [bs,h*w, 4]).permute(0, 2,1))[:,:3, :]
        uvz_in1 = torch.matmul(K1, cloud_in1).permute(0, 2, 1).reshape([bs,h, w, 3]) #[bs,h,w,3]
        uv_in1 = uvz_in1[:, :, :, :2] / (uvz_in1[:, :, :, 2:3]+1e-10)  #[bs,h,w,2]
        #print("wrap grid max: ",torch.max(uv_in1))
        return uv_in1

    def get_kv(self,depth_init,mv_feat,Rt0toN,K,radius,interval):
        '''
        depth_init: B*1*H*W
        mv_feat: (V-1)*[B*C*H*W] 去主
        Rt0toN: B*(V-1)*4*4 去主
        K: B*V*3*3
        radius/interval: 1

        return: (BHW)*[(2R+1)*(V-1)]*C
        '''
        mrv_feat = [] # (2r+1)*(v-1)*B*H*W*C
        mr_depth = []
        for i in range(-radius,radius): # mbl at 0307  为了使搜索范围为偶数
            mv_wrap_feat = []
            depth = depth_init + i*interval
            mr_depth.append(depth.unsqueeze(0))
            for v in range(len(mv_feat)):

                wrap_grid = self.get_wrap(depth,K[:,0],K[:,v+1],Rt0toN[:,v]) # B*H*W*2
                #print("K: ",K[:,v+1], "Rt0toN: ",Rt0toN[:,v])
                h,w = mv_feat[v].shape[-2:]
                wh = torch.Tensor([w,h]).to(mv_feat[v].device)
                wrap_grid = (wrap_grid - wh/2) / (wh/2) #中心归一化后输入grid-sample函数
                wrap_feat = F.grid_sample(mv_feat[v],wrap_grid,mode='bilinear')#,align_corners=False) # B*C*H*W

                # coord_abs = make_coordinate_grid(depth.shape[2:], type=torch.float32, znorm=False).to(mv_feat.device)[None,:,:,:]
                # flow01 = depth2flow(coord_abs,depth,K[:,0],K[:,v+1],Rt0toN[:,v]).permute(0,2,3,1)
                # coord_rela = make_coordinate_grid(depth.shape[2:], type=torch.float32, znorm=True).to(mv_feat.device)[None,:,:,:]
                # print("index max: ",torch.max(coord_rela+flow01))
                #wrap_feat = F.grid_sample(mv_feat[:,v],coord_rela+flow01,mode='bilinear',align_corners=True) # B*C*H*W
                
                mv_wrap_feat.append(wrap_feat.permute(0,2,3,1).unsqueeze(0)) # V*B*H*W*C
            mv_wrap_feat = torch.cat(mv_wrap_feat,dim=0) 
            mrv_feat.append(mv_wrap_feat.unsqueeze(0))
        mrv_feat = torch.cat(mrv_feat,dim=0) # (2r+1)*(v-1)*B*H*W*C
        r,v,bs,h,w,c = mrv_feat.shape
        mrv_feat = mrv_feat.permute(2,3,4,0,1,5).reshape(bs*h*w,r*v,c) # (BHW)*[(2r+1)*(v-1)]*C
        
        mr_depth = torch.cat(mr_depth,dim=0) # (2R+1)*B*1*H*W
        mr_depth_ = mr_depth.clone()
        mr_depth = mr_depth.permute(1,3,4,0,2).unsqueeze(4).repeat(1,1,1,1,v,1).reshape(bs*h*w,r*v,1) #(BHW)*[(2r+1)*(v-1)]*1
        #mr_depth = self.posemd(mr_depth) # (BHW)*[(2r+1)*(v-1)]*C  abl at 20240315, 对z进行位置编码后使用，而不是直接使用一个值
        #mrv_feat = torch.cat([mrv_feat,mr_depth],dim=2) #(BHW)*[(2r+1)*(v-1)]*(C+1)
        #mrv_feat = mr_depth + mrv_feat #(BHW)*[(2r+1)*(v-1)]*C



        return mrv_feat,mr_depth_.permute(1,0,2,3,4).squeeze(2)

            
    def get_kv_1(self,depth_init,last_mr_depth,mv_feat,calib,radius,interval):
        h,w = mv_feat[0].shape[-2:]
        regular_search = 0
        if regular_search:
            mr_depth = depth_init + torch.arange(-radius,radius,1,device=depth_init.device,dtype=depth_init.dtype).view(1,2*radius,1,1).repeat(depth_init.shape[0],1,1,1)*interval
            
        else:    
            if self.res == self.args.multi_size[0]:
                mr_depth = init_inverse_range(2*radius,depth_init.device,depth_init.dtype,depth_init.shape[-2],depth_init.shape[-1],depth_init.shape[0])
            else:
                mr_depth = schedule_inverse_range(depth_init.squeeze(1),last_mr_depth,2*radius,interval)



        mrv_feat = []
        for i in range(len(mv_feat)):
            mrv_feat.append(homo_warping(mv_feat[i],calib[:,i+1],calib[:,0],mr_depth))
        mrv_feat = torch.stack(mrv_feat,dim=0).permute(1,4,5,3,0,2) # v b c d h w 
        b,h,w,d,v,c = mrv_feat.shape
        mrv_feat = mrv_feat.reshape(b*h*w,d*v,c)

        #print(mr_depth.shape)
        return mrv_feat,mr_depth # (BHW)*[(2r+1)*(v-1)]*C, B*D*H*W

            



    def get_pred(self,input_dict):
        mv_feat = input_dict["input_feat"]
        depth_init = input_dict["depth_init"]
        R = input_dict['R']
        t = input_dict['t']
        K = input_dict['K']
        calib = input_dict['proj_matrices']
        if self.res != self.args.multi_size[0]:
            last_mr_depth = input_dict['depth_hyper']
        else:
            last_mr_depth = 0
        v = len(mv_feat)
        bs,c,h,w = mv_feat[0].shape
 



        Rt0toN_list = []
        for i in range(1,v): 
            Rt0toN_list.append(getrelRT(R[:,0],t[:,0],R[:,i],t[:,i]).unsqueeze(1))
        Rt0toN = torch.cat(Rt0toN_list, dim=1).to(mv_feat[0].device) # B*(V-1)*4*4 这是用于3d点的变换，从主视角相机参考系转换到其他相机参考系

        ### 下面的部分改成于博的三图等价思想很简单，加个循环就行了。
        
        if self.patch_q:
            q_num = self.q_num
            q  = mv_feat[0].permute(0,2,3,1).reshape(bs*h*w//q_num,q_num,c) #(Bhw)*16*C, 这样做运算消耗扩大16倍
        else:
            q  = mv_feat[0].permute(0,2,3,1).reshape(bs*h*w,c).unsqueeze(1) # （BHW)*1*C

        ## 将z融进q
        #depth = self.posemd(depth_init.permute(0,2,3,1).unsqueeze(-1).reshape(-1,1,1)) # (BHW)*1*C
        #q = q + depth #kv都进行了位置编码，q不做是否合适，但是q的意义不应当参与位置编码，其和kv不是对称的。
        #q = torch.cat([q,torch.ones_like(q[:,:,1:2])],dim=-1) # （BHW)*1*(C+1),这里也可以把depth_init叠加上去而不用0
        #q = torch.cat([q,depth_init.permute(0,2,3,1).unsqueeze(-1).reshape(-1,1,1)],dim=-1) # （BHW)*1*(C+1)
        ##
        ## cross attention
        #kv,mr_depth = self.get_kv(depth_init,mv_feat[1:],Rt0toN,K,radius=self.search_range,interval=self.search_interval) #(BHW)*[(2r+1)*(v-1)]*(C)
        kv,mr_depth = self.get_kv_1(depth_init,last_mr_depth,mv_feat[1:],calib,self.search_range,self.search_interval)


        if self.patch_q:
            m,n,k = kv.shape
            kv = kv.reshape(m//self.q_num,n*self.q_num,k) #(Bhw)*[(2r+1)*(v-1)*16]*C



        if self.res == self.args.multi_size[0]: #or self.res == self.args.multi_size[3]:
            q,attns = self.cross_attention(kv,q) #（BHW)*1*(C+1) ,layers*[(BHW)*n_heads*1*[(2r+1)*(v-1)]] 该句注释后可降低12G显存
            #attns = torch.cat(attns,dim=1).flatten(2) #(BHW)*(nl*nh)*[q*(2r+1)*(v-1)]
            attns = attns[-1].flatten(2) # 0329 为了2dcnn第一次开，之前用上面。
            
            # if self.patch_q:
            #     q = q.reshape(bs*h*w,1,q.shape[-1])
            #     attns = attns.reshape(attns.shape[0],attns.shape[1],self.q_num,attns.shape[-1]//(self.q_num)**2,self.q_num) #(Bhw)*(nl*nh)*q*[(2r+1)*(v-1)]*q
            #     attns = torch.mean(attns,dim=-1)
            #     attns = attns.permute(0,2,1,3).reshape(bs*h*w,attns.shape[1],-1)

            a,b,c = attns.shape
            attns = attns.reshape(a,b,2*self.search_range,v-1).permute(0,2,1,3) # (BHW)*(2r+1)*(nl*nh)*(v-1)
            attns = attns.reshape(a,2*self.search_range,-1)
            q = q.reshape(bs,h,w,1,q.shape[-1]).permute(0,3,4,1,2).squeeze(1) # B*(C+1)*H*W
            #q = torch.cat([q,depth_init],dim=1) # B*(C+2)*H*W 避免出现奇数通道

            attns = attns.reshape(attns.shape[0],2*self.search_range,-1,v-1) #(BHW)*(2r+1)*(nl*nh)*(v-1)
            attns = torch.mean(attns,dim=-1) #(BHW)*(2r+1)*(nl*nh)  0328,为了2d卷积通道数减半,这句话带来了多视角鲁棒性
            attns = attns.reshape(bs,h,w,-1).permute(0,3,1,2) #B*[(2r+1)*(nl*nh)]*H*W
            attns = torch.cat([attns,q,depth_init,depth_init],dim=1) # B*[(2r+1)*(nl*nh) + C]*H*W
                                        #   [16 * 12 + 64] 
            
        elif self.res==1: #self.args.multi_size[0]:
            q,attns = self.cross_attention(kv,q)
            attns = attns[-1].flatten(2)
            a,b,c = attns.shape
            attns = attns.reshape(a,b,2*self.search_range,v-1).permute(0,2,1,3) # (BHW)*(2r+1)*(nl*nh)*(v-1)
            attns = torch.mean(attns,dim=-1)
            attns = attns.reshape(bs,h,w,attns.shape[1],attns.shape[2]).permute(0,4,3,1,2) # B*(nh)*(2r+1)*H*W

            q = q.reshape(bs,h,w,1,q.shape[-1]).permute(0,3,4,1,2).squeeze(1) # B*(C+1)*H*W
            attns = torch.cat([attns,q.unsqueeze(2).repeat(1,1,attns.shape[2],1,1),depth_init.unsqueeze(2).repeat(1,1,attns.shape[2],1,1),depth_init.unsqueeze(2).repeat(1,1,attns.shape[2],1,1)],dim=1)                         
            ##  B*(nh+C+2)*(2r+1)*H*W


        ###
        else:
            attns = q.repeat(1,(2*self.search_range*(v-1)),1) * kv  # (BHW)*[(2r+1)*(v-1)]*(C)  直接点乘
            m,n,channel = attns.shape
            assert(channel%16 == 0)
            attns = attns.reshape(m,n,16,channel//16)
            attns = torch.mean(attns,dim=-1) # (BHW)*[(2r+1)*(v-1)]*8
            attns = attns.reshape(m,2*self.search_range,v-1,-1).contiguous().permute(0,1,3,2).contiguous().reshape(m,2*self.search_range,-1) # (BHW)*(2r+1)*[8*(v-1)]
            # # q = q.reshape(bs,h,w,1,q.shape[-1]).contiguous().permute(0,3,4,1,2).squeeze(1) # B*(C+1)*H*W
            attns = attns.reshape(attns.shape[0],2*self.search_range,-1,v-1) #(BHW)*(2r+1)*(nl*nh)*(v-1)
            attns = torch.mean(attns,dim=-1) #(BHW)*(2r+1)*(nl*nh)  0328,为了2d卷积通道数减半,这句话带来了多视角鲁棒性
            attns = attns.reshape(bs,h,w,2*self.search_range,-1).contiguous().permute(0,4,3,1,2) #B*(nl*nh)*(2r+1)*H*W
            q = q.reshape(bs,h,w,1,q.shape[-1]).permute(0,3,4,1,2).squeeze(1) # B*(C+1)*H*W
            attns = torch.cat([attns,q.unsqueeze(2).repeat(1,1,attns.shape[2],1,1),depth_init.unsqueeze(2).repeat(1,1,attns.shape[2],1,1),depth_init.unsqueeze(2).repeat(1,1,attns.shape[2],1,1)],dim=1) 
            ###
            ###
            #print(kv.shape)
            # a,_,b = kv.shape
            # kv = kv.reshape(a,2*self.search_range,v-1,b) #(BHW)*(2r+1)*(v-1)*(C)
            # q = q.repeat(1,2*self.search_range,1).unsqueeze(-2) #(BHW)*(2r+1)*(1)*(C)
            # attns = torch.var(torch.cat([q,kv],dim=-2),dim=-2) # (BHW)*(2r+1)*C
        ###



        #attns = attns.reshape(bs,h,w,2*self.search_range,-1).permute(0,4,3,1,2) # B*C*(2r+1)*H*W
        #print(attns.shape)




            

        #print(attns.shape)
        # q = q.unsqueeze(2).repeat(1,1,2*self.search_range,1,1) # B*(C)*(2r+1)*H*W
        # depth_init = depth_init.unsqueeze(2).repeat(1,1,2*self.search_range,1,1)
        # attns = torch.cat([attns,q,depth_init],dim=1)# B*(C+nl*nh+1)*(2r+1)*H*W


        ### 初始设计，直接卷出depth
        # pred_depth = self.conv(q) # 
        # pred_depth_1 = q[:,-2:-1,:,:]
        # pred_depth = pred_depth * 0.1 + pred_depth_1 * 0.9
        ###

        ### 改进设计，卷出权重
        # pred_confidence = self.conv(q)
        # pred_depth = pred_confidence * mr_depth 
        # pred_depth = torch.sum(pred_depth,dim=1).unsqueeze(1)
        ###

        ### 改进设计1，利用attns卷出权重
        # pred_confidence = self.conv(attns).squeeze(1) # B*D*H*W 
        # pred_confidence = F.softmax(pred_confidence,dim=1) # B*D*H*W
        #print(attns.shape)
        pred_confidence_re = self.conv(attns) # B*(2r)*H*W
        pred_confidence = F.softmax(pred_confidence_re,dim=1)
        #print(pred_confidence[0,:,50,50])
        

        ###
        # pred_depth = pred_confidence * mr_depth
        # pred_depth = torch.sum(pred_depth,dim=1).unsqueeze(1)
        # with torch.no_grad():
        #     # photometric confidence
        #     pred_confidence_sum4 = 4 * F.avg_pool3d(F.pad(pred_confidence.unsqueeze(1), pad=(0, 0, 0, 0, 1, 2)), (4, 1, 1), stride=1, padding=0).squeeze(1)
        #     depth_index = depth_regression(pred_confidence, depth_values=torch.arange(self.search_range * 2, device=pred_confidence.device, dtype=torch.float)).long()
        #     depth_index = depth_index.clamp(min=0, max=self.search_range*2 - 1)
        #     photometric_confidence = torch.gather(pred_confidence_sum4, 1, depth_index.unsqueeze(1)).squeeze(1)
        # ##


        ###
        prob_max_indices = pred_confidence.max(1, keepdim=True)[1]  # B 1 H W
        pred_depth = torch.gather(mr_depth, 1, prob_max_indices)  # B 1 H W
        with torch.no_grad():
            photometric_confidence = pred_confidence.max(1)[0]  # B H W
            photometric_confidence = F.interpolate(photometric_confidence.unsqueeze(1), scale_factor=1, mode='bilinear', align_corners=True).squeeze(1)
        ##

        #pred_depth_1 = q[:,-1:,:,:]
        #pred_depth = pred_depth #*0.9 + pred_depth_1 * 0.1

        return pred_depth,photometric_confidence,mr_depth,pred_confidence_re # B*1*H*W





class BaseNetWrapper(BaseNet):
    def __init__(self, args, res=256, channel=64, range=None, interval=None,hl=None) -> None:
        super(BaseNetWrapper,self).__init__(args, res, channel, range, interval,hl)
        # if res == 128:
        #     c_conv = [96,128,128,128]
        #     c_deconv = [128,64,32]
        #     c_input = 96
        # elif res == 256:
        #     c_conv = [64,96,128,128]
        #     c_deconv = [128,64,32]
        #     c_input = 64
        # elif res == 512:
        #     c_conv = [48,64,64,96]
        #     c_deconv = [96,64,32]
        #     c_input = 48
        # elif res == 1024:
        #     c_conv = [32,48,64,64]
        #     c_deconv = [64,32,16]
        #     c_input = 32
        if res == args.multi_size[0]:
            # c_conv = [64,96,128,128]
            # c_deconv = [128,64,32]

            # c_conv = [128, 256, 512, 512]
            # c_deconv = [256,128,96]

            c_conv = [64, 96, 128, 160]
            c_deconv = [160,128,64]
            c_input = args.multi_level_feature_dimension[0] +2+ (args.searchranges[0]*2)*args.multi_head_nums[0]#*args.multi_layer_nums[0] 
            #c_input = args.multi_level_feature_dimension[0] +1+ args.multi_head_nums[0]*args.multi_layer_nums[0] 
            #c_input = args.multi_level_feature_dimension[0] +2+ (args.searchranges[0]*2)*8
        elif res == args.multi_size[1]:
            # c_conv = [32,48,64,64]
            # c_deconv = [64,32,16]

            # c_conv = [96, 128, 192, 256]
            # c_deconv = [192,128,72]

            c_conv = [32, 64, 96, 128]
            c_deconv = [128,96,48]
            c_input = args.multi_level_feature_dimension[1] +2+ (args.searchranges[1]*2)*args.multi_head_nums[1]#*args.multi_layer_nums[1]
            #c_input = args.multi_level_feature_dimension[1] +1+ args.multi_head_nums[1]*args.multi_layer_nums[1] 
            #c_input = args.multi_level_feature_dimension[1] +2+ (args.searchranges[1]*2)*8
        elif res == args.multi_size[2]:
            # c_conv = [16,24,24,32]
            # c_deconv = [32,16,8]

            # c_conv = [64, 96, 128, 192]
            # c_deconv = [96,72,32]

            c_conv = [24, 32, 64, 96]
            c_deconv = [96,48,16]
            c_input = args.multi_level_feature_dimension[2] +2+ (args.searchranges[2]*2)*args.multi_head_nums[2]#*args.multi_layer_nums[2]
            #c_input = args.multi_level_feature_dimension[2] +1+ args.multi_head_nums[2]*args.multi_layer_nums[2] 
            #c_input = args.multi_level_feature_dimension[2] +2+ (args.searchranges[2]*2)*8
        elif res == args.multi_size[3]:
            # c_conv = [16,24,24,32]
            # c_deconv = [32,16,8]

            # c_conv = [64, 96, 128, 192]
            # c_deconv = [96,72,32]

            c_conv = [16, 32, 64, 64]
            c_deconv = [64,48,16]
            c_input = args.multi_level_feature_dimension[3] +2+ (args.searchranges[3]*2)*args.multi_head_nums[3]#*args.multi_layer_nums[3]
            #c_input = args.multi_level_feature_dimension[3] +1+ args.multi_head_nums[3]*args.multi_layer_nums[3] 
            #c_input = args.multi_level_feature_dimension[2] +2+ (args.searchranges[2]*2)*8


        self.build_convs(c_conv,c_deconv,c_input)
    
    def forward(self,input):
        return self.get_pred(input)








class DECA_MVSNet(nn.Module):
    def __init__(self,opt):
        super(DECA_MVSNet,self).__init__()
        #self.load_size = 1024
        self.load_size = opt.load_size
        #self.multi_size = [128,256,512,1024]
        self.multi_size = opt.multi_size
        #self.res_level = 4
        self.res_level = opt.res_level
        #self.multi_level_feature_dimension = [96,64,48,32]
        self.multi_level_feature_dimension = opt.multi_level_feature_dimension
        #self.views = 3
        self.views = opt.view_num
        self.ml_search_ranges = opt.searchranges
        self.ml_search_intervals = opt.searchintervals
        self.multi_head_nums = opt.multi_head_nums
        self.multi_layer_nums = opt.multi_layer_nums

        #self.img_encoder = UNet(opt,fpn=True)
        self.img_encoder = FPN(base_channels=16)
        #self.img_encoder = FeatureNet(base_channels=self.multi_level_feature_dimension[-1])
          
        # encoder_layer = DeformableTransformerEncoderLayer(opt.d_model, opt.dim_feedforward,
        #                                                   opt.dropout, opt.activation,
        #                                                   opt.num_feature_levels, opt.nhead, opt.enc_n_points)
        # self.da_imgfeat_encoder = DeformableTransformerEncoder(encoder_layer, opt.num_encoder_layers)
        self.da_imgfeat_encoder = None
        # self.ffn = nn.Sequential(nn.Linear(opt.d_model,opt.d_model),nn.LayerNorm(opt.d_model))

        # self.level_embed =  nn.Parameter(torch.Tensor(opt.res_level, opt.d_model))

        # for i in range(self.res_level):
        #     self.add_module('pos_embd_l'+str(i),PositionEmbeddingLearned(opt.d_model//2,self.multi_size[i]))
        #     self.add_module('feat_proj_l'+str(i),nn.Sequential(nn.Conv2d(self.multi_level_feature_dimension[i],opt.d_model,kernel_size=3,stride=1,padding=1),nn.GroupNorm(8, opt.d_model),nn.LeakyReLU())) #为了把unet输出的不同channel统一为一个，方便msda输入。
        #     self.add_module('feat_projback_l'+str(i),nn.Sequential(nn.Conv2d(opt.d_model,self.multi_level_feature_dimension[i],kernel_size=3,stride=1,padding=1),nn.GroupNorm(8, self.multi_level_feature_dimension[i]),nn.LeakyReLU())) # 再把同一channel恢复为不同。

        for (res,r,interval,c,h,l) in zip(self.multi_size,self.ml_search_ranges,self.ml_search_intervals,self.multi_level_feature_dimension,self.multi_head_nums,self.multi_layer_nums):
            net = BaseNetWrapper(opt,res=res,channel=c,range=r,interval=interval,hl=[h,l])
            total_params = sum(p.numel() for p in net.parameters())
            print("params of basenet"+str(res)+':',total_params)
            setattr(self,'basenet'+str(res),net)
        
        init_net(self)   
    
    def prepare_multiscale_cam_params(self,R,t,K):
        '''
        R: B*V*3*3
        t: B*V*3
        K: B*V*3*3
        '''
        mlv_params = {}
        for res in self.multi_size:
            mlv_params[str(res)] = {}
            K_scaled = K / (self.multi_size[-1] / res)
            K_scaled[:,:,2,2] = 1
            mlv_params[str(res)]["R"] = R
            mlv_params[str(res)]["t"] = t
            mlv_params[str(res)]["K"] = K_scaled
            calib = torch.zeros(K.shape[0],K.shape[1],4,4).to(K.device)
            ex = torch.cat([R,t.unsqueeze(-1)],dim=-1)
            calib[:,:,:3,:] = torch.matmul(K_scaled,ex)
            calib[:,:,3,3] = 1
            mlv_params[str(res)]['proj_matrices'] = calib
        return mlv_params
    
    def prepare_multiscale_masks(self,mv_mask):
        '''
        mask: B*V*H*W
        '''
        #print(mv_mask.shape)
        mvl_mask = []
        for view in range(self.views):
            mask = mv_mask[:,view]
            ml_mask = []
            for res in self.multi_size:
                ml_mask.append(F.interpolate(mask.unsqueeze(0).float(),size=(res,res),mode='bilinear',align_corners=True).squeeze(1) > 0)
            mvl_mask.append(ml_mask)

        # mlv_mask = []
        # for l in range(self.res_level):
        #     same_level_mask = []
        #     for view in range(self.views):
        #         same_level_mask.append(mvl_mask[l][view])
        #     mlv_mask.append(same_level_mask)
            
        return mvl_mask # V*L*B*H*W 

    
    def filter(self,imgs):
        '''
        imgs: V*[B*3*H*W] or B*V*3*H*W
        '''
        mvl_feat_list = []
        view = len(imgs) 
        for vid in range(view):
            #print(imgs[vid].shape)
            feat = self.img_encoder(imgs[vid])
            # for i in range(self.res_level):
            #     feat[i] = self._modules['feat_proj_l'+str(i)](feat[i])  
            mvl_feat_list.append(feat)
        
        mlv_feat_list = []
        for l in range(len(mvl_feat_list[0])):
            same_level_feat = []
            for vid in range(view):
                same_level_feat.append(mvl_feat_list[vid][l])
            mlv_feat_list.append(same_level_feat)

        return mlv_feat_list # L*V*[B*C*H*W], 
    
    def get_pos_embed(self,x):
        '''
        x: V*L*B*C*H*W , V and L是list
        return : V*L*B*C*H*W , V and L是list
        记住,pos_embed只是feat的一种罢了,其形状必然和feat形状相同
        '''
        mvl_pos_embd_list = []
        for v in range(self.views):
            ml_pos_embd_list = []
            for i in range(self.res_level):
                pos = self._modules['pos_embd_l'+str(i)](x[v][i])
                ml_pos_embd_list.append(pos)
            mvl_pos_embd_list.append(ml_pos_embd_list)
        return mvl_pos_embd_list
    
    def get_valid_ratio(self, mask):
        B, H, W = mask.shape
        valid_H = torch.sum(mask[:, :, 0], 1) #我一直奇怪这个取反操作是不是有问题
        valid_W = torch.sum(mask[:, 0, :], 1)
        valid_ratio_h = valid_H.float() / H
        valid_ratio_w = valid_W.float() / W
        valid_ratio = torch.stack([valid_ratio_w, valid_ratio_h], -1) # b*1*2
        # valid_ratio = torch.stack([torch.ones(B,1),torch.ones(B,1)], -1).to(mask.device) # b*1*2  我的想法
        return valid_ratio


    def selfdeformable_attention(self,mvl_feat_list,mvl_mask_list):
        mvl_pos_embeds = self.get_pos_embed(mvl_feat_list)
        enhanced_mvl_feat_list = []
        for view in range(self.views):
            srcs = mvl_feat_list[view]
            masks = mvl_mask_list[view]
            pos_embeds = mvl_pos_embeds[view]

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
                lvl_pos_embed = pos_embed + self.level_embed[lvl].view(1, 1, -1)
                lvl_pos_embed_flatten.append(lvl_pos_embed)
                src_flatten.append(src)
                mask_flatten.append(mask)
            src_flatten = torch.cat(src_flatten, 1) # 必须不同level的特征维度相同，但与unet输出不匹配,为此只能改channel再改回去
            mask_flatten = torch.cat(mask_flatten, 1)
            lvl_pos_embed_flatten = torch.cat(lvl_pos_embed_flatten, 1)
            spatial_shapes = torch.as_tensor(spatial_shapes, dtype=torch.long, device=src_flatten.device)
            level_start_index = torch.cat((spatial_shapes.new_zeros((1, )), spatial_shapes.prod(1).cumsum(0)[:-1]))
            valid_ratios = torch.stack([self.get_valid_ratio(m) for m in masks], 1)

            srcs = self.da_imgfeat_encoder(src_flatten, spatial_shapes, level_start_index, valid_ratios, lvl_pos_embed_flatten, mask_flatten) # B*(hw++)*C
            srcs = self.ffn(srcs)
            #print("srcs from self da: ",src[:,100:120,16:32]) # 这里debug显示直接是空的，怪了
            split_size = [i**2 for i in self.multi_size]
            srcs = list(torch.split(srcs,split_size,dim=1)) # L*B*hw*C 其中L是list
            rs_srcs = [] # L*B*C*H*W
            for lvl,src in enumerate(srcs):
                bs,hw,C = src.shape
                src = src.permute(0,2,1).reshape(bs,C,int(np.sqrt(hw)),int(np.sqrt(hw))) # B*C*H*W
                src = self._modules['feat_projback_l'+str(lvl)](src)
                rs_srcs.append(src)
            enhanced_mvl_feat_list.append(rs_srcs) # V*L*B*C*H*W 其中V和L是list 

        en_mlv_feat_list = []
        for l in range(self.res_level):
            same_level_feat = []
            for view in range(self.views):
                same_level_feat.append(enhanced_mvl_feat_list[view][l].unsqueeze(0))
            same_level_feat = torch.cat(same_level_feat,dim=0) # V*B*C*H*W
            en_mlv_feat_list.append(same_level_feat)
        return en_mlv_feat_list  # L*V*B*C*H*W 
    
    def forward(self,inputs_dict):
        input_img = inputs_dict['input_img']
        # for img in input_img:
        #     print(img.shape)
        depth_init = inputs_dict['depth_init']
        mask = inputs_dict['mask']
        R = inputs_dict['R']
        t = inputs_dict['t']
        K = inputs_dict['K']


        mlv_cam_params = self.prepare_multiscale_cam_params(R,t,K)
        #mvl_mask = self.prepare_multiscale_masks(mask)
        mlv_feat = self.filter(input_img)
        #mlv_feat = self.selfdeformable_attention(mvl_feat,mvl_mask)
        #print(mlv_feat[0][0,:,32:48,100:120,100:120])  # 确定就是在这出现nan

        data = {}
        ml_depth_pred = []
        ml_depth_volume = []
        ml_confidence_volume = []
        for i in range(self.res_level):
            res = self.multi_size[i]
            h,w = mlv_feat[i][0].shape[-2:]
            depth_init = F.interpolate(depth_init,(h,w),mode='bilinear')
            if i != 0:
                #mr_depth = F.interpolate(mr_depth.unsqueeze(1),(mr_depth.shape[1],h,w),mode='trilinear').squeeze(1)
                data['depth_hyper'] = mr_depth
            #print("depth_init max and min: ",torch.max(depth_init),torch.min(depth_init))
            data['input_feat'] = mlv_feat[i]
            data['R'] = mlv_cam_params[str(self.multi_size[i])]['R']
            data['t'] = mlv_cam_params[str(self.multi_size[i])]['t']
            data['K'] = mlv_cam_params[str(self.multi_size[i])]['K']
            data['proj_matrices'] = mlv_cam_params[str(self.multi_size[i])]['proj_matrices']
            data['depth_init'] = depth_init
            basenet = getattr(self,'basenet'+str(res))
            depth_pred,confidence_map_pred,mr_depth,confidence_volume = basenet(data)
            depth_init = depth_pred
            ml_depth_pred.append(depth_pred)
            ml_depth_volume.append(mr_depth)
            ml_confidence_volume.append(confidence_volume)
            data = {}
        
        return {'depth': ml_depth_pred,
                "photometric_confidence":confidence_map_pred,
                'confidence_volume': ml_confidence_volume,
                'depth_volume': ml_depth_volume}


            



            
        

            
        
    

    
        


