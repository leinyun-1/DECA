import pickle
import cv2 as cv
import numpy as np
from glob import glob
from os.path import *

import torch 
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from lib.geo_util import *


ratio_dict = {"THuman2": 1.,}
factor = 32  #要确保下采样4倍后还是8的倍数，因此最小得是32倍数


class DECA_MVS_Dataset(Dataset):
    def __init__(self, datapath, dataset, view_num=3, maxres=512, maximum_data=200000, mode='train', use_init=True):
        self.maxres = maxres
        self.dataset = dataset
        self.datapath = datapath
        self.view_num = view_num
        self.mode = mode
        imglist,camparam,pairs = self.read_file()
        self.imglist = imglist[:min(maximum_data,len(imglist))]
        self.camparam = camparam
        self.viewpairs = pairs
        self.ratio = ratio_dict[self.dataset]
        self.use_init = use_init
        self.len = len(self.imglist)

    def __getitem__(self,i):
        index = i % self.len
        imgn = self.imglist[index]
        campair = self.viewpairs[index]
        maxres = self.maxres

        # img = np.zeros([self.view_num,maxres,maxres,3])
        # mask = np.zeros([self.view_num,maxres,maxres])
        # R = np.zeros([self.view_num,3,3])
        # t = np.zeros([self.view_num,3])
        # K = np.zeros([self.view_num,3,3])
        # Rt0toN = torch.zeros([1,self.view_num,4,4])
        mv_img = []
        mv_mask = [] 
        mv_R =np.zeros([self.view_num,3,3])
        mv_t = np.zeros([self.view_num,3])
        mv_K = np.zeros([self.view_num,3,3])

        x = np.random.randint(0,512)
        y = np.random.randint(0,512)   # 完全任意的crop，尝试
        w = 512
        h = 512
   
        for vid in range(self.view_num):
            img = cv.resize(cv.imread(self.datapath+'image/'+imgn+'_'+str(campair[vid])+'.png'),(self.maxres,self.maxres))
            mask = cv.resize(cv.imread(self.datapath+'mask/'+imgn+'_'+str(campair[vid])+'_mask.png',cv.IMREAD_GRAYSCALE),(self.maxres,self.maxres),interpolation = cv.INTER_NEAREST)
            R = self.camparam[imgn + '_' + str(campair[vid])]['R'][0]
            t = self.camparam[imgn + '_' + str(campair[vid])]['t'][0] / self.ratio 
            K = self.camparam[imgn + '_' + str(campair[vid])]['K'][0]
            R,t,K = np.copy(R),np.copy(t),np.copy(K)
            K[:2,:] = K[:2,:] * (self.maxres/1024)  # 数据集是1024，读取时下采样到maxres
            ##
            K[1,:] = -K[1,:]
            K[1,2] += self.maxres
            ##

            # if vid == 0:
            #     depth = cv.resize(cv.imread(self.datapath+'depth/'+imgn+'_'+str(campair[0])+'_depth.png',-1),(self.maxres,self.maxres),interpolation = cv.INTER_NEAREST)
            #     depth_np = depth / 10000.
            #     depth = torch.from_numpy(depth_np).type(torch.float32)

            #     depth_init = cv.resize(cv.imread(self.datapath+'depth_init/'+imgn+'_'+str(campair[0])+'_depth_init.png',-1),(self.maxres,self.maxres),interpolation = cv.INTER_NEAREST)
            #     depth_init = depth_init / 10000.
            #     depth_init = torch.from_numpy(depth_init).type(torch.float32)
            #     mask_init = depth_init > 1e-3
            #     depth_init_mean = depth_init[mask_init > 0].mean()
            #     depth_init = torch.where(mask_init>0,depth_init,depth_init_mean) # 保证搜索起点在均值左右

            #     render_list = [img,mask,depth,depth_init]

            # else:
            render_list = [img,mask]

            #if vid == 0:
                # mask = render_list[1]
                # contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
                # bounding_boxes = [cv.boundingRect(contour) for contour in contours]

                # for box in bounding_boxes:
                #     if box[2]>64:
                #         bounding_box = box
                #         break

                # x, y, w, h = bounding_box
                # w = (w//factor+1) * factor
                # h = (h//factor+1) * factor
                # if x < 512:
                #     x = np.random.randint(x,512)
                # else:
                #     x = np.random.randint(x-512,512)
                # if y < 512:
                #     y = np.random.randint(y,512)   #根据经验，xy会在左上角，而xy最大值在中心。
                # else:
                #     y = np.random.randint(y-512,512)

                #print("h: ",h,"w: ",w,"y: ",y)
                
            # if self.mode == 'train' or self.mode=='test':
            #     for j,render in enumerate(render_list):
            #         render_list[j] = render[y:y+h,x:x+w]  # h w 是放大了的，因此y+h 和 x+w 可能越过图像边界
            #     K[0,-1] = K[0,-1] - x
            #     K[1,-1] = K[1,-1] - y

            # if vid == 0:
            #     img,mask,depth,depth_init = render_list
            #     depth = depth.unsqueeze(0)
            #     depth_init = depth_init.unsqueeze(0)
            # else:
            img,mask = render_list
            
            #print(img.shape)
            mv_img.append(torch.from_numpy(img.transpose(2,0,1)/255.).type(torch.float32).clone())
            mv_mask.append(torch.from_numpy(mask).type(torch.float32).clone())

            mv_R[vid] = np.copy(R)
            mv_K[vid] = np.copy(K)
            mv_t[vid] = np.copy(t)





        depth = cv.resize(cv.imread(self.datapath+'depth/'+imgn+'_'+str(campair[0])+'_depth.png',-1),(self.maxres,self.maxres),interpolation = cv.INTER_NEAREST)
        depth_np = depth / 10000.
        depth = torch.from_numpy(depth_np).type(torch.float32)
        #depth = depth[y:y+h,x:x+w]
        depth = depth.unsqueeze(0)

        depth_init = cv.resize(cv.imread(self.datapath+'depth_init/'+imgn+'_'+str(campair[0])+'_depth_init.png',-1),(self.maxres,self.maxres),interpolation = cv.INTER_NEAREST)
        depth_init = depth_init / 10000.
        depth_init = torch.from_numpy(depth_init).type(torch.float32)
        mask_init = depth_init > 1e-3
        depth_init_mean = depth_init[mask_init > 0].mean()
        depth_init = torch.where(mask_init>0,depth_init,depth_init_mean) # 保证搜索起点在均值左右
        #depth_init = depth_init[y:y+h,x:x+w]
        depth_init = depth_init.unsqueeze(0)



      
        mv_R = torch.from_numpy(mv_R).type(torch.float32)
        mv_t = torch.from_numpy(mv_t).type(torch.float32)
        mv_K = torch.from_numpy(mv_K).type(torch.float32)

        

        
        cam = str(campair[0])
        for i in range(1,self.view_num):
            cam = cam + '_' + str(campair[i])


        return {
            'input_img':mv_img, 
            'depth_init':depth_init, 
            'depth_gt': depth, 
            'mask':mv_mask, 
            'R':mv_R, 
            't':mv_t, 
            'K':mv_K, 
            'name':imgn, 
            'cam_pair':cam}

    def __len__(self):
        return len(self.imglist)

    def readview(self,path):
        view = []
        lines = open(path).readlines()
        for line in lines:
            a = line.split('\n')[0].split(',')
            view.append(a)
        return view

    def readimgs(self,path):
        imgs = []
        lines = open(path).readlines()
        lines = [line.split('\n')[0] for line in lines]
        return lines

    def read_file(self):
        img_list = []
        camparam_dict = {}
        viewpairs= []
        imgs = self.readimgs(self.datapath+'/'+self.mode+'.txt')
        param = pickle.load(open(self.datapath+'/ProjParams.pkl','rb'),encoding='iso-8859-1')
        #param = pickle.load(open('/home/leinyun/code/MVSPIFu_learn/experiments'+'/ProjParams.pkl','rb'),encoding='iso-8859-1')  ## added by leinyun at 0605 for right ProjParams with scale and offset
        for (k,v) in param.items():
            camparam_dict[k] = v

        views = np.array(self.readview(self.datapath+'/views'+str(self.view_num)+'.txt'))[None,:,:]
        #views = np.array(self.readview('/home/leinyun/code/DECA-mvs/data/views'+str(self.view_num)+'.txt'))[None,:,:]
        img_list += imgs*views.shape[1]
        views = np.tile(views,(len(imgs),1,1)).transpose(1,0,2).reshape(-1,self.view_num)
        viewpairs.append(views)
        viewpairs = np.concatenate(viewpairs,0)
        
        return img_list, camparam_dict, viewpairs