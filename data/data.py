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

        img = np.zeros([self.view_num,maxres,maxres,3])
        mask = np.zeros([self.view_num,maxres,maxres])
        R = np.zeros([self.view_num,3,3])
        t = np.zeros([self.view_num,3])
        K = np.zeros([self.view_num,3,3])
        Rt0toN = torch.zeros([1,self.view_num,4,4])
   
        for i in range(self.view_num):
            img[i] = cv.resize(cv.imread(self.datapath+'image/'+imgn+'_'+str(campair[i])+'.png'),(self.maxres,self.maxres))
            mask[i] = cv.resize(cv.imread(self.datapath+'mask/'+imgn+'_'+str(campair[i])+'_mask.png',cv.IMREAD_GRAYSCALE),(self.maxres,self.maxres),interpolation = cv.INTER_NEAREST)
            R[i] = self.camparam[imgn + '_' + str(campair[i])]['R']
            t[i] = self.camparam[imgn + '_' + str(campair[i])]['t'] / self.ratio 
            K[i] = self.camparam[imgn + '_' + str(campair[i])]['K']
        

        
        R = torch.from_numpy(R).type(torch.float32)
        t = torch.from_numpy(t).type(torch.float32)
        K = torch.from_numpy(K).type(torch.float32)
        K[:,:2,:] = K[:,:2,:] * 0.5  # 数据集是1024，读取时下采样到512
        
        ### added by leinyun taichi的K定义问题
        K[:,1,:] = -K[:,1,:]
        K[:,1,2] += self.maxres


        if self.dataset == 'THuman2':
            depth = cv.resize(cv.imread(self.datapath+'depth/'+imgn+'_'+str(campair[0])+'_depth.png',-1),(self.maxres,self.maxres),interpolation = cv.INTER_NEAREST)[None,:,:]
            depth_np = depth / 10000.
        else:
            raise NotImplementedError
        depth = torch.from_numpy(depth_np).type(torch.float32)
        
        for i in range(1,self.view_num):
            Rt0toN[0,i] = getrelRT(R[0:1],t[0:1],R[i:i+1],t[i:i+1])

        # mask = cv.imread(self.datapath+'mask/'+imgn+'_'+str(campair[0])+'_mask.png',cv.IMREAD_GRAYSCALE)
        #mask = torch.from_numpy(mask).unsqueeze(0).type(torch.float32)

        if self.use_init:
            #print(self.datapath+'depth_init/'+imgn+'_'+str(campair[0])+'_depth_init.png') ## added by leinyun for debug
            depth_init = cv.resize(cv.imread(self.datapath+'depth_init/'+imgn+'_'+str(campair[0])+'_depth_init.png',-1),(self.maxres,self.maxres),interpolation = cv.INTER_NEAREST)[None,:,:]
            depth_init = depth_init / 10000.
            depth_init = torch.from_numpy(depth_init).type(torch.float32)

            mask_init = depth_init > 1e-3
            depth_init_mean = depth_init[mask_init > 0].mean()
            depth_init = torch.where(mask_init>0,depth_init,depth_init_mean) # 保证搜索起点在均值左右

        cam = str(campair[0])
        for i in range(1,self.view_num):
            cam = cam + '_' + str(campair[i])

        img = torch.from_numpy(img.transpose(0,3,1,2)/255.).type(torch.float32)
        mask = torch.from_numpy(mask).type(torch.float32)

        return {
            'input_img':img, 
            'depth_init':depth_init, 
            'depth_gt': depth, 
            'mask':mask, 
            'R':R, 
            't':t, 
            'K':K, 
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
        img_list += imgs*views.shape[1]
        views = np.tile(views,(len(imgs),1,1)).transpose(1,0,2).reshape(-1,self.view_num)
        viewpairs.append(views)
        viewpairs = np.concatenate(viewpairs,0)
        
        return img_list, camparam_dict, viewpairs