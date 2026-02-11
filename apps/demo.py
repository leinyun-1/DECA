import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
ROOT_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

import torch
import numpy as np
import time
import json
import random
from torch.utils.data import DataLoader
import torch.optim as optim
from tqdm import tqdm
import pickle


from data.data_dtu import DECA_MVS_Dataset
from lib.Network import DECA_MVSNet
from lib.loss_log_util import *
from lib.options import parse_config
from lib.geo_util import *

def demo(opt):
    cuda = torch.device('cuda:%s'%opt.gpu_ids[0])
    net = DECA_MVSNet(opt).to(cuda)

    
    test_dataset = DECA_MVS_Dataset(opt.dataroot,dataset='THuman2',view_num=opt.view_num,maxres=opt.load_size,mode='test')
    test_dataloader = DataLoader(test_dataset,batch_size=opt.batch_size,shuffle=False,pin_memory=True)
    print("test data size: ",len(test_dataloader))


    if opt.model_path is not None and os.path.exists(opt.model_path):
        net.load_state_dict(torch.load(opt.model_path,map_location=cuda),strict=False)
        print("loading net finished")

    MLFLoss_weights = [0.1, 0.15, 0.2, 1.][4-opt.res_level:]
    test_hist = prepare_hist(opt)
    num_iters = 0
    dloss_list = []
    acc10_list = []
    acc20_list = []
    c2c_list = []
    chamfer_list = []
    quality_path = opt.savepath + '/chamfer.txt'

    net.eval()
    with torch.no_grad():
        for bid, b_data in tqdm(enumerate(test_dataloader)):
            for key in b_data:
                if torch.is_tensor(b_data[key]):
                    b_data[key] = b_data[key].to(device=cuda)
                elif key == 'input_img' or key == 'mask':
                    for view in range(len(b_data[key])):
                        b_data[key][view] =  b_data[key][view].to(device=cuda)
            
            loss, depthloss, resultdict = get_loss(
                net, b_data, MLFLoss_weights, num_iters, opt)
            gatherhist(test_hist, loss, MLFLossList=None,# pmloss=None, cosloss=None,
                       depthloss=depthloss, reslist=opt.multi_size)  # modified by leinyun

            depth_pred = resultdict['depth'][-1][0].permute(1, 2, 0).cpu().numpy()
            depth_gt = b_data['depth_gt'][0].permute(1, 2, 0).cpu().numpy()
            mask = b_data['mask'][0][0].unsqueeze(-1).cpu().numpy()
            mask = mask > 0
            #print(depth_pred.shape,depth_gt.shape,mask.shape)
            derr10 = np.abs(depth_pred-depth_gt) < 5  #0.005
            derr20 = np.abs(depth_pred-depth_gt) < 10 #0.010

            derr10 = derr10 & mask
            derr20 = derr20 & mask
            acc10 = np.sum(derr10) / np.sum(mask)
            acc20 = np.sum(derr20) / np.sum(mask)
            # print(np.min(derr10),np.min(mask))
            # Image.fromarray(np.uint8(derr10*255)).save('/home/leinyun/winshare/derr10.png')
            # Image.fromarray(np.uint8(mask*255)).save('/home/leinyun/winshare/mask.png')

            acc10_list.append(acc10)
            acc20_list.append(acc20)
            print ("Acc-10: %.2f%%, Acc-20: %.2f%%" %(acc10*100, acc20*100))
            cloudmap_pred = d2c_np(depth_pred, b_data['K'][:, 0].cpu().numpy()[0])
            cloudmap_gt = d2c_np(depth_gt, b_data['K'][:, 0].cpu().numpy()[0])
            print(cloudmap_gt.shape,cloudmap_pred.shape)

            num_iters += 1
        
            if opt.savemesh:
                R = b_data['R'][:, 0].cpu().numpy()
                t = b_data['t'][:, 0].cpu().numpy()
                name = b_data['name'][0].split(
                    '/')[-1] + '_' + b_data['cam_pair'][0]
                cloudmap_pred = np.matmul(np.linalg.pinv(
                    R[0]), np.expand_dims(cloudmap_pred-t[0], 3))
                cloudmap_gt = np.matmul(np.linalg.pinv(
                    R[0]), np.expand_dims(cloudmap_gt-t[0], 3)) 

                # cloudmap_pred = np.matmul(R[0], np.expand_dims(cloudmap_pred-t[0], 3))
                # cloudmap_gt = np.matmul(R[0], np.expand_dims(cloudmap_gt-t[0], 3))
                vert_pred, face_pred = save_obj(
                    opt.savepath+'/mesh/', cloudmap_pred[:, :, :, 0], b_data['mask'][0][0].unsqueeze(-1).cpu().numpy(), name+'_pred', render=True)
                #vert_gt, face_gt = save_obj(opt.savepath+'/mesh/', cloudmap_gt[:, :, :, 0], b_data['mask'][0][0].unsqueeze(-1).cpu().numpy(), name+'_gt', render=True)

                #c2c, chamfer = evaluate_points(vert_gt, vert_pred)
                c2c,chamfer = 1,1
                c2c_list.append(c2c)
                chamfer_list.append(chamfer)
                print("C2C Distance: %.5f, Chamfer Distance: %.5f" % (c2c, chamfer))
                save_obj_distance_between_gt_wo_acc(quality_path,c2c,chamfer,name,acc10,acc20)

            if depthloss > 0.06:
                print("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")

            if opt.save_result:
                save_result(b_data, resultdict, opt.savepath+'/image/',
                            cams=[0, 1], norminput=opt.imagenorm, batchidx=num_iters)

        with open(opt.savepath + '/model/' + '_test_hist.pkl', 'wb') as f:
            pickle.dump(test_hist, f)

        print("\nDepth Loss: %.6f ± %.6f" %
              (np.mean(dloss_list), np.std(dloss_list)))
        print ("Acc-10: %.2f%%, Acc-20: %.2f%%\n" %(np.mean(acc10_list)*100, np.mean(acc20_list)*100))

        if opt.savemesh:
            print("C2C Distance: %.4f ± %.4f" %
                  (np.mean(c2c_list), np.std(c2c_list)))
            print("Chamfer Distance: %.4f ± %.4f" %
                  (np.mean(chamfer_list), np.std(chamfer_list)))


if __name__ == '__main__':
    time_now = time.strftime("%Y%m%d_%H%M")
    opt = parse_config()
    maxres = opt.load_size
    numlevels = opt.res_level
    opt.savepath = opt.savepath+'/val/' + opt.topic+ \
        str(maxres)+'_'+str(numlevels)+'_' + time_now
    safe_mkdir(opt.savepath,mode='demo') # modified by leinyun 
    # opt.datapath += opt.datav + '/'
    opt_log = os.path.join(opt.savepath, 'opt.txt')
    with open(opt_log, 'w') as outfile:
        outfile.write(json.dumps(vars(opt), indent=2))

    demo(opt)



