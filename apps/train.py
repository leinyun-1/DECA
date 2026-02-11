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
from lib.geo_util import *
from lib.options import parse_config



def train(opt):
    np.random.seed(int(time.time()))
    random.seed(int(time.time()))
    torch.manual_seed(int(time.time()))

    cuda = torch.device('cuda:%s'%opt.gpu_ids[0])

    trainhist = prepare_hist(opt)
    testhist = prepare_hist(opt)

    net = DECA_MVSNet(opt).to(cuda)
    train_dataset = DECA_MVS_Dataset(opt.dataroot,dataset='THuman2',view_num=opt.view_num,maxres=opt.load_size,mode='train')
    test_dataset = DECA_MVS_Dataset(opt.dataroot,dataset='THuman2',view_num=opt.view_num,maxres=opt.load_size,mode='val')
    train_dataloader = DataLoader(train_dataset,batch_size=opt.batch_size,shuffle=True,num_workers=opt.num_threads,pin_memory=True)
    test_dataloader = DataLoader(test_dataset,batch_size=opt.batch_size,shuffle=False,pin_memory=True)
    print("train data size: ",len(train_dataloader))
    print("test data size: ",len(test_dataloader))
    train_size = len(train_dataloader)

    if opt.model_path is not None and os.path.exists(opt.model_path):
        net.load_state_dict(torch.load(opt.model_path,map_location=cuda),strict=False)
        print("loading net finished")

    optimizer = optim.Adam(net.parameters(),lr=opt.learning_rate,betas=(0.9,0.99))

    print("training start")
    print(str(opt.num_epoch)+"epochs will be taken for training")




    min_loss = 100000.
    num_iters = opt.start_iter
    #MLFLoss_weights = [0.1,0.15,0.2,1.][4-len(opt.multi_size):]
    MLFLoss_weights = [1,1,1,1][4-len(opt.multi_size):]  # 0624启用
    best_epoch = 0

    for epoch in range(opt.num_epoch):
        with open(opt.savepath+"/log.txt","a") as f:
            f.write("\n[epoch:"+str(epoch)+"]\n")

        for bid,b_data in tqdm(enumerate(train_dataloader)):
            net.train()
            optimizer.zero_grad()
            iter_start_time = time.time()

            for key in b_data:
                if torch.is_tensor(b_data[key]):
                    b_data[key] = b_data[key].to(device=cuda)
                elif key == 'input_img' or key == 'mask':
                    for view in range(len(b_data[key])):
                        b_data[key][view] =  b_data[key][view].to(device=cuda)

                # if key == 'depth_gt':
                #     print("depth_gt max: ",torch.max(b_data[key]),"depth_gt min: ",torch.min(b_data[key]))
            
            loss,depthloss,result = get_loss(net,b_data,MLFLoss_weights,num_iters,opt)

            loss.backward()   
            optimizer.step()

            iter_net_time = time.time()
            #print('iter_time: '+str(iter_net_time-iter_start_time))
            print ("iter:%d/%d, epoch:%d, depthlosslast:%.5f, per_iter_time:%.5f" %(
                    bid,train_size,epoch,depthloss.item(),iter_net_time-iter_start_time))


            gatherhist(trainhist,loss,depthloss=depthloss,reslist=opt.multi_size)
            
            if depthloss > 0.08:
                with open(opt.savepath+"/log.txt","a") as f:
                    f.write("[depthloss > 0.08] itr["+str(num_iters)+'] depthloss:'+str(depthloss.item())+', '+str(b_data['name'])+'\n')

            num_iters += 1
            if bid % 20 == 0:
                #save_samples(result['depth'][-1][0,0].detach().cpu().numpy(),opt.savepath)
                depth_pred = result['depth'][-1][0].permute(1, 2, 0).detach().cpu().numpy()
                mask = b_data['mask'][0][0:1].permute(1, 2, 0).detach().cpu().numpy()
                depth_pred = depth_pred * mask
                cloudmap_pred = d2c_np(depth_pred, b_data['K'][:, 0].cpu().numpy()[0])
                cloudmap_pred = cloudmap_pred.reshape(-1,3)
                save_ply(cloudmap_pred,opt.savepath+'/depth_pred.ply')
                depth_gt = b_data['depth_gt'][0].permute(1, 2, 0).detach().cpu().numpy()
                depth_gt = depth_gt * mask
                cloudmap_gt = d2c_np(depth_gt, b_data['K'][:, 0].cpu().numpy()[0])
                cloudmap_gt = cloudmap_gt.reshape(-1,3)
                save_ply(cloudmap_gt,opt.savepath+'/depth_gt.ply')
                # R = b_data['R'][:, 0].cpu().numpy()
                # t = b_data['t'][:, 0].cpu().numpy()
                # cloudmap_pred = np.matmul(np.linalg.pinv(R[0]), np.expand_dims(cloudmap_pred-t[0], 3))
                # save_obj(opt.savepath+'/', cloudmap_pred[:, :, :, 0], b_data['mask'][0][0].unsqueeze(-1).cpu().numpy(), 'depth_pred', render=True)
    
        draw_mvhr_loss(trainhist,'train',opt.savepath,5)

        if (epoch % opt.log_freq == 0):
            net.eval()
            with torch.no_grad():
                for bid, b_data in tqdm(enumerate(test_dataloader)):
                    for key in b_data:
                        if torch.is_tensor(b_data[key]):
                            b_data[key] = b_data[key].to(device=cuda)
                        elif key == 'input_img' or key == 'mask':
                            for view in range(len(b_data[key])):  # mask 有时是单图
                                b_data[key][view] =  b_data[key][view].to(device=cuda)
                    
                    loss,depthloss,_ = get_loss(net,b_data,MLFLoss_weights,num_iters,opt)
                    gatherhist(testhist,loss,depthloss=depthloss,reslist=opt.multi_size)

            this_loss = draw_mvhr_loss(testhist,'test',opt.savepath, int(len(test_dataloader)),opt.log_freq)
            if this_loss < min_loss:
                min_loss = this_loss
                best_epoch = epoch
                torch.save(net.state_dict(),opt.savepath+'best_gen_param.pkl')

            torch.save(net.state_dict(),opt.savepath+'/model/'+str(epoch)+'_gen_param.pkl')
            print("saved params")

            with open(opt.savepath+"/log.txt","a") as f:
                f.write("Test Depth Loss: "+str(this_loss)+'\n')
                f.write("Best Epoch Now: "+str(best_epoch)+" , MinTest Loss: "+str(min_loss)+"\n")
            with open(opt.savepath+'/model/'+'train_hist.pkl', 'wb') as f:
                pickle.dump(trainhist, f)
            with open(opt.savepath+'/model/'+'test_hist.pkl', 'wb') as f:
                pickle.dump(testhist, f)  
        
        # if epoch % 7 == 6 :
        #     opt.learning_rate = opt.learning_rate * 0.2
        #     for param_group in optimizer.param_groups: 
        #         param_group['lr'] = opt.learning_rate    #多次训练在epoch6处表现出loss反常，使我怀疑。

        with open(opt.savepath+"/log.txt","a") as f:
            f.write("\nBest Epoch: "+str(best_epoch)+" , MinTest Loss: "+str(min_loss)+"\n")

if __name__ == '__main__':
    opt = parse_config()
    time_now = time.strftime("%Y%m%d_%H%M")
    load_size = opt.load_size
    res_level = opt.res_level
    topic = opt.topic

    opt.savepath = opt.savepath + '/'+str(topic)+'_'+ str(load_size) + '_'+ str(res_level)+ '_' + time_now 
    safe_mkdir(opt.savepath)

    opt_log = os.path.join(opt.savepath,'opt.txt')
    with open(opt_log, 'w') as outfile:
        outfile.write(json.dumps(vars(opt), indent=2))

    train(opt)

            
            
            

    