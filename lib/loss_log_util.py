###
# 计算loss本是一件很简单的事，常常作为net的职责顺带和y一起输出了，但是有时我们需要
# 对输出和gt之间做各种各样的测量，并非简单地一种测量（如l2）。也就是
# loss计算“事多”的情况，因此将职责分离到本文件中。
###

import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np
import os
import cv2 as cv
from PIL import Image


def prepare_hist(args):
    train_hist = {}
    train_hist['loss'] = []
    train_hist['pmloss'] = []
    train_hist['cosloss'] = []
    train_hist['depthloss'] = []
    train_hist['flowloss'] = []
    for res in args.multi_size:
        train_hist[str(res)] = []
    for i in range(1,11):
        train_hist[str(i)]=[]
    for i in range(11,21):
        train_hist[str(i)]=[]
    return train_hist

def gatherhist(trainhist,loss,acc=None,MLFLossList=None,depthloss=None,reslist=[32,64,128,256]):
    trainhist['loss'].append(loss.item())
    if MLFLossList is not None:
        for (epe,res) in zip(MLFLossList,reslist):
            trainhist[str(res)].append(epe.item())
    if depthloss is not None:
        trainhist['depthloss'].append(depthloss.item())
    if acc is not None:
        trainhist['acc'].append(acc)


def _draw_loss(hist,mode,savepath,loss_type="loss",smooth=100,logf=None,loc='upper right'):
    loss = hist[loss_type]
    len1 = len(loss)
    y1 = np.array(loss)[:(len1//smooth)*smooth]
    x1 = np.array(range(0,len(y1),smooth))
    f1 = np.mean(np.array(y1).reshape(-1,smooth),axis=1)

    plt.ylabel(loss_type)
    if(mode=='train'):
        # plt.ylim(0,10)
        plt.xlabel('num_iters')
        plt.plot(x1,f1,label=loss_type+' of train_dataset',color='red',linewidth=1)
        plt.legend(loc=loc)
        plt.savefig(savepath+'/'+loss_type+"_train.png")  # abl '/'
        plt.close()
    elif(mode=='test'):
        x1 = (x1/smooth)*logf+1
        # plt.ylim(0,10)
        plt.xlabel('epoch')
        plt.plot(x1,f1,label=loss_type+' of test_dataset',color='red',linewidth=1)
        plt.legend(loc=loc)
        plt.savefig(savepath+'/'+loss_type+"_test.png") # abl '/'
        plt.close()
    return f1[-1]


def draw_mvhr_loss(hist,mode,savepath,smooth=100,logf=None):
    _draw_loss(hist,mode,savepath,loss_type="loss",smooth=smooth,logf=logf)
    if(mode=='train'):
        _draw_loss(hist,mode,savepath,loss_type="depthloss",smooth=smooth,logf=logf)
    elif(mode=='test'):
        return _draw_loss(hist,mode,savepath,loss_type="depthloss",smooth=smooth,logf=logf)



def safe_mkdir(root, mode="train"):
    if not os.path.isdir(root + '/'):
        os.mkdir(root + '/')
        
    if mode == "train":
        if not os.path.isdir(root + '/model/'):
            os.mkdir(root + '/model/')
    elif mode == "demo":
        if not os.path.isdir(root + '/mesh/'):
            os.mkdir(root + '/mesh/')
        if not os.path.isdir(root + '/depth/'):
            os.mkdir(root + '/depth/')
        if not os.path.isdir(root + '/feature3d/'):
            os.mkdir(root + '/feature3d/')
        if not os.path.isdir(root + '/model/'):
            os.mkdir(root + '/model')
        if not os.path.isdir(root  + '/image/'):  # added by leinyun
            os.mkdir(root + '/image/')
    else:
        raise NotImplementedError


def save_result(inputdict, resultdict, save_path, idx=0, cams=[0, 1], norminput=False, batchidx=0):
    name = inputdict['name']
    inputimg = inputdict['input_img']
    mask = inputdict['mask']
    # covis = inputdict['covis']
    depth_gt = inputdict['depth_gt']
    depth_init = inputdict['depth_init']
    
    depth_pred = resultdict['depth']

    K = inputdict['K']
    R = inputdict['R']
    t = inputdict['t']

    img0 = inputimg[idx, cams[0]].permute(1, 2, 0)
    mask = mask[idx].permute(1, 2, 0)

    # np.save(save_path + name[0].split('/')[-1] + '_'+inputdict['campair'][0].split('_')[0]+'_'
    #        'depth_init.npy', depth_pred[-1].detach().cpu().numpy())

    np.save(save_path + 'img' + str(cams[0]) + '_' + str(batchidx)+'.npy', img0.detach().cpu().numpy())
    np.save(save_path + 'img' + str(cams[0]) + '_' + name[0].split('/')[-1] + '.npy', img0.detach().cpu().numpy())
    np.save(save_path + 'K' + str(cams[0]) + '_' + str(batchidx) + '.npy', K[idx, cams[0]].detach().cpu().numpy())
    np.save(save_path + 'R' + str(cams[0]) + '_' + str(batchidx) + '.npy', R[idx, cams[0]].detach().cpu().numpy())
    np.save(save_path + 't' + str(cams[0]) + '_' + str(batchidx) + '.npy', t[idx, cams[0]].detach().cpu().numpy())

    np.save(save_path + 'depth_gt' + '_' + str(batchidx) + '.npy', depth_gt.detach().cpu().numpy())
    np.save(save_path + 'depth_pred' + '_' + str(batchidx) + '.npy', depth_pred[-1].detach().cpu().numpy())
    np.save(save_path + 'depth_init' + '_' + str(batchidx) + '.npy', depth_init[-1].detach().cpu().numpy())
    np.save(save_path + 'mask_' + str(cams[0]) + str(cams[1]) + '_' + str(batchidx) + '.npy', mask.detach().cpu().numpy())
    # np.save(save_path + name[0].split('/')[-1] + '_'+inputdict['campair'][0].split('_')[0] + '_mask.npy', mask.detach().cpu().numpy())
    
    mask = mask.detach().cpu().numpy()
    mask_img = np.ones([mask.shape[0], mask.shape[1], 3])
    mask_img[:, :, 0:1] = np.where(mask[:, :, 0:1] > 0, 255, 0)
    mask_img[:, :, 1:2] = np.where(mask[:, :, 0:1] > 0, 255, 0)
    mask_img[:, :, 2:3] = np.where(mask[:, :, 0:1] > 0, 255, 0)
    cv.imwrite(save_path + name[0].split('/')[-1] + '_'+inputdict['cam_pair'][0].split('_')[0] + '_covis.png', mask_img)


def save_samples(depth,path):
    save_path = os.path.join(path,'depth_pred.png')
    depth = depth / np.max(depth) * 255
    Image.fromarray(np.uint8(depth)).save(save_path)
    

####
####



def EPE(pred, gt, mask):
    if gt.shape != pred.shape:
        gt_scaled = F.interpolate(
            gt, pred.shape[2:4], mode='nearest')
        mask_scaled = F.interpolate(
            mask.type(gt.dtype), pred.shape[2:4], mode='nearest')
    else:
        gt_scaled = gt
        mask_scaled = mask
    error = torch.norm(pred-gt_scaled, p=2, dim=1,
                       keepdim=True)[mask_scaled > 0.].mean()
    #error = F.smooth_l1_loss(pred[mask_scaled>0], gt_scaled[mask_scaled>0], size_average=True)
    return error


def get_loss(G,input,MLFLoss_weights,numiters,trainargs):
    resultdict = G(input)
    #G.zero_grad()

    depth_pred=resultdict['depth'] # L*B*1*H*W  L是list
    #MLDepthloss=DepthLoss(input,depth_pred)
    MLDepthloss = CeLoss(input,resultdict)
    depth_loss = MLLoss(MLDepthloss,MLFLoss_weights)


    #smoothloss = smooth_loss(input['input_img'][0],depth_pred[-1][:,0],input['mask'][0])

    loss=0
    if(trainargs.gtdepthloss):
        loss += depth_loss*trainargs.gtlossw
    # if(trainargs.smoothloss):
    #     loss += smoothloss*trainargs.smoothlossw
    # normal_loss = NormalLoss(input, depth_pred[-1])
    # loss += normal_loss*200.

    # print(input['name'],input['campair'])
    #print(type(loss),type(MLDepthloss[0]),type(smoothloss))
    # print ("iter:%d, loss:%.5f, depthlossfirst:%.5f, depthlossmid:%.5f,depthlosslast:%.5f, smoothloss:%.5f  " %(
    #                     numiters,loss.item(),MLDepthloss[0].item(),MLDepthloss[0].item(),MLDepthloss[-1].item(),0))
    return loss, MLDepthloss[-1], resultdict

def MLLoss(loss_list, weight_list):
    loss_final = 0.
    for (loss, weight) in zip(loss_list, weight_list):
        loss_final += loss * weight
    return loss_final


def FlowLoss(input, result):
    flow_gt = input['flow_gt']
    mask = input['mask']
    losslist = []
    for flow_pred in result:
        loss_ = EPE(flow_pred, flow_gt[:,1,:,:,:], mask)
        losslist.append(loss_)
    return losslist


def DepthLoss(input, result):
    depth_gt = input['depth_gt'] # B*1*H*W
    mask = input['mask'][0].unsqueeze(1) # B*1*H*W

    # print(mask.shape)
    # save_img_path = '/home/leinyun/winshare/mask.png'
    # save_img = mask[0][0].detach().cpu().numpy()
    # #Image.fromarray(np.uint8(save_img[:,:,::-1])).save(save_img_path)
    # cv.imwrite(save_img_path,save_img)
    # exit(0)

    losslist = []
    for depth_pred in result:
        loss_ = EPE(depth_pred, depth_gt, mask)
        losslist.append(loss_)
    return losslist


def gradient_x(img):
    return img[:, :, :-1, :] - img[:, :, 1:, :]


def gradient_x_depth(depth):
    return depth[:,:-1,:]-depth[:,1:,:]


def gradient_y(img):
    return img[:, :, :,:-1] - img[:, :, :, 1:]


def gradient_y_depth(depth):
    return depth[:,:,:-1]-depth[:,:,1:]


def smooth_loss(ref_color,depth_est,mask):
    ref_color_dx=gradient_x(ref_color)
    ref_color_dy=gradient_y(ref_color)
    depth_dx=gradient_x_depth(depth_est)
    depth_dy=gradient_y_depth(depth_est)
    weight_x=torch.exp(-torch.mean(torch.abs(ref_color_dx),1))
    weight_y=torch.exp(-torch.mean(torch.abs(ref_color_dy),1))
    smooth_x=depth_dx*weight_x
    smooth_y=depth_dy*weight_y
    loss_s=torch.mean(torch.abs(smooth_x)[mask[:,1:,:]>0])+torch.mean(torch.abs(smooth_y)[mask[:,:,1:]>0])

    ref_color_d2x=gradient_x(ref_color_dx)
    ref_color_d2y=gradient_y(ref_color_dy)
    depth_d2x = gradient_x_depth(depth_dx)
    depth_d2y = gradient_y_depth(depth_dy)

    weight_x2=torch.exp(-torch.mean(torch.abs(ref_color_d2x),1))
    weight_y2=torch.exp(-torch.mean(torch.abs(ref_color_d2y),1))

    smooth_x2=depth_d2x*weight_x2
    smooth_y2=depth_d2y*weight_y2

    loss_s+=torch.mean(torch.abs(smooth_x2)[mask[:,1:-1,:]>0])+torch.mean(torch.abs(smooth_y2)[mask[:,:,1:-1]>0])

    return loss_s


def save_obj_distance_between_gt_wo_acc(dis,ctc,chamfer,name,acc10,acc20):

    with open(dis,'a') as f:
        f.write('%s: %.6f ,%.6f ,%.6f ,%.6f\n' %(name,acc10,acc20,ctc,chamfer))


def CeLoss(input_dict,result_dict):
    ml_depth_pred = result_dict['depth']    # L*[B*1*H*W]
    ml_confidence_volume = result_dict['confidence_volume']  # L*[B*D*H*W]
    ml_depth_volume = result_dict['depth_volume'] #L*[B*D*H*W]
    depth_gt_last = input_dict['depth_gt'] # B*1*H*W
    mask_last = input_dict['mask'][0] # B*H*W
    mask_last = mask_last.to(dtype=torch.float32)
    ml_celoss = []

    for depth_pred,confidence_volume,depth_volume in zip(ml_depth_pred,ml_confidence_volume,ml_depth_volume):
            h,w = confidence_volume.shape[-2:]
            depth_gt = F.interpolate(depth_gt_last,(h,w),mode='nearest').squeeze(1)
            mask = F.interpolate(mask_last.unsqueeze(1),(h,w),mode='bilinear').squeeze(1)
            depth_values = depth_volume
            prob_volume_pre = confidence_volume
            # depth_gt = depth_gt_ms[stage_key]
            # depth_values = stage_inputs["depth_values"]  # (b, d, h, w)
            # prob_volume_pre = stage_inputs["prob_volume_pre"].to(torch.float32)
            # mask = mask_ms[stage_key]
            mask = (mask > 0.5).to(torch.float32)

            depth_gt = depth_gt.unsqueeze(1)
            depth_gt_volume = depth_gt.expand_as(depth_values)  # (b, d, h, w)
            # inverse depth, depth从大到小变为从小到大
            inverse_depth = 1
            if inverse_depth:  # and stage_key == 'stage1' all stages should be reversed
                depth_values = torch.flip(depth_values, dims=[1])
                prob_volume_pre = torch.flip(prob_volume_pre, dims=[1])
            intervals = torch.abs(depth_values[:, 1:] - depth_values[:, :-1]) / 2  # [b,d-1,h,w]
            intervals = torch.cat([intervals, intervals[:, -1:]], dim=1)  # [b,d,h,w]
            min_depth_values = depth_values[:, 0:1] - intervals[:, 0:1, ]
            max_depth_values = depth_values[:, -1:] + intervals[:, -1:]
            depth_values_right = depth_values + intervals
            out_of_range_left = (depth_gt < min_depth_values).to(torch.float32)
            out_of_range_right = (depth_gt > max_depth_values).to(torch.float32)
            out_of_range_mask = torch.clamp(out_of_range_left + out_of_range_right, 0, 1)
            in_range_mask = 1 - out_of_range_mask
            final_mask = in_range_mask.squeeze(1) * mask
            gt_index_volume = (depth_values_right <= depth_gt_volume).to(torch.float32).sum(dim=1, keepdims=True).to(torch.long)
            gt_index_volume = torch.clamp_max(gt_index_volume, max=depth_values.shape[1] - 1).squeeze(1)

            # mask:[B,H,W], prob:[B,D,H,W], gtd:[B,H,W]
            final_mask = final_mask.to(torch.bool)
            gt_index_volume = gt_index_volume[final_mask]  # [N,]
            prob_volume_pre = prob_volume_pre.permute(0, 2, 3, 1)[final_mask, :]  # [B,H,W,D]->[N,D]
            depth_loss = F.cross_entropy(prob_volume_pre, gt_index_volume, reduction='mean')
            ml_celoss.append(depth_loss)
        
    return ml_celoss
