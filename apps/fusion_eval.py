import argparse
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
ROOT_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

import torch
import torch.nn as nn
import torch.nn.parallel
import torch.backends.cudnn as cudnn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.autograd import Variable
import torch.nn.functional as F
import numpy as np
import time
import cv2
from plyfile import PlyData, PlyElement
from PIL import Image
import pickle
import re
from data.data_dtu import DECA_MVS_Dataset as MVSDataset
from lib.Network import DECA_MVSNet as MVSNet
from lib.options import parse_config


cudnn.benchmark = True

parser = argparse.ArgumentParser(description='Predict depth, filter, and fuse. May be different from the original implementation')
parser.add_argument('--model', default='mvsnet', help='select model')

parser.add_argument('--dataset', default='dtu_yao_eval', help='select dataset')
parser.add_argument('--testpath', help='testing data path')
parser.add_argument('--testlist', help='testing scan list')

parser.add_argument('--batch_size', type=int, default=1, help='testing batch size')
parser.add_argument('--numdepth', type=int, default=192, help='the number of depth values')
parser.add_argument('--interval_scale', type=float, default=1.06, help='the depth interval scale')

parser.add_argument('--loadckpt', default=None, help='load a specific checkpoint')
parser.add_argument('--outdir', default='./outputs', help='output dir')
parser.add_argument('--display', action='store_true', help='display depth images and masks')

# parse arguments and check
# opt = parser.parse_opt()
# print("argv:", sys.argv[1:])



# read intrinsics and extrinsics
def read_camera_parameters(scan,ref_view,camparam_dict):
    R = camparam_dict[scan + '_' + str(ref_view)]['R'][0]
    t = camparam_dict[scan + '_' + str(ref_view)]['t'][0] 
    K = camparam_dict[scan + '_' + str(ref_view)]['K'][0]



    intrinsics = np.zeros((3,3))
    extrinsics = np.zeros((4,4))

    intrinsics = np.copy(K)
    extrinsics[:3,:3] = np.copy(R)
    extrinsics[:3,3] = np.copy(t)
    extrinsics[3,3] = 1

    intrinsics[:2,:] = intrinsics[:2,:] * (1024/1024)  # 数据集是1024，读取时下采样到maxres
    ##
    intrinsics[1,:] = -intrinsics[1,:]
    intrinsics[1,2] += 1024


    return intrinsics,extrinsics

def read_camera_parameters_dtu(filename):
    with open(filename) as f:
        lines = f.readlines()
        lines = [line.rstrip() for line in lines]
    # extrinsics: line [1,5), 4x4 matrix
    extrinsics = np.fromstring(' '.join(lines[1:5]), dtype=np.float32, sep=' ').reshape((4, 4))
    # intrinsics: line [7-10), 3x3 matrix
    intrinsics = np.fromstring(' '.join(lines[7:10]), dtype=np.float32, sep=' ').reshape((3, 3))
    # TODO: assume the feature is 1/4 of the original image size
    intrinsics[0, :] /= (1600/w)
    intrinsics[1, :] /= (1200/h) 
    return intrinsics, extrinsics


# read an image
def read_img(filename):
    img = Image.open(filename)
    # scale 0~255 to 0~1
    img = img.resize((w,h),Image.BILINEAR)
    np_img = np.array(img, dtype=np.float32) / 255.
    return np_img[:-48,:-64]


# read a binary mask
def read_mask(filename):
    return read_img(filename) > 0.5


# save a binary mask
def save_mask(filename, mask):
    assert mask.dtype == bool
    mask = mask.astype(np.uint8) * 255
    Image.fromarray(mask).save(filename)


# read a pair file, [(ref_view1, [src_view1-1, ...]), (ref_view2, [src_view2-1, ...]), ...]
def read_pair_file(filename):
    data = []
    with open(filename) as f:
        num_viewpoint = int(f.readline())
        # 49 viewpoints
        for view_idx in range(num_viewpoint):
            ref_view = int(f.readline().rstrip())
            src_views = [int(x) for x in f.readline().rstrip().split()[1::2]]
            data.append((ref_view, src_views))
    return data


# run MVS model to save depth maps and confidence maps
def save_depth(opt):
    cuda = torch.device('cuda:%s'%opt.gpu_ids[0])
    # dataset, dataloader
    test_dataset = MVSDataset(opt.dataroot,dataset='THuman2',view_num=opt.view_num,maxres=opt.load_size,mode='test')
    TestImgLoader = DataLoader(test_dataset, opt.batch_size, shuffle=False, num_workers=4, drop_last=False)

    # model
    model = MVSNet(opt).to(cuda)
    #model = nn.DataParallel(model) # 应对多GPU情况

    # load checkpoint file specified by opt.loadckpt
    print("loading model {}".format(opt.model_path))
    state_dict = torch.load(opt.model_path,map_location=cuda)
    model.load_state_dict(state_dict,strict=False)
    model.eval()

    with torch.no_grad():
        # for batch_idx, sample in enumerate(TestImgLoader):  # for 0418
        #     sample_cuda = tocuda(sample,cuda)
        #     outputs = model(sample_cuda)
        #     outputs = tensor2numpy(outputs)
        #     del sample_cuda
        #     print('Iter {}/{}'.format(batch_idx, len(TestImgLoader)))
        #     filenames = sample["name"]
        #     cams = sample["cam_pair"]

        #     # save depth maps and confidence maps
        #     for filename,cam, depth_est, photometric_confidence,mask in zip(filenames,cams, outputs["depth"][-1],
        #                                                            outputs["photometric_confidence"],sample['mask'][0].cpu().numpy()):
        #         cam = cam.split('_')[0]
        #         depth_filename = os.path.join(opt.savepath, filename, 'depth_est',cam+'.pfm')
        #         confidence_filename = os.path.join(opt.savepath, filename, 'confidence',cam+'.pfm')
        #         os.makedirs(depth_filename.rsplit('/', 1)[0], exist_ok=True)
        #         os.makedirs(confidence_filename.rsplit('/', 1)[0], exist_ok=True)
        #         # save depth maps
        #         #print(depth_est.shape,photometric_confidence.shape)
        #         save_pfm(depth_filename, depth_est[0])
        #         # save confidence maps
        #         save_pfm(confidence_filename, photometric_confidence ) # 只要结果按此形式存储，后可直接调用算法。

        for batch_idx, sample in enumerate(TestImgLoader): # for dtu
            sample_cuda = tocuda(sample,cuda)
            outputs = model(sample_cuda)
            outputs = tensor2numpy(outputs)
            del sample_cuda
            print('Iter {}/{}'.format(batch_idx, len(TestImgLoader)))
            filenames = sample["filename"]
            
            # save depth maps and confidence maps
            for filename, depth_est, photometric_confidence,mask in zip(filenames, outputs["depth"][-1],
                                                                   outputs["photometric_confidence"],sample['mask'][0].cpu().numpy()):
                depth_filename = os.path.join(opt.savepath, filename.format('depth_est', '.pfm'))
                confidence_filename = os.path.join(opt.savepath, filename.format('confidence', '.pfm'))
                os.makedirs(depth_filename.rsplit('/', 1)[0], exist_ok=True)
                os.makedirs(confidence_filename.rsplit('/', 1)[0], exist_ok=True)
                # save depth maps
                #print(depth_est.shape,photometric_confidence.shape)
                save_pfm(depth_filename, depth_est[0])
                # save confidence maps
                save_pfm(confidence_filename, photometric_confidence ) # 只要结果按此形式存储，后可直接调用算法。


# project the reference point cloud into the source view, then project back
def reproject_with_depth(depth_ref, intrinsics_ref, extrinsics_ref, depth_src, intrinsics_src, extrinsics_src):
    width, height = depth_ref.shape[1], depth_ref.shape[0]
    ## step1. project reference pixels to the source view
    # reference view x, y
    x_ref, y_ref = np.meshgrid(np.arange(0, width), np.arange(0, height))
    x_ref, y_ref = x_ref.reshape([-1]), y_ref.reshape([-1])
    # reference 3D space
    xyz_ref = np.matmul(np.linalg.inv(intrinsics_ref),
                        np.vstack((x_ref, y_ref, np.ones_like(x_ref))) * depth_ref.reshape([-1]))
    # source 3D space
    xyz_src = np.matmul(np.matmul(extrinsics_src, np.linalg.inv(extrinsics_ref)),
                        np.vstack((xyz_ref, np.ones_like(x_ref))))[:3]
    # source view x, y
    K_xyz_src = np.matmul(intrinsics_src, xyz_src)
    xy_src = K_xyz_src[:2] / K_xyz_src[2:3]

    ## step2. reproject the source view points with source view depth estimation
    # find the depth estimation of the source view
    x_src = xy_src[0].reshape([height, width]).astype(np.float32)
    y_src = xy_src[1].reshape([height, width]).astype(np.float32)
    sampled_depth_src = cv2.remap(depth_src, x_src, y_src, interpolation=cv2.INTER_LINEAR)
    # mask = sampled_depth_src > 0

    # source 3D space
    # NOTE that we should use sampled source-view depth_here to project back
    xyz_src = np.matmul(np.linalg.inv(intrinsics_src),
                        np.vstack((xy_src, np.ones_like(x_ref))) * sampled_depth_src.reshape([-1]))
    # reference 3D space
    xyz_reprojected = np.matmul(np.matmul(extrinsics_ref, np.linalg.inv(extrinsics_src)),
                                np.vstack((xyz_src, np.ones_like(x_ref))))[:3]
    # source view x, y, depth
    depth_reprojected = xyz_reprojected[2].reshape([height, width]).astype(np.float32)
    K_xyz_reprojected = np.matmul(intrinsics_ref, xyz_reprojected)
    xy_reprojected = K_xyz_reprojected[:2] / K_xyz_reprojected[2:3]
    x_reprojected = xy_reprojected[0].reshape([height, width]).astype(np.float32)
    y_reprojected = xy_reprojected[1].reshape([height, width]).astype(np.float32)

    return depth_reprojected, x_reprojected, y_reprojected, x_src, y_src


def check_geometric_consistency(depth_ref, intrinsics_ref, extrinsics_ref, depth_src, intrinsics_src, extrinsics_src):
    width, height = depth_ref.shape[1], depth_ref.shape[0]
    x_ref, y_ref = np.meshgrid(np.arange(0, width), np.arange(0, height))
    depth_reprojected, x2d_reprojected, y2d_reprojected, x2d_src, y2d_src = reproject_with_depth(depth_ref, intrinsics_ref, extrinsics_ref,
                                                     depth_src, intrinsics_src, extrinsics_src)
    # check |p_reproj-p_1| < 1
    dist = np.sqrt((x2d_reprojected - x_ref) ** 2 + (y2d_reprojected - y_ref) ** 2)

    # check |d_reproj-d_1| / d_1 < 0.01
    depth_diff = np.abs(depth_reprojected - depth_ref)
    relative_depth_diff = depth_diff / depth_ref

    mask = np.logical_and(dist < 1, relative_depth_diff < 0.01)
    depth_reprojected[~mask] = 0

    return mask, depth_reprojected, x2d_src, y2d_src


def filter_depth(opt, scan, out_folder, plyfilename,camparam_dict):
    # the pair file
    #pair_file = os.path.join(opt.dataroot, "views3.txt")
    pair_file = os.path.join(scan_folder, "pair.txt")
    #pair_file = os.path.join('/home/leinyun/code/DECA-mvs/data/', "views5.txt")
    # for the final point cloud
    vertexs = []
    vertex_colors = []

    pair_data = readview(pair_file)  # 需改
    nviews = len(pair_data)
    # TODO: hardcode size
    # used_mask = [np.zeros([296, 400], dtype=np.bool) for _ in range(nviews)]

    # for each reference view and the corresponding source views
    for views in pair_data:
        ref_view, src_views = views[0],views[1:]
        # load the camera parameters
        ref_intrinsics, ref_extrinsics = read_camera_parameters(  
            scan,ref_view,camparam_dict)   # 需改
        # load the reference image
        ref_img = read_img(os.path.join(opt.dataroot,'image', scan+'_'+ref_view+'.png' ) )#需改  
        # load the estimated depth of the reference view
        ref_depth_est = read_pfm(os.path.join(out_folder, 'depth_est/'+ref_view+'.pfm'))[0]
        # load the photometric mask of the reference view
        confidence = read_pfm(os.path.join(out_folder, 'confidence/'+ref_view+'.pfm'))[0]

        #Image.fromarray(np.uint8(confidence*255)).save("/home/leinyun/winshare/confidence_debug.png")
        #Image.fromarray(np.uint8(ref_depth_est*255)).save("/home/leinyun/winshare/depth_debug.png")
        #print(np.max(confidence),np.min(confidence),confidence.shape,np.mean(confidence))
        photo_mask = confidence > 0.9
        # print(np.sum(photo_mask))
        # exit()

        all_srcview_depth_ests = []
        all_srcview_x = []
        all_srcview_y = []
        all_srcview_geomask = []

        # compute the geometric mask
        geo_mask_sum = 0
        for src_view in src_views:
            # camera parameters of the source view
            src_intrinsics, src_extrinsics = read_camera_parameters(
                scan, src_view,camparam_dict)  # 需改
            # the estimated depth of the source view
            src_depth_est = read_pfm(os.path.join(out_folder, 'depth_est/'+src_view+'.pfm'))[0]

            geo_mask, depth_reprojected, x2d_src, y2d_src = check_geometric_consistency(ref_depth_est, ref_intrinsics, ref_extrinsics,
                                                                      src_depth_est,
                                                                      src_intrinsics, src_extrinsics)
            geo_mask_sum += geo_mask.astype(np.int32)
            all_srcview_depth_ests.append(depth_reprojected)
            all_srcview_x.append(x2d_src)
            all_srcview_y.append(y2d_src)
            all_srcview_geomask.append(geo_mask)

        depth_est_averaged = (sum(all_srcview_depth_ests) + ref_depth_est) / (geo_mask_sum + 1)
        # at least 3 source views matched, 我的总视角数目为3，因此下值改为2
        geo_mask = geo_mask_sum >= 1
        final_mask = np.logical_and(photo_mask, geo_mask)

        os.makedirs(os.path.join(out_folder, "mask"), exist_ok=True)
        save_mask(os.path.join(out_folder, 'mask/'+ref_view+'_photo.png'), photo_mask)
        save_mask(os.path.join(out_folder, 'mask/'+ref_view+'_geo.png'), geo_mask)
        save_mask(os.path.join(out_folder, 'mask/'+ref_view+'_final.png'), final_mask)

        print("processing {}, ref-view{:0>2}, photo/geo/final-mask:{}/{}/{}".format(scan, ref_view,
                                                                                    photo_mask.mean(),
                                                                                    geo_mask.mean(), final_mask.mean()))

        # if opt.display:
        #     import cv2
        #     cv2.imshow('ref_img', ref_img[:, :, ::-1])
        #     cv2.imshow('ref_depth', ref_depth_est / 800)
        #     cv2.imshow('ref_depth * photo_mask', ref_depth_est * photo_mask.astype(np.float32) / 800)
        #     cv2.imshow('ref_depth * geo_mask', ref_depth_est * geo_mask.astype(np.float32) / 800)
        #     cv2.imshow('ref_depth * mask', ref_depth_est * final_mask.astype(np.float32) / 800)
        #     cv2.waitKey(0)

        height, width = depth_est_averaged.shape[:2]
        x, y = np.meshgrid(np.arange(0, width), np.arange(0, height))
        # valid_points = np.logical_and(final_mask, ~used_mask[ref_view])
        valid_points = final_mask
        print("valid_points", valid_points.mean())
        x, y, depth = x[valid_points], y[valid_points], depth_est_averaged[valid_points]
        #color = ref_img[1:-16:4, 1::4, :][valid_points]  # hardcoded for DTU dataset
        color = ref_img[valid_points]
        xyz_ref = np.matmul(np.linalg.inv(ref_intrinsics),
                            np.vstack((x, y, np.ones_like(x))) * depth)
        xyz_world = np.matmul(np.linalg.inv(ref_extrinsics),
                              np.vstack((xyz_ref, np.ones_like(x))))[:3]
        vertexs.append(xyz_world.transpose((1, 0)))
        vertex_colors.append((color * 255).astype(np.uint8))

        # # set used_mask[ref_view]
        # used_mask[ref_view][...] = True
        # for idx, src_view in enumerate(src_views):
        #     src_mask = np.logical_and(final_mask, all_srcview_geomask[idx])
        #     src_y = all_srcview_y[idx].astype(np.int)
        #     src_x = all_srcview_x[idx].astype(np.int)
        #     used_mask[src_view][src_y[src_mask], src_x[src_mask]] = True

    vertexs = np.concatenate(vertexs, axis=0)
    vertex_colors = np.concatenate(vertex_colors, axis=0)
    vertexs = np.array([tuple(v) for v in vertexs], dtype=[('x', 'f4'), ('y', 'f4'), ('z', 'f4')])
    vertex_colors = np.array([tuple(v) for v in vertex_colors], dtype=[('red', 'u1'), ('green', 'u1'), ('blue', 'u1')])

    vertex_all = np.empty(len(vertexs), vertexs.dtype.descr + vertex_colors.dtype.descr)
    for prop in vertexs.dtype.names:
        vertex_all[prop] = vertexs[prop]
    for prop in vertex_colors.dtype.names:
        vertex_all[prop] = vertex_colors[prop]

    el = PlyElement.describe(vertex_all, 'vertex')
    PlyData([el]).write(plyfilename)
    print("saving the final model to", plyfilename)


def filter_depth_dtu(scan_folder, out_folder, plyfilename):
    # the pair file
    pair_file = os.path.join(scan_folder, "pair.txt")
    # for the final point cloud
    vertexs = []
    vertex_colors = []

    pair_data = read_pair_file(pair_file)
    nviews = len(pair_data)
    # TODO: hardcode size
    # used_mask = [np.zeros([296, 400], dtype=np.bool) for _ in range(nviews)]

    # for each reference view and the corresponding source views
    for ref_view, src_views in pair_data:
        # load the camera parameters
        ref_intrinsics, ref_extrinsics = read_camera_parameters_dtu(
            os.path.join(scan_folder, 'cams/{:0>8}_cam.txt'.format(ref_view)))
        # load the reference image
        ref_img = read_img(os.path.join(scan_folder, 'images/{:0>8}.jpg'.format(ref_view)))
        # load the estimated depth of the reference view
        ref_depth_est = read_pfm(os.path.join(out_folder, 'depth_est/{:0>8}.pfm'.format(ref_view)))[0]
        # load the photometric mask of the reference view
        confidence = read_pfm(os.path.join(out_folder, 'confidence/{:0>8}.pfm'.format(ref_view)))[0]
        photo_mask = confidence > 0.5

        all_srcview_depth_ests = []
        all_srcview_x = []
        all_srcview_y = []
        all_srcview_geomask = []

        # compute the geometric mask
        geo_mask_sum = 0
        for src_view in src_views:
            # camera parameters of the source view
            src_intrinsics, src_extrinsics = read_camera_parameters_dtu(
                os.path.join(scan_folder, 'cams/{:0>8}_cam.txt'.format(src_view)))
            # the estimated depth of the source view
            src_depth_est = read_pfm(os.path.join(out_folder, 'depth_est/{:0>8}.pfm'.format(src_view)))[0]

            geo_mask, depth_reprojected, x2d_src, y2d_src = check_geometric_consistency(ref_depth_est, ref_intrinsics, ref_extrinsics,
                                                                      src_depth_est,
                                                                      src_intrinsics, src_extrinsics)
            geo_mask_sum += geo_mask.astype(np.int32)
            all_srcview_depth_ests.append(depth_reprojected)
            all_srcview_x.append(x2d_src)
            all_srcview_y.append(y2d_src)
            all_srcview_geomask.append(geo_mask)

        depth_est_averaged = (sum(all_srcview_depth_ests) + ref_depth_est) / (geo_mask_sum + 1)
        # at least 3 source views matched
        geo_mask = geo_mask_sum >= 4
        final_mask = np.logical_and(photo_mask, geo_mask)

        os.makedirs(os.path.join(out_folder, "mask"), exist_ok=True)
        save_mask(os.path.join(out_folder, "mask/{:0>8}_photo.png".format(ref_view)), photo_mask)
        save_mask(os.path.join(out_folder, "mask/{:0>8}_geo.png".format(ref_view)), geo_mask)
        save_mask(os.path.join(out_folder, "mask/{:0>8}_final.png".format(ref_view)), final_mask)

        print("processing {}, ref-view{:0>2}, photo/geo/final-mask:{}/{}/{}".format(scan_folder, ref_view,
                                                                                    photo_mask.mean(),
                                                                                    geo_mask.mean(), final_mask.mean()))

        height, width = depth_est_averaged.shape[:2]
        x, y = np.meshgrid(np.arange(0, width), np.arange(0, height))
        # valid_points = np.logical_and(final_mask, ~used_mask[ref_view])
        valid_points = final_mask
        print("valid_points", valid_points.mean())
        x, y, depth = x[valid_points], y[valid_points], depth_est_averaged[valid_points]
        #color = ref_img[1:-16:4, 1::4, :][valid_points]  # hardcoded for DTU dataset
        color = ref_img[valid_points]
        xyz_ref = np.matmul(np.linalg.inv(ref_intrinsics),
                            np.vstack((x, y, np.ones_like(x))) * depth)
        xyz_world = np.matmul(np.linalg.inv(ref_extrinsics),
                              np.vstack((xyz_ref, np.ones_like(x))))[:3]
        vertexs.append(xyz_world.transpose((1, 0)))
        vertex_colors.append((color * 255).astype(np.uint8))

        # # set used_mask[ref_view]
        # used_mask[ref_view][...] = True
        # for idx, src_view in enumerate(src_views):
        #     src_mask = np.logical_and(final_mask, all_srcview_geomask[idx])
        #     src_y = all_srcview_y[idx].astype(np.int)
        #     src_x = all_srcview_x[idx].astype(np.int)
        #     used_mask[src_view][src_y[src_mask], src_x[src_mask]] = True

    vertexs = np.concatenate(vertexs, axis=0)
    vertex_colors = np.concatenate(vertex_colors, axis=0)
    vertexs = np.array([tuple(v) for v in vertexs], dtype=[('x', 'f4'), ('y', 'f4'), ('z', 'f4')])
    vertex_colors = np.array([tuple(v) for v in vertex_colors], dtype=[('red', 'u1'), ('green', 'u1'), ('blue', 'u1')])

    vertex_all = np.empty(len(vertexs), vertexs.dtype.descr + vertex_colors.dtype.descr)
    for prop in vertexs.dtype.names:
        vertex_all[prop] = vertexs[prop]
    for prop in vertex_colors.dtype.names:
        vertex_all[prop] = vertex_colors[prop]

    el = PlyElement.describe(vertex_all, 'vertex')
    PlyData([el]).write(plyfilename)
    print("saving the final model to", plyfilename)







def tocuda(b_data,cuda):
    for key in b_data:
        if torch.is_tensor(b_data[key]):
            b_data[key] = b_data[key].to(device=cuda)
        elif key == 'input_img' or key == 'mask':
            for view in range(len(b_data[key])):
                b_data[key][view] =  b_data[key][view].to(device=cuda)
    return b_data

def tensor2numpy(out_data):
    for key in out_data:
        if torch.is_tensor(out_data[key]):
            out_data[key] = out_data[key].detach().cpu().numpy()
        elif key == 'depth':
            for l in range(len(out_data[key])):
                out_data[key][l] =  out_data[key][l].detach().cpu().numpy()
    return out_data

def save_pfm(filename, image, scale=1):
    file = open(filename, "wb")
    color = None

    image = np.flipud(image)

    if image.dtype.name != 'float32':
        raise Exception('Image dtype must be float32.')

    if len(image.shape) == 3 and image.shape[2] == 3:  # color image
        color = True
    elif len(image.shape) == 2 or len(image.shape) == 3 and image.shape[2] == 1:  # greyscale
        color = False
    else:
        raise Exception('Image must have H x W x 3, H x W x 1 or H x W dimensions.')

    file.write('PF\n'.encode('utf-8') if color else 'Pf\n'.encode('utf-8'))
    file.write('{} {}\n'.format(image.shape[1], image.shape[0]).encode('utf-8'))

    endian = image.dtype.byteorder

    if endian == '<' or endian == '=' and sys.byteorder == 'little':
        scale = -scale

    file.write(('%f\n' % scale).encode('utf-8'))

    image.tofile(file)
    file.close()


def read_pfm(filename):
    file = open(filename, 'rb')
    color = None
    width = None
    height = None
    scale = None
    endian = None

    header = file.readline().decode('utf-8').rstrip()
    if header == 'PF':
        color = True
    elif header == 'Pf':
        color = False
    else:
        raise Exception('Not a PFM file.')

    dim_match = re.match(r'^(\d+)\s(\d+)\s$', file.readline().decode('utf-8'))
    if dim_match:
        width, height = map(int, dim_match.groups())
    else:
        raise Exception('Malformed PFM header.')

    scale = float(file.readline().rstrip())
    if scale < 0:  # little-endian
        endian = '<'
        scale = -scale
    else:
        endian = '>'  # big-endian

    data = np.fromfile(file, endian + 'f')
    shape = (height, width, 3) if color else (height, width)

    data = np.reshape(data, shape)
    data = np.flipud(data)
    file.close()
    return data, scale




def readview(path):
    view = []
    lines = open(path).readlines()
    for line in lines[:8]:
        a = line.split('\n')[0].split(',')
        view.append(a)
    return view

if __name__ == '__main__':
    opt = parse_config()
    opt.savepath = opt.savepath+'/val/' + '4+0_v5_crop_resize_train_fusion_dtu_allres'
    # step1. save all the depth maps and the masks in outputs directory
    
    save_depth(opt)
    exit()

    #testlist = '/nfsdata/datasets/3DHuman/MVHuman_DATASET/THuman2/Res1024/0418/test1.txt'
    testlist = '/home/leinyun/code/DECA-mvs/data/test.txt'
    testpath = opt.dataroot
    outdir = opt.savepath



    # camparam_dict = {}
    # param = pickle.load(open(opt.dataroot+'/ProjParams.pkl','rb'),encoding='iso-8859-1')
    # for (k,v) in param.items():
    #     camparam_dict[k] = v



    with open(testlist) as f:
        scans = f.readlines()
        scans = [line.split('\n')[0] for line in scans]

    for scan in scans:
        scan_id = scan
        scan_folder = os.path.join(testpath, scan)
        out_folder = os.path.join(outdir, scan)
        # step2. filter saved depth maps with photometric confidence maps and geometric constraints
        #filter_depth(opt, scan, out_folder, os.path.join(outdir,scan,'decamvs{:0>4}_l3.ply'.format(scan_id)), camparam_dict)
        w = 1600
        h = 1200
        filter_depth_dtu(scan_folder,out_folder,os.path.join(outdir,'mvsnet{:0>3}_l3.ply'.format(scan_id)))
