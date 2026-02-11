from torch.utils.data import Dataset
import numpy as np
import os
from PIL import Image
import sys 
import re
import torch
from skimage.transform import resize
import cv2

# the DTU dataset preprocessed by Yao Yao (only for training)
class DECA_MVS_Dataset(Dataset):
    def __init__(self, datapath, mode, view_num, ndepths=192, interval_scale=1.06, **kwargs):
        super(DECA_MVS_Dataset, self).__init__()
        self.datapath = datapath
        self.listfile = os.path.join('/home/leinyun/code/DECA-mvs/data/'+mode+'.txt')
        self.mode = mode
        self.nviews = view_num
        self.ndepths = ndepths
        self.interval_scale = interval_scale

        assert self.mode in ["train", "val", "test"]
        self.metas = self.build_list()
        self.len = len(self.metas)

    def build_list(self):
        metas = []
        with open(self.listfile) as f:
            scans = f.readlines()
            scans = [line.rstrip() for line in scans]

        # scans
        for scan in scans:
            if self.mode != 'test':
                pair_file = "Cameras/pair.txt"
            else:
                pair_file = "{}/pair.txt".format(scan)
            # read the pair file
            with open(os.path.join(self.datapath, pair_file)) as f:
                num_viewpoint = int(f.readline())
                # viewpoints (49)
                for view_idx in range(num_viewpoint):
                    ref_view = int(f.readline().rstrip())
                    src_views = [int(x) for x in f.readline().rstrip().split()[1::2]]
                    # light conditions 0-6
                    for light_idx in range(1 if self.mode == 'test' else 7):
                        metas.append((scan, light_idx, ref_view, src_views))
        print("dataset", self.mode, "metas:", len(metas))
        return metas

    def __len__(self):
        return len(self.metas)

    def read_cam_file(self, filename):
        with open(filename) as f:
            lines = f.readlines()
            lines = [line.rstrip() for line in lines]
        # extrinsics: line [1,5), 4x4 matrix
        extrinsics = np.fromstring(' '.join(lines[1:5]), dtype=np.float32, sep=' ').reshape((4, 4))
        # intrinsics: line [7-10), 3x3 matrix
        intrinsics = np.fromstring(' '.join(lines[7:10]), dtype=np.float32, sep=' ').reshape((3, 3))
        # depth_min & depth_interval: line 11
        depth_min = float(lines[11].split()[0])
        depth_interval = float(lines[11].split()[1]) * self.interval_scale
        return intrinsics, extrinsics, depth_min, depth_interval

    def read_img(self, filename):
        img = Image.open(filename)
        # scale 0~255 to 0~1
        np_img = np.array(img, dtype=np.float32) / 255.
        return np_img

    def read_depth(self, filename):
        # read pfm depth file
        return np.array(read_pfm(filename)[0], dtype=np.float32)

    def __getitem__(self, idx):
        meta = self.metas[idx]
        scan, light_idx, ref_view, src_views = meta
        # use only the reference view and first nviews-1 source views
        view_ids = [ref_view] + src_views[:self.nviews - 1]

        imgs = []
        mask = None
        depth = None
        depth_values = None
        proj_matrices = []
        intrinsics_list = np.zeros([self.nviews,3,3])
        extrinsics_list = np.zeros([self.nviews,3,3])
        #t_list = []
        t_list = np.zeros([self.nviews,3])

        for i, vid in enumerate(view_ids):
            # NOTE that the id in image file names is from 1 to 49 (not 0~48)
            if self.mode != 'test':
                img_filename = os.path.join(self.datapath,
                                            'Rectified_raw/{}/rect_{:0>3}_{}_r5000.png'.format(scan, vid + 1, light_idx))
                mask_filename = os.path.join(self.datapath, 'Depths_raw/{}/depth_visual_{:0>4}.png'.format(scan, vid))
                depth_filename = os.path.join(self.datapath, 'Depths_raw/{}/depth_map_{:0>4}.pfm'.format(scan, vid))
                proj_mat_filename = os.path.join(self.datapath, 'Cameras/{:0>8}_cam.txt').format(vid)

            # img_filename = os.path.join(self.datapath,
            #                             'Rectified/{}_train/rect_{:0>3}_{}_r5000.png'.format(scan, vid + 1, light_idx))
            # mask_filename = os.path.join(self.datapath, 'Depths/{}_train/depth_visual_{:0>4}.png'.format(scan, vid))
            # depth_filename = os.path.join(self.datapath, 'Depths/{}_train/depth_map_{:0>4}.pfm'.format(scan, vid))
            # proj_mat_filename = os.path.join(self.datapath, 'Cameras/train/{:0>8}_cam.txt').format(vid)

            else:
                img_filename = os.path.join(self.datapath, '{}/images/{:0>8}.jpg'.format(scan, vid))
                proj_mat_filename = os.path.join(self.datapath, '{}/cams/{:0>8}_cam.txt'.format(scan, vid))


            img = Image.open(img_filename)
            intrinsics, extrinsics, depth_min, depth_interval = self.read_cam_file(proj_mat_filename)



            # multiply intrinsics and extrinsics to get projection matrix


            if i == 0:  # reference view
                
                if self.mode != 'test':
                    mask = Image.open(mask_filename)
                    depth = self.read_depth(depth_filename)
                else:
                    mask = np.ones(img.size[::-1])
                    depth = np.zeros(img.size[::-1])
                #Image.fromarray(np.uint8(depth)).save("/home/leinyun/winshare/depth_dtu.png")  
                x = np.random.randint(0,960)
                y = np.random.randint(0,688)
                h = 512
                w = 640
                bbox = (x,y,x+w,y+h)

                mask = mask.crop(bbox)
                depth = depth[y:y+h,x:x+w]
                #depth_init = depth_init[y:y+h,x:x+w]
                # w = 1600
                # h = 1200
                #depth = cv2.resize(depth, (w//1,h//1), interpolation=cv2.INTER_NEAREST)
                #depth = depth[:-48,:-64]
                #depth = np.array(depth)
                #print("depth gt min and max: ",np.min(depth),np.max(depth))


                depth_init = np.zeros(depth.shape)
                depth_max = depth_min + 510
                depth_init = (depth_max+depth_min) / 2. + depth_init
                #depth_init = depth + np.random.randn(depth.shape[0],depth.shape[1])*1
                
                #print("depth init value: ",depth_init[0,0])

                # if self.mode != 'test':
                #     mask =  mask.resize((w//1,h//1),Image.NEAREST)
                # else:
                #     mask = cv2.resize(mask, (w//1,h//1), interpolation=cv2.INTER_NEAREST)
                
                #mask = np.array(mask, dtype=np.float32) 
                mask = np.array(mask) > 0 
                #mask = mask[:-48,:-64]
                #mask = mask[y:y+h,x:x+w]

                


            
            
            img = img.crop(bbox)
            intrinsics[0,-1] = intrinsics[0,-1] - x 
            intrinsics[1,-1] = intrinsics[1,-1] - y 
            
            #img = img.resize((w,h),Image.BILINEAR)
            #img.save('/home/leinyun/winshare/dtu_img_debug_'+str(vid)+'.png')
            # if i==2:
            #     exit(0)
            # intrinsics[0,:] = intrinsics[0,:] * (w / (1600*1))
            # intrinsics[1,:] = intrinsics[1,:] * (h / (1200*1))
            # intrinsics[1,:] = -intrinsics[1,:]
            # intrinsics[1,2] += h
            intrinsics_list[i] = intrinsics.copy()
            extrinsics_list[i] = extrinsics[:3,:3]
            t_list[i] = extrinsics[:3,3]

            proj_mat = extrinsics.copy()
            proj_mat[:3, :4] = np.matmul(intrinsics, proj_mat[:3, :4])
            proj_matrices.append(proj_mat)

            img = np.array(img, dtype=np.float32) 
            #img = img[:-48,:-64]
            imgs.append(torch.from_numpy( img/ 255.).permute(2,0,1).clone())
            

        cam = str(view_ids[0])
        for i in range(1,len(view_ids)):
            cam = cam + '_' + str(view_ids[i])




        #imgs = np.stack(imgs).transpose([0, 3, 1, 2])
        proj_matrices = np.stack(proj_matrices)
        # extrinsics_list = np.stack(extrinsics_list)
        # intrinsics_list = np.stack(intrinsics_list)
        #t_list = np.stack(t_list)

        return {"input_img": imgs,
                "proj_matrices": torch.from_numpy(proj_matrices),
                "R": torch.from_numpy(extrinsics_list).type(torch.float32),
                "t": torch.from_numpy(t_list).type(torch.float32),
                "K": torch.from_numpy(intrinsics_list).type(torch.float32),
                "depth_gt": torch.from_numpy(depth).unsqueeze(0).type(torch.float32),
                #"depth_values": depth_values,
                "depth_init": torch.from_numpy(depth_init).type(torch.float32).unsqueeze(0),
                "mask": [torch.from_numpy(mask)],
                "name": scan,
                "cam_pair":cam,
                "filename":scan + '/{}/' + '{:0>8}'.format(view_ids[0]) + "{}" }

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


if __name__ == "__main__":
    # some testing code, just IGNORE it
    dataset = DECA_MVS_Dataset("/home/zyf/data/mvs_training/dtu_training",  'train',
                         3, 128)
    item = dataset[50]

    dataset = DECA_MVS_Dataset("/home/zyf/data/mvs_training/dtu_training",  'val', 3,
                         128)
    item = dataset[10]

    # dataset = DECA_MVS_Dataset("/home/leinyun/winshare/dataset/mvs_training/dtu/",  'test', 5,
    #                      128)
    # item = dataset[50]

    # test homography here
    print(item.keys())
    # print("input_imgs", item["input_img"].shape)
    # print("depth", item["depth"].shape)
    # print("depth_values", item["depth_values"].shape)
    # print("mask", item["mask"].shape)
    # print("calib",item['proj_matrices'].shape)
    print("name: ",item["name"]," cams: ",item['cam_pair'])
    for key in item:
        print(key,": ",item[key].shape)
        if key == 'depth_gt':
            depth = item[key]
            depth = depth[depth>0]
            print("min and max: ",torch.min(depth)," ",torch.max(depth))
