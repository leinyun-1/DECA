import numpy as np
import torch
import torch.nn.functional as F
import trimesh
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from sklearn.neighbors import NearestNeighbors



def getrelRT(R0,t0,R1,t1):
    Rt0 = torch.eye(4).repeat(R0.shape[0],1,1)
    Rt1 = torch.eye(4).repeat(R1.shape[0],1,1)

    Rt0[:,:3,:3] = R0
    Rt0[:,:3,3] = t0
    Rt1[:,:3,:3] = R1
    Rt1[:,:3,3] = t1
    return torch.matmul(Rt1,Rt0.inverse())

def d2c(depth,K):
    #input :depth [bs,H,W,1] K[bs,3,3]
    #return :cloud [bs,H,W,3]
    bs=depth.shape[0]
    if len(depth.shape)==2:
        depth = depth[:,:,None]
    h,w =depth.shape[1:3]
    fx = K[:,0:1,0]
    fy = K[:,1:2,1]
    #fy = -K[:,1:2,1] ## modified by leinyun for: 不翻转depth，就动beta和cy
    cx = K[:,0,2]
    cy = K[:,1,2]
    cxy = K[:,0:2,2]
    #cxy[:,1] = -cxy[:,1]+1024 ## added by leinyun
    fxy = torch.cat((fx,fy),1) #[bs,2]
    coord_abs = make_coordinate_grid([h,w],depth.dtype,znorm=False).unsqueeze(0).repeat(bs,1,1,1).to(depth.device) #[bs,H,W,2]
    xy_flat = (coord_abs - cxy[:,None,None,:])/ (fxy[:,None,None,:]+1e-10) #[bs,H,W,2]
    cloud = torch.cat([xy_flat*depth,depth],3)
    return cloud

def make_coordinate_grid(spatial_size,type,znorm=True):
    '''
    return [H,W,2]
    '''
    h, w = spatial_size
    x = torch.arange(w).type(type) + 0.5
    y = torch.arange(h).type(type) + 0.5
    if znorm:
        x = 2 * x / w - 1.
        y = 2 * y / h - 1.
    yy = y.view(-1, 1).repeat(1, w)
    xx = x.view(1, -1).repeat(h, 1)
    meshed = torch.cat([xx.unsqueeze_(2), yy.unsqueeze_(2)], 2)
    return meshed


def d2c_np(depth, K):
    if len(depth.shape) == 2:
        depth = depth[:, :, None]
    h, w = depth.shape[:2]
    fx = K[0, 0]
    fy = K[1, 1]
    cx = K[0, 2]
    cy = K[1, 2]
    cxy = K[0:2, 2]
    fxy = np.array([fx, fy])
    coord_abs = make_coordinate_grid_np([h, w], znorm=False) # h*w*2(2是(x,y))
    xy_flat = (coord_abs - cxy[None, None, :]) / fxy[None, None, :]
    # print("depth.shape***",depth.shape)
    # print(xy_flat.shape,'))))))))))))))0')
    cloud = np.concatenate([xy_flat*depth, depth], 2)
    return cloud

def make_coordinate_grid_np(shape, znorm=True):
    h = shape[0]
    w = shape[1]  # mbl 输入是[h,w],这里却是wh顺序接受的
    x = np.arange(w) + 0.5
    y = np.arange(h) + 0.5
    if znorm:
        x = 2. * x / w - 1.
    yy = np.tile(np.expand_dims(y, 1), (1, w))
    xx = np.tile(np.expand_dims(x, 0), (h, 1))
    grid = np.stack([xx, yy], 2)
    return grid


def save_obj(root,cloudMap,mask,name,teximage=None,render=None):
    '''
    :param cloudMap: [H,W,3]
    :param mask:[H,W,1]
    :param name:
    :param teximage:[H,W,3]
    :return:
    '''
    H,W = mask.shape[:2]
    def validindex(x, y):
        return x>=0 and x<W and y>=0 and y<H and mask[y,x]>0
    validxy_arr = np.argwhere(mask[:,:,0]>0)
    vert=[]
    face=[]
    vertcolor=[]
    vert_index_map=np.zeros([H,W,1]).astype(np.int32)
    for i in range(validxy_arr.shape[0]):
        y = validxy_arr[i,0]
        x = validxy_arr[i,1]
        vert.append(cloudMap[y,x])
        if teximage is not None:
            vertcolor.append(teximage[y,x])
        vert_index_map[y,x]=i+1
    for i in range(validxy_arr.shape[0]):
        y = validxy_arr[i, 0]
        x = validxy_arr[i, 1]
        if validindex(x,y+1) and validindex(x+1,y):
            face.append([vert_index_map[y,x,0],vert_index_map[y+1,x,0],vert_index_map[y,x+1,0]])
        if validindex(x-1,y) and validindex(x,y-1):
            face.append([vert_index_map[y,x,0],vert_index_map[y-1,x,0],vert_index_map[y,x-1,0]])

    objfile = open(root + name + '.obj', 'w')
    all_points = np.array(vert)
    all_faces = np.array(face)
    # print np.min(all_faces)
    vertcolor = np.array(vertcolor)
    for i in range(all_points.shape[0]):
        objfile.writelines('v '+str(all_points[i,0])+' '+str(all_points[i,1])+' '+str(all_points[i,2]))
        if teximage is not None:
            objfile.writelines(' '+str(vertcolor[i,2])+" "+str(vertcolor[i,1])+" "+str(vertcolor[i,0])+"\n")
        else:
            objfile.writelines("\n")
    for j in range(all_faces.shape[0]):
        # print all_faces[j,0]
        objfile.writelines('f ' + str(all_faces[j,0])+' '+str(all_faces[j,1])+' '+str(all_faces[j,2])+'\n')
    objfile.close()

    return all_points,all_faces


def evaluate_points(ground_truth, reconstruction, max_dis=0.1):
    # print("Computing cloud distance...\n")
    distances1, distances2 = cloud_distance(reconstruction, ground_truth)

    # print("Mean cloud distance: ", distances1.mean())
    # print("Chamfer distance: ", distances1.mean() + distances2.mean())
    # print("\nSet Max Distance:", max_dis)
    # distances1_f = distances1[distances1[:]<max_dis]
    # distances2_f = distances2[distances2[:]<max_dis]
    # print("Mean cloud distance: ", distances1_f.mean())
    # print("Chamfer distance: ", distances1_f.mean() + distances2_f.mean())

    return distances1.mean(), distances1.mean() + distances2.mean()


def cloud_distance(points1, points2):
    neigh = NearestNeighbors(n_neighbors=1)
    neigh.fit(points2)
    distances1, _ = neigh.kneighbors(points1, return_distance=True)
    neigh.fit(points1)
    distances2, _ = neigh.kneighbors(points2, return_distance=True)
    return distances1.ravel(), distances2.ravel()


def depth2flow(grid,depth,K0,K1,Rt0to1):
    #input
    #depth [bs,1,H,W]
    #K0/K1 [bs,3,3]
    #Rt0to1 [bs,4,4]
    # return [bs,2,H,W]
    bs=depth.shape[0]

    K1=K1.type(torch.float32)
    Rt0to1=Rt0to1.type(torch.float32)
 
    h, w = depth.shape[2:4]

    depth=depth.permute(0,2,3,1)  #[bs,H,W,1]
    cloud = d2c(depth, K0) #[bs,H,W,3]

    cloud_ = torch.cat([cloud, torch.ones_like(cloud[:, :, :,0:1])], 3).type(torch.float32) #[bs,H,W,4]

    # cloud_in1 [bs,3,H*w]
    cloud_in1 = torch.matmul(Rt0to1, torch.reshape(cloud_, [bs,h*w, 4]).permute(0, 2,1))[:,:3, :]

    uvz_in1 = torch.matmul(K1, cloud_in1).permute(0, 2,1).reshape([bs,h, w, 3]) #[bs,h,w,3]
    uv_in1 = uvz_in1[:,:, :, :2] / (uvz_in1[:,:, :, 2:3]+1e-10)  #[bs,h,w,2]
    flow01_abs = uv_in1 - grid
    flow01_rel = flow01_abs / (0.5 * h)

    return flow01_rel.permute(0,3,1,2)


def get_wrap(depth,K0,K1,Rt0to1):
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
        #cloud_in1 = torch.matmul(Rt0to1, torch.reshape(cloud_, [bs,h*w, 4]).permute(0, 2,1))[:,:3, :]
        cloud_ = cloud_.reshape(bs,h*w,4).permute(0,2,1) # B*4*N
        cloud_in1 = Rt0to1 @ cloud_
        cloud_in1 = cloud_in1[:,:3,:]
        uvz_in1 = torch.matmul(K1, cloud_in1).permute(0,2,1).reshape([bs,h, w, 3]) #[bs,h,w,3]
        uv_in1 = uvz_in1[:, :, :, :2] / (uvz_in1[:, :, :, 2:]+1e-10)  #[bs,h,w,2]
        #print("wrap grid max: ",torch.max(uv_in1))
        return uv_in1


def d2c_np(depth, K):
    if len(depth.shape) == 2:
        depth = depth[:, :, None]
    h, w = depth.shape[:2]
    fx = K[0, 0]
    fy = K[1, 1]
    cx = K[0, 2]
    cy = K[1, 2]
    cxy = K[0:2, 2]
    fxy = np.array([fx, fy])
    coord_abs = make_coordinate_grid_np([h, w], znorm=False) # h*w*2(2是(x,y))
    xy_flat = (coord_abs - cxy[None, None, :]) / fxy[None, None, :]
    # print("depth.shape***",depth.shape)
    # print(xy_flat.shape,'))))))))))))))0')
    cloud = np.concatenate([xy_flat*depth, depth], 2)  # h*w*3
    return cloud


def save_ply(cloud,file_path):
    '''
    cloud: n*3 , numpy
    '''
    # with open(file_path,'w') as f:
    #     f.write('ply\nformat ascii 1.0\nelement vertex %d\nproperty float x\nproperty float y\nproperty float z\nend_header' % cloud.shape[0])
    #     for point in cloud:
    #         f.write("v %f %f %f\n" %(point[0],point[1],point[2]))

    to_save = cloud
    return np.savetxt(file_path,
                      to_save,
                      fmt='%.6f %.6f %.6f',
                      comments='',
                      header=(
                          'ply\nformat ascii 1.0\nelement vertex {:d}\nproperty float x\nproperty float y\nproperty float z\nend_header').format(
                          cloud.shape[0])
                      )


def homo_warping(src_fea, src_proj, ref_proj, depth_values):
    # src_fea: [B, C, H, W]
    # src_proj: [B, 4, 4]
    # ref_proj: [B, 4, 4]
    # depth_values: [B, Ndepth, H, W]
    # out: [B, C, Ndepth, H, W]
    batch, channels = src_fea.shape[0], src_fea.shape[1]
    num_depth = depth_values.shape[1]
    height, width = src_fea.shape[2], src_fea.shape[3]

    with torch.no_grad():
        proj = torch.matmul(src_proj, torch.inverse(ref_proj))
        rot = proj[:, :3, :3]  # [B,3,3]
        trans = proj[:, :3, 3:4]  # [B,3,1]

        y, x = torch.meshgrid([torch.arange(0, height, dtype=torch.float32, device=src_fea.device),
                               torch.arange(0, width, dtype=torch.float32, device=src_fea.device)])
        y, x = y.contiguous(), x.contiguous()
        y, x = y.view(height * width), x.view(height * width)
        xyz = torch.stack((x, y, torch.ones_like(x)))  # [3, H*W]
        xyz = torch.unsqueeze(xyz, 0).repeat(batch, 1, 1)  # [B, 3, H*W]
        rot_xyz = torch.matmul(rot, xyz)  # [B, 3, H*W]
        rot_depth_xyz = rot_xyz.unsqueeze(2).repeat(1, 1, num_depth, 1) * depth_values.view(batch, 1, num_depth,
                                                                                            height*width)  # [B, 3, Ndepth, H*W]
        proj_xyz = rot_depth_xyz + trans.view(batch, 3, 1, 1)  # [B, 3, Ndepth, H*W]
        proj_xy = proj_xyz[:, :2, :, :] / proj_xyz[:, 2:3, :, :]  # [B, 2, Ndepth, H*W]
        proj_x_normalized = proj_xy[:, 0, :, :] / ((width/2)) - 1
        proj_y_normalized = proj_xy[:, 1, :, :] / ((height/2)) - 1
        proj_xy = torch.stack((proj_x_normalized, proj_y_normalized), dim=3)  # [B, Ndepth, H*W, 2]
        grid = proj_xy

    warped_src_fea = F.grid_sample(src_fea, grid.view(batch, num_depth * height, width, 2), mode='bilinear')
                                   #padding_mode='zeros')  # cbl 20240607
    warped_src_fea = warped_src_fea.view(batch, channels, num_depth, height, width)

    return warped_src_fea
