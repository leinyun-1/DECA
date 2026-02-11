import argparse
import configargparse
import os

def print_options(self, opt):
    message = ''
    message += '----------------- Options ---------------\n'
    for k, v in sorted(vars(opt).items()):
        comment = ''
        default = self.parser.get_default(k)
        if v != default:
            comment = '\t[default: %s]' % str(default)
        message += '{:>25}: {:<30}{}\n'.format(str(k), str(v), comment)
    message += '----------------- End -------------------'
    print(message)

def parse_config(argv=None):
    arg_formatter = configargparse.ArgumentDefaultsHelpFormatter
    cfg_parser = configargparse.DefaultConfigFileParser
    description = 'project'
    parser = configargparse.ArgParser(formatter_class=arg_formatter,
                                      config_file_parser_class=cfg_parser,
                                      description=description,
                                      prog='DECAmvs')

    # general settings                              
    parser.add_argument('--config', is_config_file=True, help='config file path')
    parser.add_argument('--name',type=str,default='DECA_mvs')
    parser.add_argument('--topic',type=str,default='leinyun_dtu')

    # datasets related
    #parser.add_argument('--dataroot',type=str,default='/nfsdata/datasets/3DHuman/MVHuman_DATASET/THuman2/Res1024/0418/')
    parser.add_argument('--dataroot',type=str,default='/home/zyf/data/mvs_training/dtu_training')
    #parser.add_argument('--dataroot',type=str,default='/home/leinyun/winshare_1/dataset/dtu')
    parser.add_argument('--view_num',type=int,default=5)
    parser.add_argument('--load_size',type=int,default=1024)
    parser.add_argument('--num_threads',type=int,default=4)

    # train
    parser.add_argument('--gpu_ids',type=str,default='1')
    parser.add_argument('--model_path',type=str,default='/home/leinyun/winshare/results_3/deca_mvs/leinyun_dtu_1024_4_20240630_2150/model/5_gen_param.pkl')
    parser.add_argument('--log_path',type=str,default='/')
    parser.add_argument('--checkpoints_path',type=str,default='/')
    parser.add_argument('--results_path',type=str,default='/')
    parser.add_argument('--savepath',type=str,default='/home/leinyun/winshare/results_2/deca_mvs')

    parser.add_argument('--learning_rate',type=int,default=0.001)
    parser.add_argument('--num_epoch',type=int,default=17)
    parser.add_argument('--start_iter',type=int,default=0)
    parser.add_argument('--batch_size',type=int,default=1)

    parser.add_argument('--gtdepthloss',action='store_true')
    parser.add_argument('--smoothloss',action='store_true')
    parser.add_argument('--gtlossw',type=float,default=1) # 之前取500，因为thuman的深度范围是0-1，而dtu则是425-935
    parser.add_argument('--smoothlossw',type=float,default=200)

    # eval
    parser.add_argument('--savemesh',action='store_true')
    parser.add_argument('--save_result',action='store_true')
    parser.add_argument('--log_freq',type=int,default=1)


    # model
    ## encoder related
    parser.add_argument('--d_model',type=int,default=64)
    parser.add_argument('--dim_feedforward',type=int,default=128)
    parser.add_argument('--dropout',type=int,default=0.1)
    parser.add_argument('--activation',type=str,default='relu')
    parser.add_argument('--num_feature_levels',type=int,default=3)
    parser.add_argument('--nhead',type=int,default=8)
    parser.add_argument('--enc_n_points',type=int,default=4)
    parser.add_argument('--num_encoder_layers',type=int,default=2)
    parser.add_argument('--norm',type=str,default='batch')
    ##

    ## transformer related
    parser.add_argument('--multi_head_nums',nargs='+',default=[8,2,2,4])
    parser.add_argument('--multi_layer_nums',nargs='+',default=[1,2,2,1])
    # parser.add_argument('--multi_head_nums',nargs='+',default=[4,2,1,1])
    # parser.add_argument('--multi_layer_nums',nargs='+',default=[3,2,1,1])
    parser.add_argument('--d_inner',type=int,default=128)
    parser.add_argument('--q_num',type=int,default=1)
    ##
    parser.add_argument('--res_level',type=int,default=4)
    parser.add_argument('--searchranges',nargs='+',default=[16,8,4,2]) # [10,8,4,3]
    #parser.add_argument('--searchranges',nargs='+',default=[32,16,8])
    #parser.add_argument('--searchintervals',nargs='+',default=[0.03,0.02,0.012,0.005]) # 此前是0.05、0.01、0.005 
    parser.add_argument('--searchintervals',nargs='+',default=[4,2.67,1.5,1.0]) #10,5,2.5,2 两次 ca2dcnn on dtu 使用
    #parser.add_argument('--searchintervals',nargs='+',default=[7.5,5,2.5])
    parser.add_argument('--multi_size',nargs='+',default=[128,256,512,1024])  #128,256,512,1024
    #parser.add_argument('--multi_size',nargs='+',default=[128,256,512])
    parser.add_argument('--multi_level_feature_dimension',nargs='+',default=[128,64,32,16])
    #parser.add_argument('--multi_level_feature_dimension',nargs='+',default=[64,32,16])



    args, _ = parser.parse_known_args()

    return args