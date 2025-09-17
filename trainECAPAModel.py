'''
This is the main code of the Codec-ASV project, to define the parameters and build the construction
'''

import argparse, glob, os, torch, warnings, time
from tools import *
from dataLoader import train_loader
from ECAPAModel import ECAPAModel
import os


parser = argparse.ArgumentParser(description = "ECAPA_trainer")
## Training Settings
#------------------------------------------------------
parser.add_argument('--save_path',  			type=str,   default="saved_exps/Codec_ASV_C1F3_NoAug_32layers",  		help='Path to save the score.txt and models')
parser.add_argument('--max_epoch',  			type=int,   default=120,      				help='Maximum number of epochs')
parser.add_argument('--batch_size', 			type=int,   default=256,   	  				help='Batch size')
parser.add_argument('--pre_method', 			type=str,   default='ENCODEC',   				help='MFCC or ENCODEC')
parser.add_argument('--test_step',  			type=int,   default=1,       				help='Test and save every [test_step] epochs')
parser.add_argument('--n_class', 				type=int,   default=1211,   				help='Number of speakers, 1211 for Voxceleb1, 5994 for Voxceleb2')

parser.add_argument('--num_frames', 			type=int,   default=200,     				help='Duration of the input segments, eg: 200 for 2 second')
parser.add_argument('--n_cpu',      			type=int,   default=16,       				help='Number of loader threads')
parser.add_argument('--lr',         			type=float, default=0.001,   				help='Learning rate')
parser.add_argument("--lr_decay",   			type=float, default=0.97,    				help='Learning rate decay every [test_step] epochs')


parser.add_argument('--train_list', 			type=str,   default="proj/Codec-ASV_reimplementation/speeh_list/train_vox1.txt",     help='The path of the training list, https://www.robots.ox.ac.uk/~vgg/data/voxceleb/meta/train_list.txt')
parser.add_argument('--train_path', 			type=str,   default="/home/zhengliang/EIE590/Dataset/raw_data/voxceleb1/dev/wav",                    help='The path of the training data, eg:"/data08/VoxCeleb2/train/wav" in my case')
parser.add_argument('--eval_list',  			type=str,   default="/home/zhengliang/EIE590/proj/Codec-ASV_reimplementation/speeh_list/test_vox1_o.txt",              help='The path of the evaluation list, veri_test2.txt comes from https://www.robots.ox.ac.uk/~vgg/data/voxceleb/meta/veri_test2.txt')
parser.add_argument('--eval_path', 				type=str,   default="/home/zhengliang/EIE590/Dataset/raw_data/voxceleb1/dev/wav",                    help='The path of the evaluation data, eg:"/data08/VoxCeleb1/test/wav" in my case')
parser.add_argument('--musan_path', 			type=str,   default="/home/zhengliang/EIE590/wespeaker/examples/voxceleb/v2/data/raw_data/musan_split",                    help='The path to the MUSAN set, eg:"/data08/Others/musan_split" in my case')
parser.add_argument('--rir_path',   			type=str,   default="/home/zhengliang/EIE590/wespeaker/examples/voxceleb/v2/data/raw_data/RIRS_NOISES/simulated_rirs",     help='The path to the RIR set, eg:"/data08/Others/RIRS_NOISES/simulated_rirs" in my case');

parser.add_argument('--initial_model',  		type=str,   default="",                                          help='Path of the initial_model')

## Model and Loss settings
parser.add_argument('--C',       				type=int,   default=1024,   help='Channel size for the speaker encoder')
parser.add_argument('--m',     					type=float, default=0.2,    help='Loss margin in AAM softmax')
parser.add_argument('--s',       				type=float, default=32,     help='Loss scale in AAM softmax')


parser.add_argument('--embd_init', 				type=int , default=1,choices=[1,2,3],help='Embedding Initialization method, C1 Freezing the embedding layers with codebooks, C2 Initializing with random embedding layer., C3 Initializing with codebooks.')
parser.add_argument('--embd_fuse',      		type=int , default=3,choices=[1,2,3],help='Embedding Initialization method, F1 Vanilla embedding concatenation, F2 Dynamic embedding concatenation., F3 Embedding weighted summation..')
## Command
parser.add_argument('--eval', 					type=int , default=0,choices=[0,1],help='Set eval mode (default: False)')
parser.add_argument('--aug', 					type=int , default=0,choices=[0,1],help='Data augmentations(0 disabled，1 enabled)')

#------------------------------------------------------
## Initialization
warnings.simplefilter("ignore")
torch.multiprocessing.set_sharing_strategy('file_system')
args = parser.parse_args()
args = init_args(args)

print(args.save_path) 

trainloader = train_loader(**vars(args))
trainLoader = torch.utils.data.DataLoader(trainloader, batch_size = args.batch_size, shuffle = True, num_workers = args.n_cpu, drop_last = True)


## Search for the exist models
modelfiles = glob.glob('%s/model_0*.model'%args.model_save_path)
modelfiles.sort()

# Set the input feature channels
if args.pre_method == "MFCC":
	args.in_C =80
else:
	args.in_C = 128  # the length of Encodec embeddings

## Only do evaluation, the initial_model is necessary
print(args.eval)	
if args.eval == 1:
	s = ECAPAModel(**vars(args))
	print("Model %s loaded from previous state!"%args.initial_model)
	s.load_parameters(args.initial_model)
	EER, minDCF = s.eval_network(eval_list = args.eval_list, eval_path = args.eval_path)
	print("EER %2.2f%%, minDCF %.4f%%"%(EER, minDCF))
	quit()

# If initial_model is exist, system will train from the initial_model
if args.initial_model != "":
	print("Model %s loaded from previous state!"%args.initial_model)
	s = ECAPAModel(**vars(args))
	s.load_parameters(args.initial_model)
	epoch = 1

## Otherwise, system will try to start from the saved model&epoch
elif len(modelfiles) >= 1:
	print("Model %s loaded from previous state!"%modelfiles[-1])
	epoch = int(os.path.splitext(os.path.basename(modelfiles[-1]))[0][6:]) + 1
	s = ECAPAModel(**vars(args))
	s.load_parameters(modelfiles[-1])
## Otherwise, system will train from scratch
else:
	epoch = 1
	s = ECAPAModel(**vars(args))

EERs = []
score_file = open(args.score_save_path, "a+")

while(1):
	## Training for one epoch
	loss, lr, acc = s.train_network(epoch = epoch, loader = trainLoader)

	## Evaluation every [test_step] epochs
	if (epoch % args.test_step == 0):
		s.save_parameters(args.model_save_path + "/model_%04d.model"%epoch)
		EERs.append(s.eval_network(eval_list = args.eval_list, eval_path = args.eval_path)[0])
		print(time.strftime("%Y-%m-%d %H:%M:%S"), "%d epoch, ACC %2.2f%%, EER %2.2f%%, bestEER %2.2f%%"%(epoch, acc, EERs[-1], min(EERs)))
		score_file.write("%d epoch, LR %f, LOSS %f, ACC %2.2f%%, EER %2.2f%%, bestEER %2.2f%%\n"%(epoch, lr, loss, acc, EERs[-1], min(EERs)))
		score_file.flush()

	if epoch >= args.max_epoch:
		quit()

	epoch += 1
