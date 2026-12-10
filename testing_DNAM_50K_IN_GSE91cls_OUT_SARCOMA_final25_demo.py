from __future__ import print_function
import os,time,cv2, sys, math
import tensorflow as tf
import numpy as np
import time, datetime
import argparse
import random
import os,sys,json
import subprocess
from os.path import join as join_path
from random import shuffle
import keras
from keras.models import Model, Sequential,load_model

from sklearn import metrics
#from sklearn.metrics import confusion_matrix
from sklearn.ensemble import RandomForestClassifier

import matplotlib
import pdb

import seaborn as sns
#from models import dmlp
from json import JSONEncoder
#import dmlp
from models import ML
matplotlib.use('Agg')

#from utils import utils, helpers
#from builders import model_builder

from utils import dataset_utils as data_utils
#import dataset_utils as data_utils
import matplotlib.pyplot as plt

abspath = os.path.dirname(os.path.abspath(__file__))
        
class NumpyArrayEncoder(JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return JSONEncoder.default(self, obj)


parser = argparse.ArgumentParser()
parser.add_argument('--project_name', type=str, default="DNMC_GSE_91cls_IN_SARCOMA_OUT_50K_probs", help='Name of your project')
parser.add_argument('--test_dataset_path', type=str, default="/home/malom/stjude_projects/OOD_project/database/SARCOMA_65cls/final_DB/", help='Dataset you are using.')
args = parser.parse_args()

# make necessary directory for storing log files...
if not os.path.isdir("%s/%s"%("experimental_logs",args.project_name)):
    os.makedirs("%s/%s"%("experimental_logs",args.project_name))

project_path = join_path('experimental_logs/', args.project_name+'/')

if not os.path.isdir("%s/%s"%(project_path,"training")):
    os.makedirs("%s/%s"%(project_path,"training"))
    os.makedirs("%s/%s"%(project_path,"testing"))
    os.makedirs("%s/%s"%(project_path,"weights"))
    os.makedirs("%s/%s"%(project_path,"train_test_set"))
    os.makedirs("%s/%s"%(project_path,"train_model"))
    os.makedirs("%s/%s"%(project_path,"extracted_features"))

# create all necessary path for saving log files
training_log_saving_path = join_path(project_path,'training/')
testing_log_saving_path = join_path(project_path,'testing/')
weight_saving_path = join_path(project_path,'weights/')
train_test_saving_path = join_path(project_path,'train_test_set/')
traned_model_saving_path = join_path(project_path,'train_model/')
features_saving_path = join_path(project_path,'extracted_features/')

### >>>>>>>>>>>>>>>>>>>>>>>>>>. CREATING DIRECTORY TO SAVE THE FEATURES & CASE_IDS and Labels for SARCOMA <<<<<<<<<<<<<<<<<<<<<,
if not os.path.isdir("%s/%s"%(project_path,"extracted_features_SARCOMA")):
    os.makedirs("%s/%s"%(project_path,"extracted_features_SARCOMA"))
    
features_saving_sarcoma_path = join_path(project_path,'extracted_features_SARCOMA/')

## >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>. LOAD SARCOMA CLASSIFICATION DATASET HERE <<<<<<<<<<<<<<<<<<<<<<<<<
###            .............................    FROM THE DATABASE PATH  >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>

cpg_ids_sarcoma_path = join_path(args.test_dataset_path,'CpG_IDs_408K.npy')
sDB_dataset_x_path = join_path(args.test_dataset_path,'sarcoma_beta.npy')
sDB_dataset_IDAT_path = join_path(args.test_dataset_path,'sarcoma_IDAT.npy')
sDB_dataset_ac_labels_path = join_path(args.test_dataset_path,'sarcoma_AC_class.npy')
sDB_dataset_enc_labels_path = join_path(args.test_dataset_path,'sarcoma_EC_class.npy')


cpg_ids_sarcoma = np.load(cpg_ids_sarcoma_path,allow_pickle=True)
sDB_beta = np.load(sDB_dataset_x_path,allow_pickle=True)
data_all = np.transpose(sDB_beta)
idat_all = np.load(sDB_dataset_IDAT_path,allow_pickle=True)
ce_ids = idat_all
labels_all = np.load(sDB_dataset_ac_labels_path,allow_pickle=True)

# Need to shuffle >>>>>>>>>>. <<<<<<<<<<<<<<<<<
pdb.set_trace()
perm = np.random.permutation(len(labels_all))
x_data = data_all[perm]
y_data = labels_all[perm]
idat_shuffled = idat_all[perm]
#y_data = labels_shuffled
classes = np.unique(np.array(y_data))
num_classes = len(classes)

case_ids = np.array(idat_shuffled)
data_x = np.array(x_data)
data_y = np.array(y_data)
#classes_name, num_classes = data_utils.classe_logs(data_y)
#encoded_obj, data_y_encoded = data_utils.labels_encoder(data_y)

np.save(join_path(features_saving_sarcoma_path,'case_ids.npy'),case_ids)
np.save(join_path(features_saving_sarcoma_path,'y_ac_labels.npy'),data_y)

## >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>. SELECT ONLY 50K <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<
# Load the data
print("Loading the data 50K probs IDS...")
probs_id_path = join_path(train_test_saving_path,'probs_cref_ids_50K.npy')
probs_ids_idx_for_50K = np.load(probs_id_path)
print('Number of probs ids :', len(probs_ids_idx_for_50K))

#pdb.set_trace()
#### >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>. LOAD 50K CpG IDs from Germen Datasets (IN DISTRIBUTION) <<<<<<<<<<<<<<<<<<<<<,,,,
idat_ac_labels_cc = np.load('/home/malom/stjude_projects/OOD_project/database/CNS_91cls/probs_ids408K_91cls_GDB.npy')  
cpg_ids_GDB = np.array(idat_ac_labels_cc)
cpg_ids_50K = cpg_ids_GDB[probs_ids_idx_for_50K]
np.save(join_path(features_saving_sarcoma_path,'cpg_ids_50K.npy'),cpg_ids_50K)

# >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>. SELECT SAME PROBS FROM THE SARCOMA DATABASE <<<<<<<<<<<<<<<<<<<<<<<<<
#cpg_ids_sarcoma
final_beta = []
pdb.set_trace()

for k in range(len(cpg_ids_50K)):
    cpg_id = cpg_ids_50K[k]
    
    idx_for_sarcoma = np.where(cpg_ids_sarcoma == cpg_id)   # gET THE PROBS value wrt the GSE91 probs oreder....
    idx_final = int(idx_for_sarcoma[0][0])
    print('Index from GDB is:', probs_ids_idx_for_50K[k])
    print('Index from SARCOMA is :', idx_for_sarcoma[0])
    
    #final_beta.append(data_all[:,idx_final])
    final_beta.append(data_x[:,idx_final])

x_test = np.transpose(np.array(final_beta))
x_test[x_test=='NA\n']=0.472034 # replace 'NA\n' with GDB mean : 0.472034
x_test = x_test.astype('float')

pdb.set_trace()
print('Final dataset dimension :', x_test.shape)
print('Testing data preparation done !!!!')
#pdb.set_trace()
#net_input = 438370
print("\n ***** Testing.... *****")
####### >>>>>>>>>>>>>>>> Model accuracy for best weigt >>>>>>>>>>>>>>  #########
ms_path = join_path(traned_model_saving_path,'best_model_91classes_final.h5')
model = load_model(ms_path)
print('Summary of the model :')
model.summary()

## SAVE the actual prediction from the model....

y_pred_sarcoma = model.predict(x_test)
np.save(join_path(features_saving_sarcoma_path,'y_pred_labels.npy'),y_pred_sarcoma)

################################               EXACT FEATURES FOR 20K <<<<<<<<<<<<<<<<<<<<<<<<<<<<
test_sample_from = 'SARCOMA_'
#pdb.set_trace()

# layer_dict = dict([(layer.name,layer) for layer in model.layers])
# layer_name = '20K_layer'
# feature_extractor = Model(inputs=model.inputs,outputs=layer_dict[layer_name].output)
# X_test_feature = feature_extractor.predict(x_test)
# X_test_features = np.array(X_test_feature)
# ts_ftrs_saving_path = join_path(features_saving_sarcoma_path,'EF_test_'+test_sample_from+layer_name.split('_')[0]+'.npy')


# np.save(ts_ftrs_saving_path,X_test_features)


# ################################               EXACT FEATURES FOR 10K <<<<<<<<<<<<<<<<<<<<<<<<<<<<
# layer_dict = dict([(layer.name,layer) for layer in model.layers])
# layer_name = '10K_layer'
# feature_extractor = Model(inputs=model.inputs,outputs=layer_dict[layer_name].output)
# X_test_feature = feature_extractor.predict(x_test)
# X_test_features = np.array(X_test_feature)
# ts_ftrs_saving_path = join_path(features_saving_sarcoma_path,'EF_test_'+test_sample_from+layer_name.split('_')[0]+'.npy')

# np.save(ts_ftrs_saving_path,X_test_features)


# ################################               EXACT FEATURES FOR 10K <<<<<<<<<<<<<<<<<<<<<<<<<<<<
# layer_dict = dict([(layer.name,layer) for layer in model.layers])
# layer_name = '5K_layer'
# feature_extractor = Model(inputs=model.inputs,outputs=layer_dict[layer_name].output)
# X_test_feature = feature_extractor.predict(x_test)
# X_test_features = np.array(X_test_feature)
# ts_ftrs_saving_path = join_path(features_saving_sarcoma_path,'EF_test_'+test_sample_from+layer_name.split('_')[0]+'.npy')
# np.save(ts_ftrs_saving_path,X_test_features)


################################               EXACT FEATURES FOR 5K <<<<<<<<<<<<<<<<<<<<<<<<<<<<
layer_dict = dict([(layer.name,layer) for layer in model.layers])
layer_name = '1K_layer'
feature_extractor = Model(inputs=model.inputs,outputs=layer_dict[layer_name].output)
X_test_feature = feature_extractor.predict(x_test)
X_test_features = np.array(X_test_feature)
#pdb.set_trace()

ts_ftrs_saving_path = join_path(features_saving_sarcoma_path,'EF_test_'+layer_name.split('_')[0]+'.npy')
np.save(ts_ftrs_saving_path,X_test_features)


################################               EXACT FEATURES FOR 500 <<<<<<<<<<<<<<<<<<<<<<<<<<<<
layer_dict = dict([(layer.name,layer) for layer in model.layers])
layer_name = '500_layer'
feature_extractor = Model(inputs=model.inputs,outputs=layer_dict[layer_name].output)
X_test_feature = feature_extractor.predict(x_test)
X_test_features = np.array(X_test_feature)
ts_ftrs_saving_path = join_path(features_saving_sarcoma_path,'EF_test_'+layer_name.split('_')[0]+'.npy')

np.save(ts_ftrs_saving_path,X_test_features)


################################               EXACT FEATURES FOR 500 <<<<<<<<<<<<<<<<<<<<<<<<<<<<
layer_dict = dict([(layer.name,layer) for layer in model.layers])
layer_name = '200_layer'
feature_extractor = Model(inputs=model.inputs,outputs=layer_dict[layer_name].output)

X_test_feature = feature_extractor.predict(x_test)
X_test_features = np.array(X_test_feature)
ts_ftrs_saving_path = join_path(features_saving_sarcoma_path,'EF_test_'+layer_name.split('_')[0]+'.npy')

np.save(ts_ftrs_saving_path,X_test_features)