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
import pandas as pd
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
parser.add_argument('--project_name', type=str, default="DNMC_SARCOMA_65cls_IN_GSE_91cls_OUT_50K_probs", help='Name of your project')
# FOR SARCOMA TESTING>>>>
#parser.add_argument('--test_dataset_path', type=str, default="/home/malom/stjude_projects/XAI_CNN_DNAM/SARCOMA_DNAM_65cls_CNN/database/final_DB/", help='Dataset you are using.')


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
if not os.path.isdir("%s/%s"%(project_path,"extracted_features_StJudeDB")):
    os.makedirs("%s/%s"%(project_path,"extracted_features_StJudeDB"))
    
features_saving_GSE91_path = join_path(project_path,'extracted_features_StJudeDB/')

## >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>. LOAD GSE91 CLASSIFICATION DATASET HERE <<<<<<<<<<<<<<<<<<<<<<<<<
###            .............................    FROM THE DATABASE PATH  >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>

beta_path = '/home/malom/stjude_projects/OOD_Learning/database/testing/processed_SJDB/beta_SJDB.npy'
labels_path = '/home/malom/stjude_projects/OOD_Learning/database/testing/processed_SJDB/survival_StJudeDB.csv'

#test_sample_from = 'GSE91_'

beta_values = np.load(beta_path,allow_pickle=True)
#idat_ac_labels_cc = np.load(labels_path,allow_pickle=True)
idat_ac_labels_cc = pd.read_csv(labels_path)

beta_values = np.array(beta_values)
#idat_ac_labels_cc = np.array(idat_ac_labels_cc)
num_probs_train,num_train = beta_values.shape

#beta_values = np.transpose(beta_values)
case_ids = np.array(idat_ac_labels_cc['Sample'])
y_ac_data = idat_ac_labels_cc['Disease']
y_ac_adjust_data = idat_ac_labels_cc['Adj.Disease']

np.save(join_path(features_saving_GSE91_path,'case_ids.npy'),case_ids)
np.save(join_path(features_saving_GSE91_path,'y_ac_labels.npy'),y_ac_data)
np.save(join_path(features_saving_GSE91_path,'y_adj_ac_labels.npy'),y_ac_adjust_data)

## >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>. SELECT ONLY 50K <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<
# Load the data
print("Loading the data 50K probs IDS...")
probs_id_path = join_path(train_test_saving_path,'probs_cref_ids_50K.npy')
probs_ids_idx_for_50K = np.load(probs_id_path)
print('Number of probs ids :', len(probs_ids_idx_for_50K))


#pdb.set_trace()
#### >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>. LOAD 50K CpG IDs NAME from SARCOMA 65cls Datasets <<<<<<<<<<<<<<<<<<<<<,,,,
idat_ac_labels_cc = np.load('/home/malom/stjude_projects/XAI_CNN_DNAM_classification/SARCOMA_DNAM_65cls_CNN/database/final_DB/CpG_IDs_408K.npy',allow_pickle=True)
cpg_ids_SARCOMA = np.array(idat_ac_labels_cc)
cpg_ids_50K_SARCOMA = cpg_ids_SARCOMA[probs_ids_idx_for_50K]
np.save(join_path(features_saving_GSE91_path,'cpg_ids_50K_SARCOMA_ORDER.npy'),cpg_ids_50K_SARCOMA)

# >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>. SELECT SAME PROBS FROM THE GSE91 DATABASE_OUT OF DISTRIBUTION <<<<<<<<<<<<<<<<<<<<<<<<<
CpG_out_names = np.load('/home/malom/stjude_projects/XAI_CNN_DNAM_classification/CNV_DNAM_91cls_CNN/database/probs_ids408K_91cls_GDB.npy',allow_pickle=True)
cpg_ids_name_GDB91 = np.array(CpG_out_names)

#cpg_ids_sarcoma
final_beta = []

pdb.set_trace()

for k in range(len(cpg_ids_50K_SARCOMA)):
    cpg_id = cpg_ids_50K_SARCOMA[k]
    idx_for_GSE91 = np.where(cpg_ids_name_GDB91 == cpg_id)
    idx_final = int(idx_for_GSE91[0][0])
    
    print('Index from SARCOMA is:', probs_ids_idx_for_50K[k])
    print('Index from St.Jude is :', idx_final)
    
    final_beta.append(beta_values[idx_final,:])

x_test = np.transpose(np.array(beta_values))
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
np.save(join_path(features_saving_GSE91_path,'y_pred_labels.npy'),y_pred_sarcoma)

################################               EXACT FEATURES FOR 20K <<<<<<<<<<<<<<<<<<<<<<<<<<<<

# pdb.set_trace()

# layer_dict = dict([(layer.name,layer) for layer in model.layers])
# layer_name_2s = '20K_layer'
# layer_name = 'dense'
# feature_extractor = Model(inputs=model.inputs,outputs=layer_dict[layer_name].output)
# X_test_feature = feature_extractor.predict(x_test)
# X_test_features = np.array(X_test_feature)
# ts_ftrs_saving_path = join_path(features_saving_sarcoma_path,'EF_test_'+test_sample_from+layer_name_2s.split('_')[0]+'.npy')


# np.save(ts_ftrs_saving_path,X_test_features)


# ################################               EXACT FEATURES FOR 10K <<<<<<<<<<<<<<<<<<<<<<<<<<<<
# layer_dict = dict([(layer.name,layer) for layer in model.layers])
# layer_name_2s = '10K_layer'
# layer_name = 'dense_1'
# feature_extractor = Model(inputs=model.inputs,outputs=layer_dict[layer_name].output)
# X_test_feature = feature_extractor.predict(x_test)
# X_test_features = np.array(X_test_feature)
# ts_ftrs_saving_path = join_path(features_saving_sarcoma_path,'EF_test_'+test_sample_from+layer_name_2s.split('_')[0]+'.npy')

# np.save(ts_ftrs_saving_path,X_test_features)


# ################################               EXACT FEATURES FOR 5K <<<<<<<<<<<<<<<<<<<<<<<<<<<<
# layer_dict = dict([(layer.name,layer) for layer in model.layers])
# layer_name_2s = '5K_layer'
# layer_name = 'dense_2'
# feature_extractor = Model(inputs=model.inputs,outputs=layer_dict[layer_name].output)
# X_test_feature = feature_extractor.predict(x_test)
# X_test_features = np.array(X_test_feature)
# ts_ftrs_saving_path = join_path(features_saving_sarcoma_path,'EF_test_'+test_sample_from+layer_name_2s.split('_')[0]+'.npy')
# np.save(ts_ftrs_saving_path,X_test_features)

# pdb.set_trace()

################################               EXACT FEATURES FOR 1K <<<<<<<<<<<<<<<<<<<<<<<<<<<<
layer_dict = dict([(layer.name,layer) for layer in model.layers])
layer_name_2s = '1K_layer'
layer_name = 'dense_3'
feature_extractor = Model(inputs=model.inputs,outputs=layer_dict[layer_name].output)
X_test_feature = feature_extractor.predict(x_test)
X_test_features = np.array(X_test_feature)
#pdb.set_trace()

ts_ftrs_saving_path = join_path(features_saving_GSE91_path,'EF_test_'+layer_name_2s.split('_')[0]+'.npy')
np.save(ts_ftrs_saving_path,X_test_features)


################################               EXACT FEATURES FOR 500 <<<<<<<<<<<<<<<<<<<<<<<<<<<<
layer_dict = dict([(layer.name,layer) for layer in model.layers])
layer_name_2s = '500_layer'
layer_name = 'dense_4'
feature_extractor = Model(inputs=model.inputs,outputs=layer_dict[layer_name].output)
X_test_feature = feature_extractor.predict(x_test)
X_test_features = np.array(X_test_feature)
ts_ftrs_saving_path = join_path(features_saving_GSE91_path,'EF_test_'+layer_name_2s.split('_')[0]+'.npy')

np.save(ts_ftrs_saving_path,X_test_features)


################################               EXACT FEATURES FOR 200 <<<<<<<<<<<<<<<<<<<<<<<<<<<<
layer_dict = dict([(layer.name,layer) for layer in model.layers])
layer_name_2s = '200_layer'
layer_name = 'dense_5'
feature_extractor = Model(inputs=model.inputs,outputs=layer_dict[layer_name].output)

X_test_feature = feature_extractor.predict(x_test)
X_test_features = np.array(X_test_feature)
ts_ftrs_saving_path = join_path(features_saving_GSE91_path,'EF_test_'+layer_name_2s.split('_')[0]+'.npy')

np.save(ts_ftrs_saving_path,X_test_features)