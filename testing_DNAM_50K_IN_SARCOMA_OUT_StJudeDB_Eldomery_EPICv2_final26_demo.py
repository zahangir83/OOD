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
#import keras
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
if not os.path.isdir("%s/%s"%(project_path,"EF_StJudeDB_Clincal_FPS_EPICv2")):
    os.makedirs("%s/%s"%(project_path,"EF_StJudeDB_Clincal_FPS_EPICv2"))
    
features_saving_STJUDE_path = join_path(project_path,'EF_StJudeDB_Clincal_FPS_EPICv2_/EldomeryM_DB')
os.makedirs(features_saving_STJUDE_path, exist_ok=True)
## >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>. LOAD GSE91 CLASSIFICATION DATASET HERE <<<<<<<<<<<<<<<<<<<<<<<<<
###            .............................    FROM THE DATABASE PATH  >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>
test_samples_path = '/research_jude/rgs01_jude/groups/orrgrp/home/common/MZA/projects/OOD_project/database/Independent_testing_samples/Eldomery.M_file/'
#beta_path = '/home/malom/stjude_projects/OOD_project/database/Independent_testing_samples/StJude_CLDB/beta/beta_final.npy'
#labels_path = '/home/malom/stjude_projects/OOD_Learning/database/Independent_testing_samples/IFS_IDATS/processed_/survival_StJudeDB.csv'
#test_sample_from = 'GSE91_'
beta_values = np.load(os.path.join(test_samples_path,'Beta_EPICv2.npy'),allow_pickle=True)
#idat_ac_labels_cc = pd.read_csv(labels_path)

beta_values = np.array(beta_values)
num_probs_train,num_train = beta_values.shape

#beta_values = np.transpose(beta_values)
#case_ids = np.array(idat_ac_labels_cc['Sample'])
#y_ac_data = idat_ac_labels_cc['Disease']
#y_ac_adjust_data = idat_ac_labels_cc['Adj.Disease']
#np.save(join_path(features_saving_GSE91_path,'case_ids.npy'),case_ids)
#np.save(join_path(features_saving_GSE91_path,'y_ac_labels.npy'),y_ac_data)
#np.save(join_path(features_saving_GSE91_path,'y_adj_ac_labels.npy'),y_ac_adjust_data)

## >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>. SELECT ONLY 50K <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<
# Load the data
print("Loading the data 50K probs IDS...")
probs_id_path = join_path(train_test_saving_path,'probs_cref_ids_50K.npy')
probs_ids_idx_for_50K = np.load(probs_id_path)
print('Number of probs ids :', len(probs_ids_idx_for_50K))

pdb.set_trace()

#### >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>. LOAD 50K CpG IDs NAME from SARCOMA 65cls Datasets <<<<<<<<<<<<<<<<<<<<<,,,,
idat_ac_labels_cc = np.load('/research_jude/rgs01_jude/groups/orrgrp/home/common/MZA/projects/OOD_project/database/SARCOMA_65cls/final_DB/CpG_IDs_408K.npy',allow_pickle=True)
cpg_ids_SARCOMA = np.array(idat_ac_labels_cc)
cpg_ids_50K_SARCOMA = cpg_ids_SARCOMA[probs_ids_idx_for_50K]
#np.save(join_path(train_test_saving_path,'cpg_ids_50K_SARCOMA_ORDER.npy'),cpg_ids_50K_SARCOMA)
#np.save(join_path(features_saving_STJUDE_path,'cpg_ids_50K_SARCOMA_ORDER_EDB.npy'),cpg_ids_50K_SARCOMA)

# >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>. SELECT SAME PROBS FROM THE GSE91 DATABASE_OUT OF DISTRIBUTION <<<<<<<<<<<<<<<<<<<<<<<<<
CpG_out_names = np.load(os.path.join(test_samples_path,'CpG_IDs.npy'),allow_pickle=True)
#CpG_out_names = CpG_out_names.to_numpy()
CpG_out_names_out = np.array(CpG_out_names)

###>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>> START <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<
#cpg_ids_sarcoma
final_beta = []
CpG_not_found = []

for k in range(len(cpg_ids_50K_SARCOMA)):
    cpg_id = cpg_ids_50K_SARCOMA[k]
    idx_for_GSE91 = np.where(CpG_out_names_out == cpg_id)
    idx_for_GSE91 = np.array(idx_for_GSE91)
    
    if idx_for_GSE91.size !=0:
        idx_final = int(idx_for_GSE91[0][0])
        print('Index from SARCOMA is:', probs_ids_idx_for_50K[k])
        print('Index from St.Jude is :', idx_final)
        final_beta.append(beta_values[idx_final,:])
    else:
        print('Index from SARCOMA is:', probs_ids_idx_for_50K[k])
        print('NOT FOUND .....')
        num_features = beta_values.shape[1]
        row_values_ = repeated_values = [0.4720] * num_features
        #row_values_exp = np.expand_dims(row_values_, axis=0)
        final_beta.append(row_values_)
        CpG_not_found.append(cpg_id)
        
        #pdb.set_trace()
     
    kx = np.array(final_beta)
    print('Shape of the matrix : ', kx.shape)
    
CpG_not_found = np.array(CpG_not_found)
print('Number of CpG not found in total :', len(CpG_not_found))
np.save(join_path(features_saving_STJUDE_path,'cpg_ids_50K_notfound_SARCOMA.npy'),CpG_not_found)
df_not_found = pd.DataFrame(CpG_not_found, columns = ['CpG_ID'])
df_not_found.to_csv(join_path(features_saving_STJUDE_path,'cpg_ids_50K_notfound_SARCOMA.csv'))

pdb.set_trace()
final_beta = np.array(final_beta)
final_beta = np.where(np.isnan(final_beta), 0.471, final_beta)
np.save(os.path.join(test_samples_path,'beta_final_50K_EPICv2.npy'),final_beta)
# >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>> END <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<


final_beta = np.load(os.path.join(test_samples_path,'beta_final_50K_EPICv2.npy'),allow_pickle=True)

# check orientation of the input data .... 

pdb.set_trace()

#final_beta = np.array(final_beta)
x_test = np.transpose(np.array(final_beta))
x_test = np.where(np.isnan(x_test), 0.471, x_test)    # replace with mean : 0.471
x_test = x_test.astype('float')
np.save(os.path.join(test_samples_path,'beta_final_50K_EPICv2.npy'),x_test)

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
np.save(join_path(features_saving_STJUDE_path,'y_pred_labels.npy'),y_pred_sarcoma)


################################               EXACT FEATURES FOR 1K <<<<<<<<<<<<<<<<<<<<<<<<<<<<
layer_dict = dict([(layer.name,layer) for layer in model.layers])
layer_name_2s = '1K_layer'
layer_name = 'dense_3'
feature_extractor = Model(inputs=model.inputs,outputs=layer_dict[layer_name].output)
X_test_feature = feature_extractor.predict(x_test)
X_test_features = np.array(X_test_feature)
#pdb.set_trace()

ts_ftrs_saving_path = join_path(features_saving_STJUDE_path,'EF_test_'+layer_name_2s.split('_')[0]+'.npy')
np.save(ts_ftrs_saving_path,X_test_features)


################################               EXACT FEATURES FOR 500 <<<<<<<<<<<<<<<<<<<<<<<<<<<<
layer_dict = dict([(layer.name,layer) for layer in model.layers])
layer_name_2s = '500_layer'
layer_name = 'dense_4'
feature_extractor = Model(inputs=model.inputs,outputs=layer_dict[layer_name].output)
X_test_feature = feature_extractor.predict(x_test)
X_test_features = np.array(X_test_feature)
ts_ftrs_saving_path = join_path(features_saving_STJUDE_path,'EF_test_'+layer_name_2s.split('_')[0]+'.npy')

np.save(ts_ftrs_saving_path,X_test_features)


################################               EXACT FEATURES FOR 200 <<<<<<<<<<<<<<<<<<<<<<<<<<<<
layer_dict = dict([(layer.name,layer) for layer in model.layers])
layer_name_2s = '200_layer'
layer_name = 'dense_5'
feature_extractor = Model(inputs=model.inputs,outputs=layer_dict[layer_name].output)

X_test_feature = feature_extractor.predict(x_test)
X_test_features = np.array(X_test_feature)
ts_ftrs_saving_path = join_path(features_saving_STJUDE_path,'EF_test_'+layer_name_2s.split('_')[0]+'.npy')

np.save(ts_ftrs_saving_path,X_test_features)