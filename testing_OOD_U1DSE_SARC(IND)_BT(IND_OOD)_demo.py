#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Dec 21 16:04:36 2022

@author: malom
"""

from __future__ import print_function
import numpy as np
from sklearn import metrics
import argparse
import os
from os.path import join as join_path
import pdb
from sklearn.decomposition import PCA
import pandas as pd
from random import shuffle

from sklearn import preprocessing
import mixture
import argparse

from models import dmlp as DNN_models
from utils import dataset_utils
import keras
from keras.optimizers import SGD
from keras import regularizers
from keras.callbacks import EarlyStopping
from keras.callbacks import ModelCheckpoint
import json
import matplotlib.pyplot as plt
from models import dmlp as DNN_models
from utils import features_utils as futils
from keras.models import Model, Sequential
from sklearn.manifold import TSNE
import time
import umap

abspath = os.path.dirname(os.path.abspath(__file__))
np.set_printoptions(precision=2, floatmode='fixed', suppress=True)

def apply_PCA_on_DL_features(input_data, number_pca):

    # APPLY PCA to reduce the dimensionality of data...... 
    pca = PCA(n_components=number_pca)
    # fit and transform data
    PCA_fts_data = pca.fit_transform(input_data)
    
    return PCA_fts_data

def select_only_OOD_samples_from_SARCOMA(case_ids_sarcoma,input_sarcoma,labels_ac_sarcoma,labels_pred_sarcoma_dnn):
    
    IND_labels_SARCOMA_DB = ['CTRL-REA','SBRCT-CIC','SHW','SFT','CHORD','EWS']
    
    caseIDS_in_final = []
    data_in_final = []
    labels_in_final = []
    pred_in_final = []

    caseIDS_out_final = []    
    data_out_final = []
    labels_out_final = []
    pred_out_final = []
   
     
    for kk in range(len(labels_ac_sarcoma)):
        idv_labels = labels_ac_sarcoma[kk]
        
        flag2check = idv_labels in IND_labels_SARCOMA_DB
        
        if flag2check == True:
            caseIDS_in_final.append(case_ids_sarcoma[kk])
            data_in_final.append(input_sarcoma[kk])
            labels_in_final.append(labels_ac_sarcoma[kk])
            pred_in_final.append(labels_pred_sarcoma_dnn[kk])
        else:
            caseIDS_out_final.append(case_ids_sarcoma[kk])
            data_out_final.append(input_sarcoma[kk])
            labels_out_final.append(labels_ac_sarcoma[kk])
            pred_out_final.append(labels_pred_sarcoma_dnn[kk])

    caseIDS_in_final = np.array(caseIDS_in_final)
    data_in_final = np.array(data_in_final)
    labels_in_final = np.array(labels_in_final)
    pred_in_final = np.array(pred_in_final)
    
    caseIDS_out_final = np.array(caseIDS_out_final)
    data_out_final = np.array(data_out_final)
    labels_out_final = np.array(labels_out_final)
    pred_out_final = np.array(pred_out_final)
    
    return caseIDS_in_final, data_in_final,labels_in_final,pred_in_final,caseIDS_out_final, data_out_final,labels_out_final,pred_out_final


def select_only_OOD_samples_from_GSE91(case_ids_gse91,input_gse91,labels_ac_gse91,pred_gse91):
    
    IND_labels_GSE91_DB = ['CONTR-REACT','EFT-CIC','SCHW','SFTHMPC','CHORDM','EWS']
    
    caseIDS_in_final = []
    data_in_final = []
    labels_in_final = []
    pred_in_final = []
    
    caseIDS_out_final = []    
    data_out_final = []
    labels_out_final = []
    pred_out_final = []
     
    for kk in range(len(labels_ac_gse91)):
        idv_labels = labels_ac_gse91[kk]
        
        flag2check = idv_labels in IND_labels_GSE91_DB
        
        if flag2check == True:
            caseIDS_in_final.append(case_ids_gse91[kk])
            data_in_final.append(input_gse91[kk])
            labels_in_final.append(labels_ac_gse91[kk])
            pred_in_final.append(pred_gse91[kk])
        else:
            caseIDS_out_final.append(case_ids_gse91[kk])
            data_out_final.append(input_gse91[kk])
            labels_out_final.append(labels_ac_gse91[kk])
            pred_out_final.append(pred_gse91[kk])

     
    caseIDS_in_final = np.array(caseIDS_in_final)
    data_in_final = np.array(data_in_final)
    labels_in_final = np.array(labels_in_final)
    pred_in_final = np.array(pred_in_final)
    
    caseIDS_out_final = np.array(caseIDS_out_final)
    data_out_final = np.array(data_out_final)
    labels_out_final = np.array(labels_out_final)
    pred_out_final = np.array(pred_out_final)
    
    return caseIDS_in_final, data_in_final,labels_in_final,pred_in_final,caseIDS_out_final, data_out_final,labels_out_final,pred_out_final

def applytSNE_dimensionality_reduction(all_features,num_cmpnt):
    
    print("Testing classes : ")
    #print(labels)
    ## Apply tSNE clustering method...
    num_components = int(num_cmpnt)
    time_start = time.time()
    tsne = TSNE(n_components=num_components, verbose=1, perplexity=40, n_iter=300)
    clusterable_embedding = tsne.fit_transform(all_features)   
    time_end = time.time()
    total_time = time_start - time_end
    print('t-SNE done! Time elapsed: {} seconds'.format(total_time))
    
    return clusterable_embedding

def applyUMAP_dimensionality_reduction(all_features,num_cmpnt):
    
    clusterable_embedding = umap.UMAP(
        n_neighbors= int(num_cmpnt),
        min_dist=0.0,
        n_components=2,
        random_state=42,
    ).fit_transform(all_features)
    
    return clusterable_embedding

def score_func(D, first_sing_vecs):
    measure = first_sing_vecs
    corr = correlation(measure, D)
    score = np.arccos(corr)
    if len(corr.shape) == 3:
        score = np.min(score, axis=1)
        score = np.min(score, axis=0)

    elif len(corr.shape) == 2:
        score = np.min(score, axis=0)

    return score


def calculate_sing_vec(A):
    try:
        import irlb
        # print('irlb package is installed for fast svd, using irlb')
        USV = irlb.irlb(A, 2)
    except ImportError:
        # print('No irlb package installed for fast svd, using numpy')
        USV = np.linalg.svd(A)
    first_sing_vec = USV[0][:, 0]
    return first_sing_vec


def preprocess(D, labels=None):
    if labels is None:
        data = np.array(D)
        D_out = data.transpose()
    else:
        D_out = []
        for l in set(labels):
            data = np.array(D[labels == l])
            if len(data) != 0:
                D_out.append(data.transpose())
    return D_out


def correlation(A, B):
    corr = np.matmul(A, B)
    if len(B.shape) == 2:
        corr /= np.linalg.norm(B, axis=0) + 1e-4
    elif len(B.shape) == 3:
        corr /= np.linalg.norm(B, axis=1)[:, None, :] + 1e-8
    corr = np.abs(corr)
    return corr


def OOD_test(D, score_func, first_sing_vecs):
    score = score_func(D, first_sing_vecs)
    return score


def main():
    
    parser = argparse.ArgumentParser(description='Evaluating Out-of-distribution Detection')
    parser.add_argument('--project_name', type=str, default="DNMC_SARCOMA_65cls_IN_GSE_91cls_OUT_50K_probs", help='Name of your project')
    args = parser.parse_args()
    
    project_name = args.project_name
    
    
    file_name = (args.project_name).split('/')[0]
    print(file_name)
    
    ###### >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>    
    number_pca = 25
    num_features = '500'
    num_tSNE_components = 3
    
    # Define all paths for all necessary data...for inputs
    project_path = join_path('experimental_logs/', project_name+'/')
    in_dataset = join_path(project_path,'extracted_features_SARCOMA/') 
    exp_dir =  in_dataset
    training_log_saving_path = join_path(project_path,'train_test_set/')
    label_path = training_log_saving_path
    testing_log_saving_path = join_path(project_path,'testing/')
    
    
    testing_log_saving_path_final = join_path(project_path,'testing/SARC(IND)_BT(OOD)_50K_500_outputs')
    os.makedirs(testing_log_saving_path_final, exist_ok=True)

    # >>>>>>>>>>>>>>>>>>>>. READ IND FEATURES IN DISTRIBUTION FROM SARCOMA <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<

    train_ids = np.squeeze(np.load(label_path + 'chip_id_train.npy',allow_pickle=True))
    train_inputs = np.squeeze(np.load(exp_dir + 'EF_train_'+str(num_features)+'.npy',allow_pickle=True))
    labels_input_train = np.squeeze(np.load(label_path + 'y_train.npy',allow_pickle=True))
    train_pred_input = np.squeeze(np.load(testing_log_saving_path + 'y_pred_train.npy',allow_pickle=True))
    train_pred_input_mx = train_pred_input.max(axis=1)
    labels_ac_input_train = np.squeeze(np.load(label_path + 'y_ac_train.npy',allow_pickle=True))

    labels = [] 
    for kk in range(len(labels_input_train)):
        labels.append(int(labels_input_train[kk]))
     
    labels = np.array(labels)
    
    unique_enc_labels_from_train, indices = np.unique(labels, return_index=True)
    unique_ac_labels_from_train = labels_ac_input_train[indices]
    
    test_in_IDs_1 = np.squeeze(np.load(label_path + 'chip_id_test.npy',allow_pickle=True))
    test_inputs_1 = np.squeeze(np.load(exp_dir + 'EF_test_'+str(num_features)+'.npy',allow_pickle=True))
    test_in_ac_labels_1 = np.squeeze(np.load(label_path + 'y_ac_test.npy',allow_pickle=True))
    test_pred_input = np.squeeze(np.load(testing_log_saving_path + 'y_pred_test.npy',allow_pickle=True))
    test_in_pred_mx = test_pred_input.max(axis=1)
    
    # Decode the labels for val_dataset...
    test_in_arg_mx = np.argmax(test_pred_input,axis=1)
    test_in_pred_ac_labels = []
    for kk in range(len(test_in_arg_mx)):
        test_in_pred_ac_labels.append(unique_ac_labels_from_train[int(test_in_arg_mx[kk])])                                                       
    test_in_pred_ac_labels = np.array(test_in_pred_ac_labels)
    
    # >>>>>>>>>>>>>>... END of decoding labels <<<<<<<<<<<<<<<<
    
    val_in_IDs = np.squeeze(np.load(label_path + 'chip_id_val.npy',allow_pickle=True))
    val_inputs = np.squeeze(np.load(exp_dir + 'EF_val_'+str(num_features)+'.npy',allow_pickle=True))
    val_in_ac_labels = np.squeeze(np.load(label_path + 'y_ac_val.npy',allow_pickle=True))
    val_pred_input = np.squeeze(np.load(testing_log_saving_path + 'y_pred_val.npy',allow_pickle=True))
    val_in_pred_mx = val_pred_input.max(axis=1)
    
    # Decode the labels for val_dataset...
    val_in_arg_mx = np.argmax(val_pred_input,axis=1)
    val_in_pred_ac_labels = []
    for kk in range(len(val_in_arg_mx)):
        val_in_pred_ac_labels.append(unique_ac_labels_from_train[int(val_in_arg_mx[kk])])                                                       
    val_in_pred_ac_labels = np.array(val_in_pred_ac_labels)
    # >>>>>>>>>>>>>>... END of decoding labels <<<<<<<<<<<<<<<<

    test_in_IDs = np.concatenate((test_in_IDs_1,val_in_IDs),axis=0)
    test_inputs = np.concatenate((test_inputs_1,val_inputs),axis=0)
    test_in_ac_labels = np.concatenate((test_in_ac_labels_1,val_in_ac_labels),axis=0)
    test_in_pred_max = np.concatenate((test_in_pred_mx,val_in_pred_mx),axis=0)
    test_in_decoded_labels = np.concatenate((test_in_pred_ac_labels,val_in_pred_ac_labels),axis=0)
    
    # >>>>>>>>>>>>>>>>>>>>. READ OUTD FEATURES <<<<<<<<<<<<<<<<<<<<<<<<<<<<<< Total casese 2801.....
    out_dataset =join_path(project_path,'extracted_features_GSE91/' )
    case_ids_GSE91_inputs = np.squeeze(np.load(out_dataset + 'case_ids.npy',allow_pickle=True))
    input_GSE91_inputs = np.squeeze(np.load(out_dataset + 'EF_test_'+str(num_features)+'.npy',allow_pickle=True))
    labels_ac_GSE91_inputs = np.squeeze(np.load(out_dataset + 'y_ac_labels.npy',allow_pickle=True))
    pred_GSE91_inputs = np.squeeze(np.load(out_dataset + 'y_pred_labels.npy',allow_pickle=True))

    # >>>>>>>>>>>>>>>>>.. Select the some sample randomly... from the entire sample space...
    
    idv_N = case_ids_GSE91_inputs.shape[0] 
    ind_list = [i for i in range(idv_N)]
  
    shuffle(ind_list)    
    sufl_case_ids_GSE91_inputs= case_ids_GSE91_inputs[ind_list]
    sufl_input_GSE91_inputs = input_GSE91_inputs[ind_list,:]
    sufl_labels_ac_GSE91_inputs = labels_ac_GSE91_inputs[ind_list]
    sufl_pred_GSE91_inputs = pred_GSE91_inputs[ind_list]

    # Number of selected samples randomly....>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>> CHECK IN DISTRIBUTION SAMPLES & SELECT FOR TESTING <<<<<<<<<<<<<<<<<<<<<<<<<<<<
    case_num = 2801       # >>>>>>>>>>>>>>>>>>>>>>>>>>You can define the number of cases here ...... for testing ......
    case_ids_GSE91= sufl_case_ids_GSE91_inputs[:case_num]
    input_GSE91 = sufl_input_GSE91_inputs[:case_num,:]
    labels_ac_GSE91 = sufl_labels_ac_GSE91_inputs[:case_num]
    pred_GSE91 = sufl_pred_GSE91_inputs[:case_num]

    
    print('Total cases from SACROMA DB :', len(labels_ac_GSE91))
    caseIDS_in_final_from_GSE91, data_in_final_from_GSE91,labels_in_final_from_GSE91,pred_in_final_from_GSE91, caseIDS_out_final, data_out_final,labels_out_final,pred_out_final_from_GSE91 = select_only_OOD_samples_from_GSE91(case_ids_GSE91, input_GSE91,labels_ac_GSE91,pred_GSE91)
    
    mx_pred_in_final_from_GSE91 = pred_in_final_from_GSE91.max(axis=1)
    mx_pred_out_final_from_GSE91 = pred_out_final_from_GSE91.max(axis=1)

    ## DECODE the IN-DIS. sample from GSE-91 (98 intersected cases discarded)
    test_ind_intersected_arg_mx = np.argmax(pred_in_final_from_GSE91,axis=1)
    test_ind_intersected_pred_ac_labels = []
    for kk in range(len(test_ind_intersected_arg_mx)):
        test_ind_intersected_pred_ac_labels.append(unique_ac_labels_from_train[int(test_ind_intersected_arg_mx[kk])])                                                       
    test_ind_intersected_pred_ac_labels = np.array(test_ind_intersected_pred_ac_labels)

    # Decode the labels for OOD_dataset from GSE91
    test_ood_arg_mx = np.argmax(pred_out_final_from_GSE91,axis=1)
    test_ood_pred_ac_labels = []
    for kk in range(len(test_ood_arg_mx)):
        test_ood_pred_ac_labels.append(unique_ac_labels_from_train[int(test_ood_arg_mx[kk])])                                                       
    test_ood_decoded_labels = np.array(test_ood_pred_ac_labels)
    
    # >>>>>>>>>>>>>>... END of decoding labels <<<<<<<<<<<<<<<<
    #test_out = np.transpose(data_out_final)  
    test_out_inputs = data_out_final 
   
    print('Total IND from SACROMA DB :', len(labels_in_final_from_GSE91))
    print('Total OUTD from SACROMA DB :', len(labels_out_final))

    ## >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>.. APPLY THE OOD  MODEL....<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<
    train = preprocess(train_inputs, labels)

    # calculating the first singular vectors using training features
    first_sing_vecs = []
    labels_for_first_sing_vecs = []
    for l, data in enumerate(train):
        if len(data) != 0:
            u = calculate_sing_vec(data)
            first_sing_vecs.append(u)
            labels_for_first_sing_vecs.append(l)

    #pdb.set_trace()
    first_sing_vecs = np.array(first_sing_vecs)
    labels_for_first_sing_vecs = np.array(labels_for_first_sing_vecs)
    labels_for_first_sing_vecs_exd = np.expand_dims(labels_for_first_sing_vecs,axis=1)
    
    decoded_label_4_idv_class = []
    for kintrain in range(len(labels_for_first_sing_vecs)):
        decoded_label_4_idv_class.append(unique_ac_labels_from_train[int(labels_for_first_sing_vecs[kintrain])])
    
    decoded_label_4_idv_class = np.array(decoded_label_4_idv_class)
    decoded_label_4_idv_class_exd = np.expand_dims(decoded_label_4_idv_class,axis=1)

    matrix_train = np.concatenate((labels_for_first_sing_vecs_exd,decoded_label_4_idv_class_exd,first_sing_vecs),axis=1)
    #matrix_train_trsp = np.transpose(matrix_train)
    df_matrix_train = pd.DataFrame(data=matrix_train)# columns=["IDs", "EC_labels","AC_labels"])
    df_matrix_train.to_csv(join_path(testing_log_saving_path,str(file_name)+'_'+str(case_num)+'_'+str(num_features)+'_train_FSV.csv'))

    ## >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>.. First Singular Vector GEneration is done... OOD  MODEL....<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<
    ## >>>>>>>>>>>>>>>>>>>>>>>>>>>>. GENERATING SCORE FOR THE TRAINING SAMPLES TO PLOT WITH IN DISTRIBUTION<<<<<<<<<<<<<<<<<<<<<<
   
    train_in = preprocess(train_inputs) # THIS TYPE PREPROCESS DATA WITHOUT LABELS 
    score_in_train = OOD_test(train_in, score_func, first_sing_vecs)
    score_in_train_exd = np.expand_dims(score_in_train, axis=0)
    target_in_train = np.zeros_like(train_inputs[:,0])
    
    scores_scaled_in_train = (score_in_train-score_in_train.min())/(score_in_train.max()-score_in_train.min())
    scores_scaled_in_train_exd = np.expand_dims(scores_scaled_in_train,axis=0)
    target_in_train_exd = np.expand_dims(target_in_train,axis=0)
    
    train_ids_exd = np.expand_dims(train_ids,axis=0)
    
    train_pred_input_exd = np.expand_dims(train_pred_input_mx,axis=0)
    labels_ac_input_train_exd = np.expand_dims(labels_ac_input_train,axis=0)
    labels_decoded_train_exd = np.expand_dims(labels_input_train,axis=0)
    ##>>>>>>>>>>>>>>>>>>>...APPLY tSNE for 3D embedding for training sampels <<<<<<<<<<<<<<<<<<<<<<<

    embedded_features_train_2D = applytSNE_dimensionality_reduction(train_inputs,num_tSNE_components)
    embedded_features_train_2D_tSNE_1_exd = np.expand_dims(embedded_features_train_2D[:,0],axis=0)
    embedded_features_train_2D_tSNE_2_exd = np.expand_dims(embedded_features_train_2D[:,1],axis=0)
    embedded_features_train_2D_tSNE_3_exd = np.expand_dims(embedded_features_train_2D[:,2],axis=0)

    #pdb.set_trace()
    
    matrix_train_tested = np.concatenate((train_ids_exd, embedded_features_train_2D_tSNE_1_exd,embedded_features_train_2D_tSNE_2_exd, embedded_features_train_2D_tSNE_3_exd, labels_ac_input_train_exd,train_pred_input_exd, labels_decoded_train_exd, target_in_train_exd,score_in_train_exd,scores_scaled_in_train_exd),axis=0)
    matrix_train_tested = np.transpose(matrix_train_tested)
    
    df_matrix_train_tested = pd.DataFrame(data=matrix_train_tested, columns=["IDs", "tSNE_1","tSNE_2","tSNE_3","AC_labels","DNN_pred","DEC_Labels", "ODA_target", "ODA_pred_wo_scaled", "ODA_pred"])
    print('\n Panda dataframe representation ("IDs", "tSNE123", "AC_labels","DNN_pred", "DEC_Labels", "OODA_targets", "OOD_pred", "OOD_pred_scaled"):')
    print(df_matrix_train_tested.head())
    df_matrix_train_tested.to_csv(join_path(testing_log_saving_path,str(file_name)+'_'+str(case_num)+'_'+str(num_features)+'_train.csv'))
    
    # >>>>>>>>>>>>>>.. Preprocessing the independent IN and OUT distribution samples <<<<<<<<<<<<<<<<<<<<
    test_in = preprocess(test_inputs)
    test_out = preprocess(test_out_inputs)
    test_in_from_GSE91 = preprocess(data_in_final_from_GSE91)

    # >>>>>>>>>>>>>>.... OOD test with IN and OUT DIST. SAMPLES <<<<<<<<<<<<<
    score_in = OOD_test(test_in, score_func, first_sing_vecs)
    target_in = np.zeros_like(score_in)
    score_out = OOD_test(test_out, score_func, first_sing_vecs)
    target_out = np.ones_like(score_out)
    targets = np.concatenate((target_in, target_out))
    scores = np.concatenate((score_in, score_out))
    scores_scaled = (scores-scores.min())/(scores.max()-scores.min())  ### Scaled to 0~1
    scores_scaled_exd = np.expand_dims(scores_scaled,axis=0)   
    #fpr, tpr, thresholds = metrics.roc_curve(targets, scores)
    fpr, tpr, thresholds = metrics.roc_curve(targets, scores_scaled) # after scaling...
    fpr95 = fpr[tpr >= 0.95][0]
    
    # >>>>>>>>>>>>>> >>>>>>>>>>>>>>>>>>>>>>>>>>>>> TESING THE IN SAMPLES FROM GSE91 & EXTENDED <<<<<<<<<<<<<<<<<<<<<< <<<<<<<<<<<<<<<<<
    score_in_from_GSE91 = OOD_test(test_in_from_GSE91, score_func, first_sing_vecs)
    score_in_from_GSE91_exd = np.expand_dims(score_in_from_GSE91,axis=0)
    target_in_from_GSE91 = np.zeros_like(score_in_from_GSE91)  
    target_in_from_GSE91_exd = np.expand_dims(target_in_from_GSE91,axis=0)
    score_in_from_GSE91_scaled = (score_in_from_GSE91-score_in_from_GSE91.min())/(score_in_from_GSE91.max()-score_in_from_GSE91.min())  ### Scaled to 0~1
    score_in_from_GSE91_scaled_exd = np.expand_dims(score_in_from_GSE91_scaled,axis=0)
    
    # >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>.. PRINT THE PERFORMANCE <<<<<<<<<<<<<<<<<<<<<<<<<
    print('\n')
    print('FPR @95TPR:', fpr95)
    print('TNR @95TPR:',1-fpr95)
    print('Detection Error:', np.min(0.5 * (1 - tpr) + 0.5 * fpr))
    print('AUC: ', metrics.auc(fpr, tpr))
    
    testing_log = {}
    testing_log["FPR @95TPR:"] = fpr95
    testing_log["TNP @95TPR:"] = 1-fpr95
    testing_log["Detection_Error:"] = np.min(0.5 * (1 - tpr) + 0.5 * fpr)
    testing_log["AUC"] = metrics.auc(fpr, tpr)
    #testing_log["TTT"] = total_time

    json_file = os.path.join(testing_log_saving_path,str(file_name)+'_'+str(case_num)+'_'+str(num_features)+'.json')
    with open(json_file, 'w') as file_path:
        json.dump(testing_log, file_path, indent=4, sort_keys=True)
        
    # APPLY  tSNE for 3D embedding IN and OUT TESTING SAMPLES

    test_IN_OUT_SAMPLES = np.concatenate((test_inputs,test_out_inputs),axis=0)
    test_IN_OUT_SAMPLES = np.array(test_IN_OUT_SAMPLES)
    embedded_features_test_IN_OUT_2D = applytSNE_dimensionality_reduction(test_IN_OUT_SAMPLES,num_tSNE_components)
    embedded_features_test_IN_OUT_2D_tSNE_1_exd = np.expand_dims(embedded_features_test_IN_OUT_2D[:,0],axis=0)
    embedded_features_test_IN_OUT_2D_tSNE_2_exd = np.expand_dims(embedded_features_test_IN_OUT_2D[:,1],axis=0)
    embedded_features_test_IN_OUT_2D_tSNE_3_exd = np.expand_dims(embedded_features_test_IN_OUT_2D[:,2],axis=0)

    # Prepare the file to save ....
    ids = np.concatenate((test_in_IDs, caseIDS_out_final))
    ids_exd = np.expand_dims(ids,axis=0)
    labels_AC_TEST = np.concatenate((test_in_ac_labels, labels_out_final))
    labels_AC_TEST_exd = np.expand_dims(labels_AC_TEST,axis=0)

    decoded_in_out_labels = np.concatenate((test_in_decoded_labels, test_ood_decoded_labels))
    decoded_in_out_labels_exd = np.expand_dims(decoded_in_out_labels,axis=0)

    ########### >>>>>>>>>>>>>>>>>>>>>>>>>>>. SAVING TESTING LOGS FOR INDEPEDENT TESTSETS <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<
    pred_DNN = np.concatenate((test_in_pred_max, mx_pred_out_final_from_GSE91))
    pred_DNN_exd = np.expand_dims(pred_DNN,axis=0)
    targets_exd = np.expand_dims(targets,axis=0)
    scores_exd = np.expand_dims(scores,axis=0)

    matrix_test = np.concatenate((ids_exd, embedded_features_test_IN_OUT_2D_tSNE_1_exd,embedded_features_test_IN_OUT_2D_tSNE_2_exd, embedded_features_test_IN_OUT_2D_tSNE_3_exd, labels_AC_TEST_exd,pred_DNN_exd, decoded_in_out_labels_exd, targets_exd,scores_exd,scores_scaled_exd),axis=0)
    matrix_test = np.transpose(matrix_test)
    
    df_matrix_test = pd.DataFrame(data=matrix_test, columns=["IDs", "tSNE_1","tSNE_2","tSNE_3","AC_labels","DNN_pred","DEC_Labels", "ODA_target", "ODA_pred_wo_scaled", "ODA_pred"])
    print('\n Panda dataframe representation ("IDs","tSNE123", "AC_labels","DNN_pred", "DEC_Labels", "OODA_targets", "OOD_pred", "OOD_pred_scaled"):')
    print(df_matrix_test.head())
    df_matrix_test.to_csv(join_path(testing_log_saving_path,str(file_name)+'_'+str(case_num)+'_'+str(num_features)+'_test.csv'))
    
    
    ####>>>>>>>>>>>>>>>>>>>>>>>>>>>>>. SAVING the file for IN distribution samples from GSE91 <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<
    # APLY  tSNE for 2D embedding IN and OUT TESTING SAMPLES

    embedded_features_test_IN_from_GSE91 = applytSNE_dimensionality_reduction(data_in_final_from_GSE91,num_tSNE_components)
    embedded_features_test_IN_from_GSE91_tSNE_1_exd = np.expand_dims(embedded_features_test_IN_from_GSE91[:,0],axis=0)
    embedded_features_test_IN_from_GSE91_tSNE_2_exd = np.expand_dims(embedded_features_test_IN_from_GSE91[:,1],axis=0)
    embedded_features_test_IN_from_GSE91_tSNE_3_exd = np.expand_dims(embedded_features_test_IN_from_GSE91[:,2],axis=0)

    #pdb.set_trace()
    
    caseIDS_in_final_from_GSE91_exd = np.expand_dims(caseIDS_in_final_from_GSE91,axis=0)
    test_ind_intersected_pred_ac_labels_exd = np.expand_dims(test_ind_intersected_pred_ac_labels,axis=0)
    decoded_labels_in_final_from_GSE91_exd = np.expand_dims(labels_in_final_from_GSE91,axis=0)
    mx_pred_in_final_from_GSE91_exd = np.expand_dims(mx_pred_in_final_from_GSE91,axis=0)
    
    matrix_in_from_GSE91 = np.concatenate((caseIDS_in_final_from_GSE91_exd, embedded_features_test_IN_from_GSE91_tSNE_1_exd,embedded_features_test_IN_from_GSE91_tSNE_2_exd, 
                                           embedded_features_test_IN_from_GSE91_tSNE_3_exd, test_ind_intersected_pred_ac_labels_exd, mx_pred_in_final_from_GSE91_exd,
                                           decoded_labels_in_final_from_GSE91_exd, target_in_from_GSE91_exd,score_in_from_GSE91_exd,score_in_from_GSE91_scaled_exd),axis=0)
    matrix_in_from_GSE91 = np.transpose(matrix_in_from_GSE91)
    
    df_matrix_in_from_GSE91 = pd.DataFrame(data=matrix_in_from_GSE91, columns=["IDs", "tSNE_1","tSNE_2","tSNE_2","AC_labels","DNN_pred","DEC_Labels", "ODA_target", "ODA_pred_wo_scaled", "ODA_pred"])
    print('\n Panda dataframe representation ("IDs", "AC_labels","DNN_pred", "DEC_Labels", "OODA_targets", "OOD_pred", "OOD_pred_scaled"):')
    print(df_matrix_in_from_GSE91.head())
    df_matrix_in_from_GSE91.to_csv(join_path(testing_log_saving_path,str(file_name)+'_'+str(case_num)+'_'+str(num_features)+'_test_in_from_GSE91.csv'))
    

if __name__ == '__main__':
    main()


