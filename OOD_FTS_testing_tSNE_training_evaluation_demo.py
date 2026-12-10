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

def select_only_OOD_samples_from_SARCOMA(case_ids_sarcoma,input_sarcoma,labels_ac_sarcoma):
    
    IND_labels_SARCOMA_DB = ['CTRL-REA','SBRCT-CIC','SHW','SFT','CHORD','EWS']
    
    caseIDS_in_final = []
    data_in_final = []
    labels_in_final = []

    caseIDS_out_final = []    
    data_out_final = []
    labels_out_final = []
     
    for kk in range(len(labels_ac_sarcoma)):
        idv_labels = labels_ac_sarcoma[kk]
        
        flag2check = idv_labels in IND_labels_SARCOMA_DB
        
        if flag2check == True:
            caseIDS_in_final.append(case_ids_sarcoma[kk])
            data_in_final.append(input_sarcoma[kk])
            labels_in_final.append(labels_ac_sarcoma[kk])
        else:
            caseIDS_out_final.append(case_ids_sarcoma[kk])
            data_out_final.append(input_sarcoma[kk])
            labels_out_final.append(labels_ac_sarcoma[kk])
     
    caseIDS_in_final = np.array(caseIDS_in_final)
    data_in_final = np.array(data_in_final)
    labels_in_final = np.array(labels_in_final)
    
    caseIDS_out_final = np.array(caseIDS_out_final)
    data_out_final = np.array(data_out_final)
    labels_out_final = np.array(labels_out_final)
    
    return caseIDS_in_final, data_in_final,labels_in_final,caseIDS_out_final, data_out_final,labels_out_final


def select_only_OOD_samples_from_GSE91(case_ids_sarcoma,input_sarcoma,labels_ac_sarcoma):
    
    IND_labels_SARCOMA_DB = ['CONTR-REACT','EFT-CIC','SCHW','SFTHMPC','CHORDM','EWS']
    
    caseIDS_in_final = []
    data_in_final = []
    labels_in_final = []

    caseIDS_out_final = []    
    data_out_final = []
    labels_out_final = []
     
    for kk in range(len(labels_ac_sarcoma)):
        idv_labels = labels_ac_sarcoma[kk]
        
        flag2check = idv_labels in IND_labels_SARCOMA_DB
        
        if flag2check == True:
            caseIDS_in_final.append(case_ids_sarcoma[kk])
            data_in_final.append(input_sarcoma[kk])
            labels_in_final.append(labels_ac_sarcoma[kk])
        else:
            caseIDS_out_final.append(case_ids_sarcoma[kk])
            data_out_final.append(input_sarcoma[kk])
            labels_out_final.append(labels_ac_sarcoma[kk])
     
    caseIDS_in_final = np.array(caseIDS_in_final)
    data_in_final = np.array(data_in_final)
    labels_in_final = np.array(labels_in_final)
    
    caseIDS_out_final = np.array(caseIDS_out_final)
    data_out_final = np.array(data_out_final)
    labels_out_final = np.array(labels_out_final)
    
    return caseIDS_in_final, data_in_final,labels_in_final,caseIDS_out_final, data_out_final,labels_out_final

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
    parser.add_argument('--project_name', type=str, default="DNN_GSE91cls_OOD_VA", help='Name of your project')
    # parser.add_argument('--IND_beta_path', type=str, default="/home/malom/stjude_projects/XAI_CNN_DNAM/CNV_DNAM_91cls_CNN/database/beta_408K_DNAM_91cls_GDB.npy/", help='Dataset you are using.')
    # parser.add_argument('--IND_labels_path', type=str, default="/home/malom/stjude_projects/XAI_CNN_DNAM/CNV_DNAM_91cls_CNN/database/final_idat_actual_labels_color_codes_classes91.npy/", help='Dataset you are using.')
    # parser.add_argument('--OUTND_beta_path', type=str, default="/home/malom/stjude_projects/XAI_CNN_DNAM/SARCOMA_DNAM_65cls_CNN/database/final_DB/", help='Dataset you are using.')
    
    #parser.add_argument('--path', default="WideResNet-CIFAR10", type=str,
    #                    help='path to model')
    parser.add_argument('--in_dataset', default="/Users/malom/Desktop/zahangir/projects/OOD_UA_DNAM/experimental_logs/DNMC_91cls_GDB_50000_probs_408K/extracted_features_GSE91/", type=str,
                        help='out-of-distribution dataset')
    parser.add_argument('--in_labels_dataset', default="/Users/malom/Desktop/zahangir/projects/OOD_UA_DNAM/experimental_logs/DNMC_91cls_GDB_50000_probs_408K/train_test_set/", type=str,
                        help='out-of-distribution dataset')
    parser.add_argument('--out_dataset', default="/Users/malom/Desktop/zahangir/projects/OOD_UA_DNAM/experimental_logs/DNMC_91cls_GDB_50000_probs_408K/extracted_features_SARCOMA/", type=str,
                        help='out-of-distribution dataset')
    
    args = parser.parse_args()
    
    project_name = args.project_name
    # make necessary directory for storing log files...
    if not os.path.isdir("%s/%s"%("experimental_logs",project_name)):
        os.makedirs("%s/%s"%("experimental_logs",project_name))
    
    project_path = join_path('experimental_logs/', project_name+'/')
    
    if not os.path.isdir("%s/%s"%(project_path,"training")):
        os.makedirs("%s/%s"%(project_path,"training"))
        os.makedirs("%s/%s"%(project_path,"testing"))
        os.makedirs("%s/%s"%(project_path,"train_test_set"))
        os.makedirs("%s/%s"%(project_path,"train_model"))
        os.makedirs("%s/%s"%(project_path,"extracted_features"))
        os.makedirs("%s/%s"%(project_path,"extracted_features_OUTD"))
    
    
    # create all necessary path for saving log files
    training_log_saving_path = join_path(project_path,'training/')
    
    testing_log_saving_path = join_path(project_path,'testing/')
    if not os.path.isdir("%s/%s"%(testing_log_saving_path,"IND_testing")):
        os.makedirs("%s/%s"%(testing_log_saving_path,"IND_testing"))
        os.makedirs("%s/%s"%(testing_log_saving_path,"OUTD_testing"))
        os.makedirs("%s/%s"%(testing_log_saving_path,"VM_testing"))

    
    testing_log_saving_path_IND = join_path(testing_log_saving_path,'IND_testing/')
    testing_log_saving_path_OUTD = join_path(testing_log_saving_path,'OUTD_testing/')
    testing_log_saving_path_VM = join_path(testing_log_saving_path,'VM_testing/')

    train_test_saving_path = join_path(project_path,'train_test_set/')
    traned_model_saving_path = join_path(project_path,'train_model/')

    

    ### >>>>>>>>>>>>>>>>>>>>>>>>>>> Assign path and preprocssing.... ....
    
    args = parser.parse_args()
    exp_dir =  args.in_dataset
    label_path = args.in_labels_dataset
    out_dataset = args.out_dataset

    print(exp_dir)
    print(out_dataset)

    #process_features(exp_dir, label_dir, out_data)

    ###### >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>
#def process_features(exp_dir,label_path, out_dataset):
    
    number_pca = 25
    
    train_ids = np.squeeze(np.load(label_path + 'chip_id_train.npy',allow_pickle=True))
    train_inputs = np.squeeze(np.load(exp_dir + 'EF_train_200.npy',allow_pickle=True))
    #train_PCA = apply_PCA_on_DL_features(train_inputs, number_pca)
    #print('Train shape after PCA :', train_PCA.shape)
    # >>>>>>>>>>>>>>>>>>>>. READ IND FEATURES <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<
    case_ids_sarcoma = np.squeeze(np.load(out_dataset + 'case_ids.npy',allow_pickle=True))
    input_sarcoma = np.squeeze(np.load(out_dataset + 'EF_test_SARCOMA_200.npy',allow_pickle=True))
    labels_ac_sarcoma = np.squeeze(np.load(out_dataset + 'y_ac_labels.npy',allow_pickle=True))
    
    print('Total cases from SACROMA DB :', len(labels_ac_sarcoma))
    caseIDS_in_final, data_in_final,labels_in_final,caseIDS_out_final, data_out_final,labels_out_final = select_only_OOD_samples_from_SARCOMA(case_ids_sarcoma, input_sarcoma,labels_ac_sarcoma)
    
    test_out = data_out_final   
    test_SARCOMA_input = data_out_final
    #test_out = data_in_final
    test_out_PCA = apply_PCA_on_DL_features(test_out, number_pca)
    print('Test OOD shape after PCA :', test_out_PCA.shape)
    print('Total IND from SACROMA DB :', len(labels_in_final))
    print('Total OUTD from SACROMA DB :', len(labels_out_final))

    

    test_inputs = np.squeeze(np.load(exp_dir + 'EF_test_200.npy',allow_pickle=True))
    #test_in_PCA = apply_PCA_on_DL_features(test_in, number_pca)
    #print('Test IND shape after PCA :', test_in_PCA.shape)
    test_in_IDs = np.squeeze(np.load(label_path + 'chip_id_test.npy',allow_pickle=True))
    test_in_ac_labels = np.squeeze(np.load(label_path + 'y_ac_test.npy',allow_pickle=True))

    labels_input_train = np.squeeze(np.load(label_path + 'y_train.npy',allow_pickle=True))

    labels = [] 
    for kk in range(len(labels_input_train)):
        labels.append(int(labels_input_train[kk]))
     
    labels = np.array(labels)
    
     
    train = preprocess(train_inputs, labels)
    test_out = preprocess(test_out)
    test_in = preprocess(test_inputs)

    # calculating the first singular vectors using training features
    first_sing_vecs = []
    for l, data in enumerate(train):
        if len(data) != 0:
            u = calculate_sing_vec(data)
            first_sing_vecs.append(u)

    first_sing_vecs = np.array(first_sing_vecs)
    
    
    # OOD test
    score_in = OOD_test(test_in, score_func, first_sing_vecs)
    target_in = np.zeros_like(score_in)
    target_in_train = np.zeros_like(train_inputs[:,0])


    score_out = OOD_test(test_out, score_func, first_sing_vecs)
    target_out = np.ones_like(score_out)

    targets = np.concatenate((target_in, target_out))
    scores = np.concatenate((score_in, score_out))

    scores_scaled = (scores-scores.min())/(scores.max()-scores.min())
    scores_scaled_exd = np.expand_dims(scores_scaled,axis=0)

    fpr, tpr, thresholds = metrics.roc_curve(targets, scores)
    #fpr, tpr, thresholds = metrics.roc_curve(targets, scores_scaled) # after scaling...
    fpr95 = fpr[tpr >= 0.95][0]
    
    print('\n')
    print('Results without applying PCA')
    print('FPR @95TPR:', fpr95)
    print('Detection Error:', np.min(0.5 * (1 - tpr) + 0.5 * fpr))
    print('AUC: ', metrics.auc(fpr, tpr))
    
    # Prepare the file to save ....
    ids = np.concatenate((test_in_IDs, caseIDS_out_final))
    ids_exd = np.expand_dims(ids,axis=0)
    labels_AC_TEST = np.concatenate((test_in_ac_labels, labels_out_final))
    labels_AC_TEST_exd = np.expand_dims(labels_AC_TEST,axis=0)
    
    targets_exd = np.expand_dims(targets,axis=0)
    scores_exd = np.expand_dims(scores,axis=0)

    matrix = np.concatenate((ids_exd, labels_AC_TEST_exd,targets_exd,scores_exd,scores_scaled_exd),axis=0)
    matrix = np.transpose(matrix)
    df_matrix = pd.DataFrame(data=matrix, columns=["IDs", "Labels","Targets", "Predicted", "Predicted_scaled"])
    print('\n Panda dataframe representation (IDs, Labels, Targets, Prediction, and Scale_prediction):')
    print(df_matrix.head())
    df_matrix.to_csv('OOD_analysis_results_with_scaled_prediction.csv')
    
    ## >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>...... Apply  tSNE for dimenstionality reduction for the layer representation analysis.....<<<<<<<<<<<<<<<<<<<<<<<<<<<
    
    pdb.set_trace()
    # Apply tSNE .................
    # num_cmpnt = 3
    # tsne_train_in = applytSNE_dimensionality_reduction(train_inputs,num_cmpnt)
    # tsne_train_in = preprocess(tsne_train_in, labels)
    # tsne_test_in = applytSNE_dimensionality_reduction(test_inputs,num_cmpnt)
    # tsne_test_in = preprocess(tsne_test_in)
    # tsne_test_out = applytSNE_dimensionality_reduction(test_out,num_cmpnt)
    # tsne_test_out = preprocess(tsne_test_out)
    
    ## Apply UMAP
    
    
    num_cmpnt = 20
    tsne_train_in = applyUMAP_dimensionality_reduction(train_inputs,num_cmpnt)
    tsne_train_in = preprocess(tsne_train_in, labels)
    tsne_test_in = applyUMAP_dimensionality_reduction(test_inputs,num_cmpnt)
    tsne_test_in = preprocess(tsne_test_in)
    tsne_test_out = applyUMAP_dimensionality_reduction(test_out,num_cmpnt)
    tsne_test_out = preprocess(tsne_test_out)
    
     # calculating the first singular vectors using training features
    tsne_first_sing_vecs = []
    for l, data in enumerate(tsne_train_in):
        if len(data) != 0:
            u = calculate_sing_vec(data)
            tsne_first_sing_vecs.append(u)

    tsne_first_sing_vecs = np.array(tsne_first_sing_vecs)
    
    
    # OOD test
    tsne_score_in = OOD_test(tsne_test_in, score_func, tsne_first_sing_vecs)
    tsne_target_in = np.zeros_like(tsne_score_in)
    #target_in_train = np.zeros_like(train_VN[:,0])
    tsne_score_out = OOD_test(tsne_test_out, score_func, tsne_first_sing_vecs)
    tsne_target_out = np.ones_like(tsne_score_out)

    # merge outputs.....
    tsne_targets = np.concatenate((tsne_target_in, tsne_target_out))
    tsne_scores = np.concatenate((tsne_score_in, tsne_score_out))

    tsne_scores_scaled = (tsne_scores-tsne_scores.min())/(tsne_scores.max()-tsne_scores.min())
    tsne_scores_scaled_exd = np.expand_dims(tsne_scores_scaled,axis=0)

    fpr, tpr, thresholds = metrics.roc_curve(tsne_targets, tsne_scores)
    #fpr, tpr, thresholds = metrics.roc_curve(targets, scores_scaled) # after scaling...
    fpr95 = fpr[tpr >= 0.95][0]
    
    print('\n')
    print('Results without applying PCA')
    print('FPR @95TPR:', fpr95)
    print('Detection Error:', np.min(0.5 * (1 - tpr) + 0.5 * fpr))
    print('AUC: ', metrics.auc(fpr, tpr))
    
    # Prepare the file to save ....
    ids = np.concatenate((test_in_IDs, caseIDS_out_final))
    ids_exd = np.expand_dims(ids,axis=0)
    labels_AC_TEST = np.concatenate((test_in_ac_labels, labels_out_final))
    labels_AC_TEST_exd = np.expand_dims(labels_AC_TEST,axis=0)
    
    tsne_targets_exd = np.expand_dims(tsne_targets,axis=0)
    tsne_scores_exd = np.expand_dims(tsne_scores,axis=0)
    

    pdb.set_trace()

    matrix = np.concatenate((ids_exd, labels_AC_TEST_exd,tsne_targets_exd,tsne_scores_exd,tsne_scores_scaled_exd),axis=0)
    matrix = np.transpose(matrix)
    df_matrix = pd.DataFrame(data=matrix, columns=["IDs", "Labels","Targets", "Predicted", "Predicted_scaled"])
    print('\n Panda dataframe representation (IDs, Labels, Targets, Prediction, and Scale_prediction):')
    print(df_matrix.head())
    df_matrix.to_csv('OOD_analysis_results_with_scaled_prediction_with_tSNE.csv')
    
    
    
    
    #ts_ftrs_saving_path = join_path(features_saving_sarcoma_path,'EF_test_'+test_sample_from+layer_name.split('_')[0]+'.npy')
    
    # # >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>.. APPLY PCA before analysing <<<<<<<<<<<<<<<<<<<<<<,
    
    # train_PCA = preprocess(train_PCA, labels)
    # test_out_PCA = preprocess(test_out_PCA)
    # test_in_PCA = preprocess(test_in_PCA)

    # # calculating the first singular vectors using training features
    # first_sing_vecs_PCA = []
    # for l, data in enumerate(train_PCA):
    #     if len(data) != 0:
    #         u = calculate_sing_vec(data)
    #         first_sing_vecs_PCA.append(u)

    # first_sing_vecs_PCA = np.array(first_sing_vecs_PCA)
    
    # pdb.set_trace()
    
    # # OOD test
    # score_in_PCA = OOD_test(test_in_PCA, score_func, first_sing_vecs_PCA)
    # target_in_PCA = np.zeros_like(score_in_PCA)

    # score_out_PCA = OOD_test(test_out_PCA, score_func, first_sing_vecs_PCA)
    # target_out_PCA = np.ones_like(score_out_PCA)

    # targets_PCA = np.concatenate((target_in_PCA, target_out_PCA))
    # scores_PCA = np.concatenate((score_in_PCA, score_out_PCA))

    # fpr, tpr, thresholds = metrics.roc_curve(targets_PCA, scores_PCA)
    # fpr95 = fpr[tpr >= 0.95][0]
    
    # print('Results after applying PCA')
    # print('FPR @95TPR:', fpr95)
    # print('Detection Error:', np.min(0.5 * (1 - tpr) + 0.5 * fpr))
    # print('AUC: ', metrics.auc(fpr, tpr))



if __name__ == '__main__':
    main()


