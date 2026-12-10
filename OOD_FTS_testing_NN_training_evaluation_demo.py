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


# parser = argparse.ArgumentParser()
# parser.add_argument('--project_name', type=str, default="DNMC_91cls_GDB_50000_probs_408K", help='Name of your project')
# parser.add_argument('--test_dataset_path', type=str, default="/home/malom/stjude_projects/XAI_CNN_DNAM/SARCOMA_DNAM_65cls_CNN/database/final_DB/", help='Dataset you are using.')
# args = parser.parse_args()

# # make necessary directory for storing log files...
# if not os.path.isdir("%s/%s"%("experimental_logs",args.project_name)):
#     os.makedirs("%s/%s"%("experimental_logs",args.project_name))

# project_path = join_path('experimental_logs/', args.project_name+'/')

# if not os.path.isdir("%s/%s"%(project_path,"training")):
#     os.makedirs("%s/%s"%(project_path,"training"))
#     os.makedirs("%s/%s"%(project_path,"testing"))
#     os.makedirs("%s/%s"%(project_path,"weights"))
#     os.makedirs("%s/%s"%(project_path,"train_test_set"))
#     os.makedirs("%s/%s"%(project_path,"train_model"))
#     os.makedirs("%s/%s"%(project_path,"extracted_features"))

# # create all necessary path for saving log files
# training_log_saving_path = join_path(project_path,'training/')
# testing_log_saving_path = join_path(project_path,'testing/')
# weight_saving_path = join_path(project_path,'weights/')
# train_test_saving_path = join_path(project_path,'train_test_set/')
# traned_model_saving_path = join_path(project_path,'train_model/')
# features_saving_path = join_path(project_path,'extracted_features/')

# ### >>>>>>>>>>>>>>>>>>>>>>>>>>. CREATING DIRECTORY TO SAVE THE FEATURES & CASE_IDS and Labels for SARCOMA <<<<<<<<<<<<<<<<<<<<<,
# if not os.path.isdir("%s/%s"%(project_path,"extracted_features_SARCOMA")):
#     os.makedirs("%s/%s"%(project_path,"extracted_features_SARCOMA"))
    
# features_saving_sarcoma_path = join_path(project_path,'extracted_features_SARCOMA/')


def main():
    
    parser = argparse.ArgumentParser(description='Evaluating Out-of-distribution Detection')
    parser.add_argument('--project_name', type=str, default="DNN_GSE91cls_OOD_VA", help='Name of your project')
    # parser.add_argument('--IND_beta_path', type=str, default="/home/malom/stjude_projects/XAI_CNN_DNAM/CNV_DNAM_91cls_CNN/database/beta_408K_DNAM_91cls_GDB.npy/", help='Dataset you are using.')
    # parser.add_argument('--IND_labels_path', type=str, default="/home/malom/stjude_projects/XAI_CNN_DNAM/CNV_DNAM_91cls_CNN/database/final_idat_actual_labels_color_codes_classes91.npy/", help='Dataset you are using.')
    # parser.add_argument('--OUTND_beta_path', type=str, default="/home/malom/stjude_projects/XAI_CNN_DNAM/SARCOMA_DNAM_65cls_CNN/database/final_DB/", help='Dataset you are using.')
    
    #parser.add_argument('--path', default="WideResNet-CIFAR10", type=str,
    #                    help='path to model')
    parser.add_argument('--in_dataset', default="/Users/malom/Desktop/zahangir/projects/OOD_UA_DNAM/experimental_logs/DNMC_91cls_GDB_50000_probs_408K/extracted_features/", type=str,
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
    
    ## >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>...... Apply  DNN model... vertical representation......for the layer representation analysis.....<<<<<<<<<<<<<<<<<<<<<<<<<<<
    
    #pdb.set_trace()
    # TRAIN ID distribution data.....
    #train_in_ids = np.concatenate((train_ids,test_in_IDs),axis=0)
    #train_in_data = np.concatenate((train_inputs,test_inputs),axis=0)
    #train_in_labels = np.concatenate((target_in_train,target_in),axis=0)
    
    train_in_ids =train_ids
    train_in_data = train_inputs
    train_in_labels = target_in_train
    
    train_in_ac_labels = []
    train_in_enc_labels = []

    for kk in range(len(train_in_labels)):
        train_in_ac_labels.append('IN')
        train_in_enc_labels.append(0)
    train_in_ac_labels = np.array(train_in_ac_labels)   
    train_in_enc_labels = np.array(train_in_enc_labels)
    
    # TRAIN OUT distribution data.....
    N = len(target_out) 
    ind_list = [i for i in range(N)]
    shuffle(ind_list)   
    
    ids_OOD_for_testing_sf = case_ids_sarcoma[ind_list]
    data_OOD_for_testing_sf = test_SARCOMA_input[ind_list,:]
    ac_labels_OOD_for_testing_sf = labels_ac_sarcoma[ind_list]
    
    ids_OOD_for_testing = ids_OOD_for_testing_sf[:200]
    data_OOD_for_testing = data_OOD_for_testing_sf[:200,:]
    ac_labels_OOD_for_testing = ac_labels_OOD_for_testing_sf[:200]
    #labels_new = y_encoded_data[ind_list]
    
    
    train_out_data = test_SARCOMA_input
    train_out_labels = target_out
    train_out_ac_labels = []
    train_out_enc_labels = []

    for kk in range(len(train_out_labels)):
        train_out_ac_labels.append('OUT')
        train_out_enc_labels.append(1)
    train_out_ac_labels = np.array(train_out_ac_labels)  
    train_out_enc_labels = np.array(train_out_enc_labels)
    
    
    case_Ids = np.concatenate((train_in_ids,case_ids_sarcoma),axis = 0)
    x_data = np.concatenate((train_in_data,train_out_data),axis = 0)
    y_data = np.concatenate((train_in_enc_labels,train_out_enc_labels),axis = 0)
    y_ac_data = np.concatenate((train_in_ac_labels,train_out_ac_labels),axis = 0)

    number_of_features = 200
    x_train, y_train, y_ac_train, x_val, y_val, y_ac_val, x_test, y_test, y_ac_test = dataset_utils.prepared_train_testing_dnam_dataset_wrt_classes_with_feature_extraction(case_Ids, x_data, y_ac_data, y_data, number_of_features, train_test_saving_path)
    
    #DNN_models
    
    classes = np.unique(y_ac_test)
    print("Name of classes are : "+str(classes))
    num_classes = len(classes)
    print("\n Number of classes is : "+str(num_classes))
    
    N = x_train.shape[0] 
    print(N)
    y_train_one_hot = keras.utils.to_categorical(y_train, num_classes)
    y_val_one_hot = keras.utils.to_categorical(y_val, num_classes)
    y_test_one_hot = keras.utils.to_categorical(y_test, num_classes)
    
    
    print("Testing labels : ")
    print(y_test_one_hot.shape)
    
    ##>>>>>>>>>>>>>>>>>>>>>.. CREATE THE DNN MODEL <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<
    input_dim = 200
    num_classes = int(len(classes))
    
    model = DNN_models.TINY_VERTICAL_OOD_DNN_model(input_dim,num_classes)
    print('Summary of the model :')
    model.summary()
    
    # simple early stopping
    es = EarlyStopping(monitor='val_loss', mode='min', verbose=1, patience=100)
    # Saving weights..
    ms_path = join_path(traned_model_saving_path,'best_model_91classes_final.h5')
    mc = ModelCheckpoint(ms_path, monitor='val_accuracy', mode='max', verbose=1, save_best_only=True)
    opt = SGD(lr=0.0001, decay=1e-6, momentum=0.9, nesterov=True) #opt = SGD(lr=0.0001)
    model.compile(loss = "categorical_crossentropy", optimizer = opt,metrics=['accuracy'])
    #t_start = time.time()
    history = model.fit(x_train, y_train_one_hot,
                    epochs=150,
                    batch_size=4,
                    shuffle=True,
                    validation_data=(x_val, y_val_one_hot),verbose=1,callbacks=[es, mc])
                    #callbacks=[TensorBoard(log_dir='/tmp_log/', histogram_freq=0, write_graph=False)])
   #t_end = time.time()
   #total_time = t_end - t_start
    
    #print('Total training time:', total_time)
    ms_path_final = join_path(traned_model_saving_path,'DNAM_class91_class_final.h5')
    model.save(ms_path_final)
    
    #plot the loss and accuracy
    plt.plot(history.history['accuracy'])
    plt.plot(history.history['val_accuracy'])
    plt.legend(['training', 'validation'], loc = 'upper left')
    plt.title('Training and validation accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.show()
    
    train_log_fig = join_path(training_log_saving_path,'class99_train_val_accuracy_final.png')
    plt.savefig(train_log_fig,dpi=200)
    # saving the log values ....
    training_log = {}
    training_log["Model_loss"] = history.history['loss']
    training_log["accuracy"] = history.history['accuracy']
    training_log["val_loss"] = history.history['val_loss']
    training_log["val_accuracy"] = history.history['val_accuracy']
    #training_log["TTT"] = total_time
    
    json_file = os.path.join(training_log_saving_path,'training_log_class91_final.json')
    with open(json_file, 'w') as file_path:
        json.dump(training_log, file_path, indent=4, sort_keys=True)
        
    
    #futils.feature_extraction_with_pretrained_models_IND(model,x_train,x_val,x_test,testing_log_saving_path_VM)

    #test_sample_from = 'SARCOMA_'
    pdb.set_trace()
    
    layer_dict = dict([(layer.name,layer) for layer in model.layers])
    layer_name = '25_layer'
    feature_extractor = Model(inputs=model.inputs,outputs=layer_dict[layer_name].output)
    
    X_train_feature = feature_extractor.predict(x_train)
    X_train_feature = np.array(X_train_feature)
    
    # independent test cases ....
    X_test_feature_INN = feature_extractor.predict(test_inputs)
    X_test_IND = np.array(X_test_feature_INN)
    
    X_test_feature_OUT = feature_extractor.predict(data_OOD_for_testing)
    X_test_OUT = np.array(X_test_feature_OUT)
    
 
    ##>>>>>>>>>>>>>>>>>>>>>>>>>>>>>. TESTING of VN--ODT <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<
    
    train_VN = preprocess(X_train_feature)
    test_in_VN = preprocess(X_test_IND)
    test_out_VN = preprocess(X_test_OUT)


    # calculating the first singular vectors using training features
    first_sing_vecs = []
    for l, data in enumerate(train_VN):
        if len(data) != 0:
            u = calculate_sing_vec(data)
            first_sing_vecs.append(u)

    first_sing_vecs = np.array(first_sing_vecs)
    
    
    # OOD test
    score_in_VN = OOD_test(test_in_VN, score_func, first_sing_vecs)
    target_in_VN = np.zeros_like(score_in_VN)
    #target_in_train = np.zeros_like(train_VN[:,0])


    score_out_VN = OOD_test(test_out_VN, score_func, first_sing_vecs)
    target_out_VN = np.ones_like(score_out_VN)

    targets_VN = np.concatenate((target_in_VN, target_out_VN))
    scores_VN = np.concatenate((score_in_VN, score_out_VN))

    scores_scaled_VN = (scores_VN-scores_VN.min())/(scores_VN.max()-scores_VN.min())
    scores_scaled_VN_exd = np.expand_dims(scores_scaled_VN,axis=0)

    fpr, tpr, thresholds = metrics.roc_curve(targets_VN, scores_VN)
    #fpr, tpr, thresholds = metrics.roc_curve(targets, scores_scaled) # after scaling...
    fpr95 = fpr[tpr >= 0.95][0]
    
    print('\n')
    print('Results without applying PCA')
    print('FPR @95TPR:', fpr95)
    print('Detection Error:', np.min(0.5 * (1 - tpr) + 0.5 * fpr))
    print('AUC: ', metrics.auc(fpr, tpr))
    
    # Prepare the file to save ....
    ids_VN = np.concatenate((test_in_IDs, ids_OOD_for_testing))
    ids_VN_exd = np.expand_dims(ids_VN,axis=0)
    labels_AC_TEST_VN = np.concatenate((test_in_ac_labels, ac_labels_OOD_for_testing))
    labels_AC_TEST_VN_exd = np.expand_dims(labels_AC_TEST_VN,axis=0)
    
    targets_VN_exd = np.expand_dims(targets_VN,axis=0)
    scores_VN_exd = np.expand_dims(scores_VN,axis=0)

    pdb.set_trace()

    matrix = np.concatenate((ids_VN_exd, labels_AC_TEST_VN_exd,targets_VN_exd,scores_VN_exd,scores_scaled_VN_exd),axis=0)
    matrix = np.transpose(matrix)
    df_matrix = pd.DataFrame(data=matrix, columns=["IDs", "Labels","Targets", "Predicted", "Predicted_scaled"])
    print('\n Panda dataframe representation (IDs, Labels, Targets, Prediction, and Scale_prediction):')
    print(df_matrix.head())
    df_matrix.to_csv('OOD_analysis_results_with_scaled_prediction_VN.csv')
    
    
    
    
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


if __name__ == '__main__':
    main()


