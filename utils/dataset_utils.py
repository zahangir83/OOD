#!/usr/bin/env python2
# -*- coding: utf-8 -*-
"""
Created on Wed Feb 28 20:57:07 2018
@author: zahangir
"""
import numpy as np
import os
import glob
#from keras.preprocessing.image import ImageDataGenerator
import cv2
from os.path import join as join_path
import pdb
from collections import defaultdict
#from skimage.transform import resize
#import shutil
import json
from json import JSONEncoder
import scipy.ndimage as ndimage
from random import shuffle
from sklearn.feature_selection import SelectKBest, chi2, f_classif
from sklearn import preprocessing

kernel = np.ones((7,7), np.uint8) 

allowed_extensions = ['*.png', '*.jpg', '*.jpeg', '*.bmp','*.mat','*.tif']

#abspath = os.path.dirname(os.path.abspath(__file__))

save = True

#valid_images = ['.svs','.jpg']

class NumpyArrayEncoder(JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return JSONEncoder.default(self, obj)
    

def preprocess_input(x0):
    x = x0 / 255.
    x -= 0.5
    x *= 2.
    return x

def samples_normalization (x_data, y_data):
    x_data = x_data.astype('float32')
    mean = np.mean(x_data)  # mean for data centering
    std = np.std(x_data)  # std for data normalization
    x_data -= mean
    x_data /= std
    
    y_data = y_data.astype('float32')
    y_data /= 255.  # scale masks to [0, 1]
    return x_data,y_data,mean,std

def split_data_train_val (ac_x_data,x_data,y_data):

    sample_count = len(x_data)   
    train_size = int(sample_count * 4.5 // 5)    
    
    ac_x_train = ac_x_data[:train_size]
    x_train = x_data[:train_size]
    y_train = y_data[:train_size]
    
    ac_x_val = ac_x_data[train_size:]
    x_val = x_data[train_size:]
    y_val = y_data[train_size:]
    
    return ac_x_train,x_train,y_train,ac_x_val,x_val,y_val


def refine_dataset_13_classes(x_path,y_path,dataset_saving_path): 
    
    data = np.load(x_path)
    data = np.transpose(data) 
    labels = np.load(y_path)    
    idat_idloc = labels[:,0]
    #actual_labels4 = labels[1]
    #encoded_labels4 = labels[2]   
    actual_labels14 = labels[:,4]
    #encoded_labels14 = labels[2]
    
    selected_beta = np.zeros((2063,438370), dtype=float)
    
    selected_idat = []
    selected_ac_labels13 = []
    extra_samples = []
    
    #pdb.set_trace()
    k = 0
    for i, idv_ac_label in enumerate(actual_labels14):
        if idv_ac_label != 'NA':
            #selected_beta.append(data[i,:])
            print('Processing for row number :', str(i))
            selected_beta[k,:] = data[i,:]
            selected_idat.append(idat_idloc[i])
            selected_ac_labels13.append(actual_labels14[i])
            k = k+1
        else:
            extra_samples.append(data[i,:])
            
    #pdb.set_trace()
    selected_idat = np.array(selected_idat)
    selected_beta = np.array(selected_beta)
    selected_ac_labels13 = np.array(selected_ac_labels13)
    extra_samples = np.array(extra_samples)
    
    # fn_selected_beta_path = join_path(dataset_saving_path,'selected_beta_stjude13.npy')
    # fn_selected_idat_path = join_path(dataset_saving_path,'selected_idat_stjude13.npy')
    # fn_selected_ac_labels_path = join_path(dataset_saving_path,'seelcted_ac_stjude13.npy')
    # fn_extra_beta_path = join_path(dataset_saving_path,'extra_samples_beta_stjude13.npy')
       
    # np.save(fn_selected_beta_path,selected_beta)
    # np.save(fn_selected_idat_path,selected_idat)
    # np.save(fn_selected_ac_labels_path,selected_ac_labels13)
    # np.save(fn_extra_beta_path,extra_samples)
    
    return selected_idat,selected_beta,selected_ac_labels13

def refine_dataset_91_classes(x_path,y_path,dataset_saving_path): 
    
    beta = np.load(x_path)
    #beta = np.transpose(data) 
    idat_labels = np.load(y_path)    
    idat = idat_labels[:,0]
    ac_labels_91 = idat_labels[:,2]
    #encoded_labels4 = labels[2]   
    color_codes_91 = idat_labels[:,3]
    #encoded_labels14 = labels[2]

            
    #pdb.set_trace()
    idat = np.array(idat)
    beta = np.array(beta)
    ac_labels_91 = np.array(ac_labels_91)
    color_codes_91 = np.array(color_codes_91)
    
    # fn_selected_beta_path = join_path(dataset_saving_path,'beta_gDB86.npy')
    # fn_selected_idat_path = join_path(dataset_saving_path,'idat_gDB86.npy')
    # fn_selected_ac_labels_path = join_path(dataset_saving_path,'ac_labels91_gDB86.npy')
    # fn_extra_beta_path = join_path(dataset_saving_path,'color_codes91_gDB86.npy')
       
    # np.save(fn_selected_beta_path,beta)
    # np.save(fn_selected_idat_path,idat)
    # np.save(fn_selected_ac_labels_path,ac_labels_91)
    # np.save(fn_extra_beta_path,color_codes_91)
    
    return idat,beta,ac_labels_91,color_codes_91

def prepared_train_testing_dnam_dataset_wrt_classes(idat, x_data, y_data, y_encoded_data, train_test_saving_path):
        
    end_labels = np.unique(y_encoded_data)
    
    train_idat_chip_id = []
    train_beta = []
    train_y_ac = []
    train_y_encoded = []
  
    val_idat_chip_id = []
    val_beta = []
    val_y_ac = []
    val_y_encoded = []
     
    test_idat_chip_id = []
    test_beta = []
    test_y_ac = []
    test_y_encoded = []
    
    for k in range(len(end_labels)):      
        idv_label = end_labels[k]   
        idx_for_idv_class = np.where(y_encoded_data == idv_label)
        
        print('The class is '+str(idv_label)+' and found samples: '+str(np.array(idx_for_idv_class).shape[1]))
        
        idat_for_idv_class = idat[idx_for_idv_class]
        beta_for_idv_class = x_data[idx_for_idv_class]
        y_data_for_idv_class = y_data[idx_for_idv_class]
        y_encoded_data_for_idv_class = y_encoded_data[idx_for_idv_class]
        
        idv_N = y_data_for_idv_class.shape[0] 
        ind_list = [i for i in range(idv_N)]
  
        shuffle(ind_list)    
        
        idv_idat_chip_id= idat_for_idv_class[ind_list]
        idv_beta = beta_for_idv_class[ind_list,:]
        idv_y_ac_labels = y_data_for_idv_class[ind_list]
        idv_y_encoded_labels = y_encoded_data_for_idv_class[ind_list]
        
        N = idv_y_ac_labels.shape[0] 
        train_end = int(N*0.80)
        val_test_samples = N - train_end 
        val_samples = int(val_test_samples*0.5)
        
        # training samples.....  
        idv_idat_chip_id_train = idv_idat_chip_id[0:train_end]
        idv_x_train = idv_beta[0:train_end,:]
        idv_y_ac_train = idv_y_ac_labels[0:train_end]
        idv_y_encoded_train = idv_y_encoded_labels[0:train_end]

        # .. Validation samples......
        idv_idat_chip_id_val = idv_idat_chip_id[train_end:train_end+val_samples]
        idv_x_val = idv_beta[train_end:train_end+val_samples,:]
        idv_y_ac_val = idv_y_ac_labels[train_end:train_end+val_samples]
        idv_y_encoded_val= idv_y_encoded_labels[train_end:train_end+val_samples]
        
        # testing sampels....
        test_start = train_end+val_samples
        idv_idat_chip_id_test = idv_idat_chip_id[test_start:]
        idv_x_test = idv_beta[test_start:,:]
        idv_y_ac_test = idv_y_ac_labels[test_start:]
        idv_y_encoded_test = idv_y_encoded_labels[test_start:]
        
        #pdb.set_trace()
        
        if k == 0:         
            train_idat_chip_id = idv_idat_chip_id_train
            train_beta = idv_x_train
            train_y_ac = idv_y_ac_train
            train_y_encoded = idv_y_encoded_train
          
            val_idat_chip_id = idv_idat_chip_id_val
            val_beta = idv_x_val
            val_y_ac = idv_y_ac_val
            val_y_encoded = idv_y_encoded_val
             
            test_idat_chip_id = idv_idat_chip_id_test
            test_beta = idv_x_test
            test_y_ac = idv_y_ac_test
            test_y_encoded = idv_y_encoded_test
        else:
            
            train_idat_chip_id = np.concatenate((train_idat_chip_id, idv_idat_chip_id_train), axis = 0)
            train_beta = np.concatenate((train_beta, idv_x_train), axis = 0)
            train_y_ac = np.concatenate((train_y_ac, idv_y_ac_train), axis = 0)
            train_y_encoded = np.concatenate((train_y_encoded, idv_y_encoded_train), axis = 0)
            #val_idat_chip_id = idv_idat_chip_id_val
            #val_beta = idv_x_val
            #val_y_ac = idv_y_ac_val
            #val_y_encoded = idv_y_encoded_val   
            val_idat_chip_id = np.concatenate((val_idat_chip_id, idv_idat_chip_id_val), axis = 0)
            val_beta = np.concatenate((val_beta, idv_x_val), axis = 0)
            val_y_ac = np.concatenate((val_y_ac, idv_y_ac_val), axis = 0)
            val_y_encoded = np.concatenate((val_y_encoded, idv_y_encoded_val), axis = 0)
            # test_idat_chip_id = idv_idat_chip_id_test
            # test_beta = idv_x_test
            # test_y_ac = idv_y_ac_test
            # test_y_encoded = idv_y_encoded_test 
            test_idat_chip_id = np.concatenate((test_idat_chip_id, idv_idat_chip_id_test), axis = 0)
            test_beta = np.concatenate((test_beta, idv_x_test), axis = 0)
            test_y_ac = np.concatenate((test_y_ac, idv_y_ac_test), axis = 0)
            test_y_encoded = np.concatenate((test_y_encoded, idv_y_encoded_test), axis = 0)
        
        
        
        # train_idat_chip_id.append(idv_idat_chip_id_train)
        # train_beta.append(idv_x_train)
        # train_y_ac.append(idv_y_ac_train)
        # train_y_encoded.append(idv_y_encoded_train)
      
        # val_idat_chip_id.append(idv_idat_chip_id_val)
        # val_beta.append(idv_x_val)
        # val_y_ac.append(idv_y_ac_val)
        # val_y_encoded.append(idv_y_encoded_val)
         
        # test_idat_chip_id.append(idv_idat_chip_id_test)
        # test_beta.append(idv_x_test)
        # test_y_ac.append(idv_y_ac_test)
        # test_y_encoded.append(idv_y_encoded_test)
   
    #pdb.set_trace()
    
    train_idat_chip_id = np.array(train_idat_chip_id)
    train_beta = np.array(train_beta)
    train_y_encoded = np.array(train_y_encoded)
    train_y_ac = np.array(train_y_ac)
    
    N_train = train_y_encoded.shape[0] 
    ind_list_train = [i for i in range(N_train)]    
    shuffle(ind_list_train)  
    idat_chip_id_train= train_idat_chip_id[ind_list_train]     
    x_train = train_beta[ind_list_train,:]
    y_train = train_y_encoded[ind_list_train]
    y_ac_train = train_y_ac[ind_list_train]
    
    x_train_sp = join_path(train_test_saving_path,'x_train.npy')
    y_train_sp = join_path(train_test_saving_path,'y_train.npy')
    y_ac_train_sp = join_path(train_test_saving_path,'y_ac_train.npy')
    chip_id_train_sp = join_path(train_test_saving_path,'chip_id_train.npy')
    
    np.save(x_train_sp,x_train)
    np.save(y_train_sp,y_train)
    np.save(y_ac_train_sp,y_ac_train)
    np.save(chip_id_train_sp,idat_chip_id_train)
    
    # .. Validation samples......
    
    val_idat_chip_id = np.array(val_idat_chip_id)
    val_beta = np.array(val_beta)
    val_y_encoded = np.array(val_y_encoded)
    val_y_ac = np.array(val_y_ac)
    
    N_val = val_y_encoded.shape[0] 
    ind_list_val = [i for i in range(N_val)]    
    shuffle(ind_list_val)  
    idat_chip_id_val= val_idat_chip_id[ind_list_val]     
    x_val = val_beta[ind_list_val,:]
    y_val = val_y_encoded[ind_list_val]
    y_ac_val = val_y_ac[ind_list_val]
      
    x_val_sp = join_path(train_test_saving_path,'x_val.npy')
    y_val_sp = join_path(train_test_saving_path,'y_val.npy')
    y_ac_val_sp = join_path(train_test_saving_path,'y_ac_val.npy')
    chip_id_val_sp = join_path(train_test_saving_path,'chip_id_val.npy')
    
    np.save(x_val_sp,x_val)
    np.save(y_val_sp,y_val)
    np.save(y_ac_val_sp,y_ac_val)
    np.save(chip_id_val_sp,idat_chip_id_val)
     
    # testing sampels....    
    
    test_idat_chip_id = np.array(test_idat_chip_id)
    test_beta = np.array(test_beta)
    test_y_encoded = np.array(test_y_encoded)
    test_y_ac = np.array(test_y_ac)
    
    N_test = test_y_encoded.shape[0] 
    ind_list_test = [i for i in range(N_test)]    
    shuffle(ind_list_test)  
    idat_chip_id_test= test_idat_chip_id[ind_list_test]     
    x_test = test_beta[ind_list_test,:]
    y_test = test_y_encoded[ind_list_test]
    y_ac_test = test_y_ac[ind_list_test]
    
       
    x_test_sp = join_path(train_test_saving_path,'x_test.npy')
    y_test_sp = join_path(train_test_saving_path,'y_test.npy')
    y_ac_test_sp = join_path(train_test_saving_path,'y_ac_test.npy')
    chip_id_test_sp = join_path(train_test_saving_path,'chip_id_test.npy')

    #y_test_one_hot_sp = join_path(train_test_saving_path,'class14_final_y_test_one_hot.npy')
    
    np.save(x_test_sp,x_test)
    np.save(y_test_sp,y_test)
    np.save(y_ac_test_sp,y_ac_test)
    np.save(chip_id_test_sp,idat_chip_id_test)
     
    return x_train, y_train, y_ac_train, x_val, y_val, y_ac_val, x_test, y_test, y_ac_test


def prepared_train_testing_dnam_dataset_wrt_classes_with_feature_extraction(idat, x_data, y_data, y_encoded_data, number_of_features, train_test_saving_path):
        
    end_labels = np.unique(y_encoded_data)
    
    train_idat_chip_id = []
    train_beta = []
    train_y_ac = []
    train_y_encoded = []
  
    val_idat_chip_id = []
    val_beta = []
    val_y_ac = []
    val_y_encoded = []
     
    test_idat_chip_id = []
    test_beta = []
    test_y_ac = []
    test_y_encoded = []
    
    X = x_data 
    y = y_encoded_data        
    selector = SelectKBest(chi2, k=number_of_features)
    X_new_chi2 = selector.fit_transform(X, y)
    cols_final = selector.get_support(indices=True)
    print('Original dimension of the input:',X_new_chi2.shape)
        # >>>>>>>.  >>>>> Second method ...<<<< .... <<<<<<<<
    probs_log_sp = join_path(train_test_saving_path,'probs_cref_ids_50K.npy')
    np.save(probs_log_sp,cols_final)
    
    x_data = X_new_chi2
    
    for k in range(len(end_labels)):      
        idv_label = end_labels[k]   
        idx_for_idv_class = np.where(y_encoded_data == idv_label)
        
        print('The class is '+str(idv_label)+' and found samples: '+str(np.array(idx_for_idv_class).shape[1]))
        
        idat_for_idv_class = idat[idx_for_idv_class]
        beta_for_idv_class = x_data[idx_for_idv_class]
        y_data_for_idv_class = y_data[idx_for_idv_class]
        y_encoded_data_for_idv_class = y_encoded_data[idx_for_idv_class]
        
        idv_N = y_data_for_idv_class.shape[0] 
        ind_list = [i for i in range(idv_N)]
  
        shuffle(ind_list)    
        
        idv_idat_chip_id= idat_for_idv_class[ind_list]
        idv_beta = beta_for_idv_class[ind_list,:]
        idv_y_ac_labels = y_data_for_idv_class[ind_list]
        idv_y_encoded_labels = y_encoded_data_for_idv_class[ind_list]
        

        
        N = idv_y_ac_labels.shape[0] 
        train_end = int(N*0.80)
        val_test_samples = N - train_end 
        val_samples = int(val_test_samples*0.5)
        
        # training samples.....  
        idv_idat_chip_id_train = idv_idat_chip_id[0:train_end]
        idv_x_train = idv_beta[0:train_end,:]
        idv_y_ac_train = idv_y_ac_labels[0:train_end]
        idv_y_encoded_train = idv_y_encoded_labels[0:train_end]

        # .. Validation samples......
        idv_idat_chip_id_val = idv_idat_chip_id[train_end:train_end+val_samples]
        idv_x_val = idv_beta[train_end:train_end+val_samples,:]
        idv_y_ac_val = idv_y_ac_labels[train_end:train_end+val_samples]
        idv_y_encoded_val= idv_y_encoded_labels[train_end:train_end+val_samples]
        
        # testing sampels....
        test_start = train_end+val_samples
        idv_idat_chip_id_test = idv_idat_chip_id[test_start:]
        idv_x_test = idv_beta[test_start:,:]
        idv_y_ac_test = idv_y_ac_labels[test_start:]
        idv_y_encoded_test = idv_y_encoded_labels[test_start:]
        
        #pdb.set_trace()
        
        if k == 0:         
            train_idat_chip_id = idv_idat_chip_id_train
            train_beta = idv_x_train
            train_y_ac = idv_y_ac_train
            train_y_encoded = idv_y_encoded_train
          
            val_idat_chip_id = idv_idat_chip_id_val
            val_beta = idv_x_val
            val_y_ac = idv_y_ac_val
            val_y_encoded = idv_y_encoded_val
             
            test_idat_chip_id = idv_idat_chip_id_test
            test_beta = idv_x_test
            test_y_ac = idv_y_ac_test
            test_y_encoded = idv_y_encoded_test
        else:
            
            train_idat_chip_id = np.concatenate((train_idat_chip_id, idv_idat_chip_id_train), axis = 0)
            train_beta = np.concatenate((train_beta, idv_x_train), axis = 0)
            train_y_ac = np.concatenate((train_y_ac, idv_y_ac_train), axis = 0)
            train_y_encoded = np.concatenate((train_y_encoded, idv_y_encoded_train), axis = 0)
            #val_idat_chip_id = idv_idat_chip_id_val
            #val_beta = idv_x_val
            #val_y_ac = idv_y_ac_val
            #val_y_encoded = idv_y_encoded_val   
            val_idat_chip_id = np.concatenate((val_idat_chip_id, idv_idat_chip_id_val), axis = 0)
            val_beta = np.concatenate((val_beta, idv_x_val), axis = 0)
            val_y_ac = np.concatenate((val_y_ac, idv_y_ac_val), axis = 0)
            val_y_encoded = np.concatenate((val_y_encoded, idv_y_encoded_val), axis = 0)
            # test_idat_chip_id = idv_idat_chip_id_test
            # test_beta = idv_x_test
            # test_y_ac = idv_y_ac_test
            # test_y_encoded = idv_y_encoded_test 
            test_idat_chip_id = np.concatenate((test_idat_chip_id, idv_idat_chip_id_test), axis = 0)
            test_beta = np.concatenate((test_beta, idv_x_test), axis = 0)
            test_y_ac = np.concatenate((test_y_ac, idv_y_ac_test), axis = 0)
            test_y_encoded = np.concatenate((test_y_encoded, idv_y_encoded_test), axis = 0)
        
        
        
        # train_idat_chip_id.append(idv_idat_chip_id_train)
        # train_beta.append(idv_x_train)
        # train_y_ac.append(idv_y_ac_train)
        # train_y_encoded.append(idv_y_encoded_train)
      
        # val_idat_chip_id.append(idv_idat_chip_id_val)
        # val_beta.append(idv_x_val)
        # val_y_ac.append(idv_y_ac_val)
        # val_y_encoded.append(idv_y_encoded_val)
         
        # test_idat_chip_id.append(idv_idat_chip_id_test)
        # test_beta.append(idv_x_test)
        # test_y_ac.append(idv_y_ac_test)
        # test_y_encoded.append(idv_y_encoded_test)
   
    #pdb.set_trace()
    
    train_idat_chip_id = np.array(train_idat_chip_id)
    train_beta = np.array(train_beta)
    train_y_encoded = np.array(train_y_encoded)
    train_y_ac = np.array(train_y_ac)
    
    N_train = train_y_encoded.shape[0] 
    ind_list_train = [i for i in range(N_train)]    
    shuffle(ind_list_train)  
    idat_chip_id_train= train_idat_chip_id[ind_list_train]     
    x_train = train_beta[ind_list_train,:]
    y_train = train_y_encoded[ind_list_train]
    y_ac_train = train_y_ac[ind_list_train]
    
    x_train_sp = join_path(train_test_saving_path,'x_train.npy')
    y_train_sp = join_path(train_test_saving_path,'y_train.npy')
    y_ac_train_sp = join_path(train_test_saving_path,'y_ac_train.npy')
    chip_id_train_sp = join_path(train_test_saving_path,'chip_id_train.npy')
    
    np.save(x_train_sp,x_train)
    np.save(y_train_sp,y_train)
    np.save(y_ac_train_sp,y_ac_train)
    np.save(chip_id_train_sp,idat_chip_id_train)
    
    # .. Validation samples......
    
    val_idat_chip_id = np.array(val_idat_chip_id)
    val_beta = np.array(val_beta)
    val_y_encoded = np.array(val_y_encoded)
    val_y_ac = np.array(val_y_ac)
    
    N_val = val_y_encoded.shape[0] 
    ind_list_val = [i for i in range(N_val)]    
    shuffle(ind_list_val)  
    idat_chip_id_val= val_idat_chip_id[ind_list_val]     
    x_val = val_beta[ind_list_val,:]
    y_val = val_y_encoded[ind_list_val]
    y_ac_val = val_y_ac[ind_list_val]
      
    x_val_sp = join_path(train_test_saving_path,'x_val.npy')
    y_val_sp = join_path(train_test_saving_path,'y_val.npy')
    y_ac_val_sp = join_path(train_test_saving_path,'y_ac_val.npy')
    chip_id_val_sp = join_path(train_test_saving_path,'chip_id_val.npy')
    
    np.save(x_val_sp,x_val)
    np.save(y_val_sp,y_val)
    np.save(y_ac_val_sp,y_ac_val)
    np.save(chip_id_val_sp,idat_chip_id_val)
     
    # testing sampels....    
    
    test_idat_chip_id = np.array(test_idat_chip_id)
    test_beta = np.array(test_beta)
    test_y_encoded = np.array(test_y_encoded)
    test_y_ac = np.array(test_y_ac)
    
    N_test = test_y_encoded.shape[0] 
    ind_list_test = [i for i in range(N_test)]    
    shuffle(ind_list_test)  
    idat_chip_id_test= test_idat_chip_id[ind_list_test]     
    x_test = test_beta[ind_list_test,:]
    y_test = test_y_encoded[ind_list_test]
    y_ac_test = test_y_ac[ind_list_test]
    
       
    x_test_sp = join_path(train_test_saving_path,'x_test.npy')
    y_test_sp = join_path(train_test_saving_path,'y_test.npy')
    y_ac_test_sp = join_path(train_test_saving_path,'y_ac_test.npy')
    chip_id_test_sp = join_path(train_test_saving_path,'chip_id_test.npy')

    #y_test_one_hot_sp = join_path(train_test_saving_path,'class14_final_y_test_one_hot.npy')
    
    np.save(x_test_sp,x_test)
    np.save(y_test_sp,y_test)
    np.save(y_ac_test_sp,y_ac_test)
    np.save(chip_id_test_sp,idat_chip_id_test)
     
    return x_train, y_train, y_ac_train, x_val, y_val, y_ac_val, x_test, y_test, y_ac_test

def prepared_train_testing_dataset_13classes(idat, x_data, y_data, y_encoded_data, train_test_saving_path):
    
    N = y_data.shape[0] 
    ind_list = [i for i in range(N)]
    shuffle(ind_list)   
    
    idat_chip_id= idat[ind_list]
    data_new = x_data[ind_list,:]
    ac_labels_new = y_data[ind_list]
    labels_new = y_encoded_data[ind_list]
    
    
    y_data = ac_labels_new
    y_encoded_data = labels_new
    

    #labels_new = y_data
    # Find NAN in the dataset and replace with mean values...>>>>>>>>>>>.
    #array_has_nan = np.isnan(data_new)
    print(np.isnan(data_new).any())
    #print(array_has_nan)
    where_are_NaNs = np.isnan(data_new)
    data_new[where_are_NaNs] = 0.5 
    
    train_end = int(N*0.8)
    val_test_samples = N - train_end 
    val_samples = int(val_test_samples*0.3)
    
    # training samples.....    
    x_train = data_new[0:train_end,:]
    y_train = y_encoded_data[0:train_end]
    y_ac_train = y_data[0:train_end]
    idat_chip_id_train = idat_chip_id[0:train_end]
    #y_train_one_hot = y_one_hot_encoded_data[0:train_end,:]
    
    x_train_sp = join_path(train_test_saving_path,'x_train.npy')
    y_train_sp = join_path(train_test_saving_path,'y_train.npy')
    y_ac_train_sp = join_path(train_test_saving_path,'y_ac_train.npy')
    chip_id_train_sp = join_path(train_test_saving_path,'chip_id_train.npy')
    
    np.save(x_train_sp,x_train)
    np.save(y_train_sp,y_train)
    np.save(y_ac_train_sp,y_ac_train)
    np.save(chip_id_train_sp,idat_chip_id_train)
    
    # .. Validation samples......
    x_val = data_new[train_end:train_end+val_samples,:]
    y_val = y_encoded_data[train_end:train_end+val_samples]
    y_ac_val = y_data[train_end:train_end+val_samples]
    idat_chip_id_val = idat_chip_id[train_end:train_end+val_samples]

    #y_val_one_hot = y_one_hot_encoded_data[train_end+1:train_end+val_samples,:]
      
    x_val_sp = join_path(train_test_saving_path,'x_val.npy')
    y_val_sp = join_path(train_test_saving_path,'y_val.npy')
    y_ac_val_sp = join_path(train_test_saving_path,'y_ac_val.npy')
    chip_id_val_sp = join_path(train_test_saving_path,'chip_id_val.npy')
    
    np.save(x_val_sp,x_val)



    np.save(y_val_sp,y_val)
    np.save(y_ac_val_sp,y_ac_val)
    np.save(chip_id_val_sp,idat_chip_id_val)
     
    # testing sampels....
    test_start = train_end+val_samples
    x_test = data_new[test_start:,:]
    y_test = y_encoded_data[test_start:]
    y_ac_test = y_data[test_start:]
    idat_chip_id_test = idat_chip_id[test_start:]
       
    x_test_sp = join_path(train_test_saving_path,'x_test.npy')
    y_test_sp = join_path(train_test_saving_path,'y_test.npy')
    y_ac_test_sp = join_path(train_test_saving_path,'y_ac_test.npy')
    chip_id_test_sp = join_path(train_test_saving_path,'chip_id_test.npy')

    #y_test_one_hot_sp = join_path(train_test_saving_path,'class14_final_y_test_one_hot.npy')
    
    np.save(x_test_sp,x_test)
    np.save(y_test_sp,y_test)
    np.save(y_ac_test_sp,y_ac_test)
    np.save(chip_id_test_sp,idat_chip_id_test)
     
    return x_train, y_train, y_ac_train, x_val, y_val, y_ac_val, x_test, y_test, y_ac_test

def vec2mat_R(data, mat_dim):
    
    n,f_n = data.shape
    # Convert 1D array to a 2D numpy array of 256 rows and 256 columns (individual features)
    data_mat = []
    for k in range(n):
        idv_vec = data[k,:]
        arr_2d = np.reshape(idv_vec, mat_dim)
        data_mat.append(arr_2d)
    
    data_mat = np.array(data_mat)
    data_mat = np.expand_dims(data_mat, axis=-1)

    return data_mat
    
def vec2mat_C(data, mat_dim):
    
    n,f_n = data.shape
    # Convert 1D array to a 2D numpy array of 256 rows and 256 columns (individual features)
    data_mat = []
    for k in range(n):
        idv_vec = data[k,:]
        arr_2d = np.reshape(idv_vec, mat_dim, order='C')
        data_mat.append(arr_2d)
    
    data_mat = np.array(data_mat)
    data_mat = np.expand_dims(data_mat, axis=-1)

    return data_mat
        
    

def prepared_train_testing_dnam_dataset_wrt_classes_with_feature_extraction_for_CNN(idat, x_data, y_data, y_encoded_data, number_of_features, mat_dim, train_test_saving_path):
        
    end_labels = np.unique(y_encoded_data)
    
    train_idat_chip_id = []
    train_beta = []
    train_y_ac = []
    train_y_encoded = []
  
    val_idat_chip_id = []
    val_beta = []
    val_y_ac = []
    val_y_encoded = []
     
    test_idat_chip_id = []
    test_beta = []
    test_y_ac = []
    test_y_encoded = []
    
    X = x_data 
    y = y_encoded_data        
    selector = SelectKBest(chi2, k=number_of_features)
    X_new_chi2 = selector.fit_transform(X, y)
    cols_final = selector.get_support(indices=True)
    print('Original dimension of the input:',X_new_chi2.shape)
        # >>>>>>>.  >>>>> Second method ...<<<< .... <<<<<<<<
    probs_log_sp = join_path(train_test_saving_path,'probs_cref_ids_50K.npy')
    np.save(probs_log_sp,cols_final)
    
    x_data_v = X_new_chi2
    
    #pdb.set_trace()
    #mat_dim = (256,256)
    x_data = vec2mat_R(x_data_v, mat_dim)
        
    for k in range(len(end_labels)):      
        idv_label = end_labels[k]   
        idx_for_idv_class = np.where(y_encoded_data == idv_label)
        
        print('The class is '+str(idv_label)+' and found samples: '+str(np.array(idx_for_idv_class).shape[1]))
        
        idat_for_idv_class = idat[idx_for_idv_class]
        beta_for_idv_class = x_data[idx_for_idv_class]
        y_data_for_idv_class = y_data[idx_for_idv_class]
        y_encoded_data_for_idv_class = y_encoded_data[idx_for_idv_class]
        
        idv_N = y_data_for_idv_class.shape[0] 
        ind_list = [i for i in range(idv_N)]
  
        shuffle(ind_list)    
        
        idv_idat_chip_id= idat_for_idv_class[ind_list]
        idv_beta = beta_for_idv_class[ind_list,:,:,:]
        idv_y_ac_labels = y_data_for_idv_class[ind_list]
        idv_y_encoded_labels = y_encoded_data_for_idv_class[ind_list]
        

        
        N = idv_y_ac_labels.shape[0] 
        train_end = int(N*0.80)
        val_test_samples = N - train_end 
        val_samples = int(val_test_samples*0.5)
        
        # training samples.....  
        idv_idat_chip_id_train = idv_idat_chip_id[0:train_end]
        idv_x_train = idv_beta[0:train_end,:,:,:]
        idv_y_ac_train = idv_y_ac_labels[0:train_end]
        idv_y_encoded_train = idv_y_encoded_labels[0:train_end]

        # .. Validation samples......
        idv_idat_chip_id_val = idv_idat_chip_id[train_end:train_end+val_samples]
        idv_x_val = idv_beta[train_end:train_end+val_samples,:,:,:]
        idv_y_ac_val = idv_y_ac_labels[train_end:train_end+val_samples]
        idv_y_encoded_val= idv_y_encoded_labels[train_end:train_end+val_samples]
        
        # testing sampels....
        test_start = train_end+val_samples
        idv_idat_chip_id_test = idv_idat_chip_id[test_start:]
        idv_x_test = idv_beta[test_start:,:,:,:]
        idv_y_ac_test = idv_y_ac_labels[test_start:]
        idv_y_encoded_test = idv_y_encoded_labels[test_start:]
        
        #pdb.set_trace()
        
        if k == 0:         
            train_idat_chip_id = idv_idat_chip_id_train
            train_beta = idv_x_train
            train_y_ac = idv_y_ac_train
            train_y_encoded = idv_y_encoded_train
          
            val_idat_chip_id = idv_idat_chip_id_val
            val_beta = idv_x_val
            val_y_ac = idv_y_ac_val
            val_y_encoded = idv_y_encoded_val
             
            test_idat_chip_id = idv_idat_chip_id_test
            test_beta = idv_x_test
            test_y_ac = idv_y_ac_test
            test_y_encoded = idv_y_encoded_test
        else:
            
            train_idat_chip_id = np.concatenate((train_idat_chip_id, idv_idat_chip_id_train), axis = 0)
            train_beta = np.concatenate((train_beta, idv_x_train), axis = 0)
            train_y_ac = np.concatenate((train_y_ac, idv_y_ac_train), axis = 0)
            train_y_encoded = np.concatenate((train_y_encoded, idv_y_encoded_train), axis = 0)
            #val_idat_chip_id = idv_idat_chip_id_val
            #val_beta = idv_x_val
            #val_y_ac = idv_y_ac_val
            #val_y_encoded = idv_y_encoded_val   
            val_idat_chip_id = np.concatenate((val_idat_chip_id, idv_idat_chip_id_val), axis = 0)
            val_beta = np.concatenate((val_beta, idv_x_val), axis = 0)
            val_y_ac = np.concatenate((val_y_ac, idv_y_ac_val), axis = 0)
            val_y_encoded = np.concatenate((val_y_encoded, idv_y_encoded_val), axis = 0)
            # test_idat_chip_id = idv_idat_chip_id_test
            # test_beta = idv_x_test
            # test_y_ac = idv_y_ac_test
            # test_y_encoded = idv_y_encoded_test 
            test_idat_chip_id = np.concatenate((test_idat_chip_id, idv_idat_chip_id_test), axis = 0)
            test_beta = np.concatenate((test_beta, idv_x_test), axis = 0)
            test_y_ac = np.concatenate((test_y_ac, idv_y_ac_test), axis = 0)
            test_y_encoded = np.concatenate((test_y_encoded, idv_y_encoded_test), axis = 0)
        
        
        
        # train_idat_chip_id.append(idv_idat_chip_id_train)
        # train_beta.append(idv_x_train)
        # train_y_ac.append(idv_y_ac_train)
        # train_y_encoded.append(idv_y_encoded_train)
      
        # val_idat_chip_id.append(idv_idat_chip_id_val)
        # val_beta.append(idv_x_val)
        # val_y_ac.append(idv_y_ac_val)
        # val_y_encoded.append(idv_y_encoded_val)
         
        # test_idat_chip_id.append(idv_idat_chip_id_test)
        # test_beta.append(idv_x_test)
        # test_y_ac.append(idv_y_ac_test)
        # test_y_encoded.append(idv_y_encoded_test)
   
    #pdb.set_trace()
    
    train_idat_chip_id = np.array(train_idat_chip_id)
    train_beta = np.array(train_beta)
    train_y_encoded = np.array(train_y_encoded)
    train_y_ac = np.array(train_y_ac)
    
    N_train = train_y_encoded.shape[0] 
    ind_list_train = [i for i in range(N_train)]    
    shuffle(ind_list_train)  
    idat_chip_id_train= train_idat_chip_id[ind_list_train]     
    x_train = train_beta[ind_list_train,:]
    y_train = train_y_encoded[ind_list_train]
    y_ac_train = train_y_ac[ind_list_train]
    
    x_train_sp = join_path(train_test_saving_path,'x_train.npy')
    y_train_sp = join_path(train_test_saving_path,'y_train.npy')
    y_ac_train_sp = join_path(train_test_saving_path,'y_ac_train.npy')
    chip_id_train_sp = join_path(train_test_saving_path,'chip_id_train.npy')
    
    np.save(x_train_sp,x_train)
    np.save(y_train_sp,y_train)
    np.save(y_ac_train_sp,y_ac_train)
    np.save(chip_id_train_sp,idat_chip_id_train)
    
    # .. Validation samples......
    
    val_idat_chip_id = np.array(val_idat_chip_id)
    val_beta = np.array(val_beta)
    val_y_encoded = np.array(val_y_encoded)
    val_y_ac = np.array(val_y_ac)
    
    N_val = val_y_encoded.shape[0] 
    ind_list_val = [i for i in range(N_val)]    
    shuffle(ind_list_val)  
    idat_chip_id_val= val_idat_chip_id[ind_list_val]     
    x_val = val_beta[ind_list_val,:]
    y_val = val_y_encoded[ind_list_val]
    y_ac_val = val_y_ac[ind_list_val]
      
    x_val_sp = join_path(train_test_saving_path,'x_val.npy')
    y_val_sp = join_path(train_test_saving_path,'y_val.npy')
    y_ac_val_sp = join_path(train_test_saving_path,'y_ac_val.npy')
    chip_id_val_sp = join_path(train_test_saving_path,'chip_id_val.npy')
    
    np.save(x_val_sp,x_val)
    np.save(y_val_sp,y_val)
    np.save(y_ac_val_sp,y_ac_val)
    np.save(chip_id_val_sp,idat_chip_id_val)
     
    # testing sampels....    
    
    test_idat_chip_id = np.array(test_idat_chip_id)
    test_beta = np.array(test_beta)
    test_y_encoded = np.array(test_y_encoded)
    test_y_ac = np.array(test_y_ac)
    
    N_test = test_y_encoded.shape[0] 
    ind_list_test = [i for i in range(N_test)]    
    shuffle(ind_list_test)  
    idat_chip_id_test= test_idat_chip_id[ind_list_test]     
    x_test = test_beta[ind_list_test,:]
    y_test = test_y_encoded[ind_list_test]
    y_ac_test = test_y_ac[ind_list_test]
    
       
    x_test_sp = join_path(train_test_saving_path,'x_test.npy')
    y_test_sp = join_path(train_test_saving_path,'y_test.npy')
    y_ac_test_sp = join_path(train_test_saving_path,'y_ac_test.npy')
    chip_id_test_sp = join_path(train_test_saving_path,'chip_id_test.npy')

    #y_test_one_hot_sp = join_path(train_test_saving_path,'class14_final_y_test_one_hot.npy')
    
    np.save(x_test_sp,x_test)
    np.save(y_test_sp,y_test)
    np.save(y_ac_test_sp,y_ac_test)
    np.save(chip_id_test_sp,idat_chip_id_test)
     
    return x_train, y_train, y_ac_train, x_val, y_val, y_ac_val, x_test, y_test, y_ac_test

def prepared_train_testing_dataset_13classes(idat, x_data, y_data, y_encoded_data, train_test_saving_path):
    
    N = y_data.shape[0] 
    ind_list = [i for i in range(N)]
    shuffle(ind_list)   
    
    idat_chip_id= idat[ind_list]
    data_new = x_data[ind_list,:]
    ac_labels_new = y_data[ind_list]
    labels_new = y_encoded_data[ind_list]
    
    
    y_data = ac_labels_new
    y_encoded_data = labels_new
    

    #labels_new = y_data
    # Find NAN in the dataset and replace with mean values...>>>>>>>>>>>.
    #array_has_nan = np.isnan(data_new)
    print(np.isnan(data_new).any())
    #print(array_has_nan)
    where_are_NaNs = np.isnan(data_new)
    data_new[where_are_NaNs] = 0.5 
    
    train_end = int(N*0.8)
    val_test_samples = N - train_end 
    val_samples = int(val_test_samples*0.3)
    
    # training samples.....    
    x_train = data_new[0:train_end,:]
    y_train = y_encoded_data[0:train_end]
    y_ac_train = y_data[0:train_end]
    idat_chip_id_train = idat_chip_id[0:train_end]
    #y_train_one_hot = y_one_hot_encoded_data[0:train_end,:]
    
    x_train_sp = join_path(train_test_saving_path,'x_train.npy')
    y_train_sp = join_path(train_test_saving_path,'y_train.npy')
    y_ac_train_sp = join_path(train_test_saving_path,'y_ac_train.npy')
    chip_id_train_sp = join_path(train_test_saving_path,'chip_id_train.npy')
    
    np.save(x_train_sp,x_train)
    np.save(y_train_sp,y_train)
    np.save(y_ac_train_sp,y_ac_train)
    np.save(chip_id_train_sp,idat_chip_id_train)
    
    # .. Validation samples......
    x_val = data_new[train_end:train_end+val_samples,:]
    y_val = y_encoded_data[train_end:train_end+val_samples]
    y_ac_val = y_data[train_end:train_end+val_samples]
    idat_chip_id_val = idat_chip_id[train_end:train_end+val_samples]

    #y_val_one_hot = y_one_hot_encoded_data[train_end+1:train_end+val_samples,:]
      
    x_val_sp = join_path(train_test_saving_path,'x_val.npy')
    y_val_sp = join_path(train_test_saving_path,'y_val.npy')
    y_ac_val_sp = join_path(train_test_saving_path,'y_ac_val.npy')
    chip_id_val_sp = join_path(train_test_saving_path,'chip_id_val.npy')
    
    np.save(x_val_sp,x_val)



    np.save(y_val_sp,y_val)
    np.save(y_ac_val_sp,y_ac_val)
    np.save(chip_id_val_sp,idat_chip_id_val)
     
    # testing sampels....
    test_start = train_end+val_samples
    x_test = data_new[test_start:,:]
    y_test = y_encoded_data[test_start:]
    y_ac_test = y_data[test_start:]
    idat_chip_id_test = idat_chip_id[test_start:]
       
    x_test_sp = join_path(train_test_saving_path,'x_test.npy')
    y_test_sp = join_path(train_test_saving_path,'y_test.npy')
    y_ac_test_sp = join_path(train_test_saving_path,'y_ac_test.npy')
    chip_id_test_sp = join_path(train_test_saving_path,'chip_id_test.npy')

    #y_test_one_hot_sp = join_path(train_test_saving_path,'class14_final_y_test_one_hot.npy')
    
    np.save(x_test_sp,x_test)
    np.save(y_test_sp,y_test)
    np.save(y_ac_test_sp,y_ac_test)
    np.save(chip_id_test_sp,idat_chip_id_test)
     
    return x_train, y_train, y_ac_train, x_val, y_val, y_ac_val, x_test, y_test, y_ac_test



def prepared_train_testing_dataset_91_classes_wcc(idat, x_data, y_data, y_encoded_data, color_codes, train_test_saving_path):
    
    N = y_data.shape[0] 
    ind_list = [i for i in range(N)]
    shuffle(ind_list)   
    
    idat_chip_id= idat[ind_list]
    data_new = x_data[ind_list,:]
    ac_labels_new = y_data[ind_list]
    labels_new = y_encoded_data[ind_list]
    color_new = color_codes[ind_list]
    
    y_data = ac_labels_new
    y_encoded_data = labels_new
    

    #labels_new = y_data
    # Find NAN in the dataset and replace with mean values...>>>>>>>>>>>.
    #array_has_nan = np.isnan(data_new)
    print(np.isnan(data_new).any())
    #print(array_has_nan)
    where_are_NaNs = np.isnan(data_new)
    data_new[where_are_NaNs] = 0.5 
    
    train_end = int(N*0.8)
    val_test_samples = N - train_end 
    val_samples = int(val_test_samples*0.3)
    
    # training samples.....    
    x_train = data_new[0:train_end,:]
    y_train = y_encoded_data[0:train_end]
    y_ac_train = y_data[0:train_end]
    idat_chip_id_train = idat_chip_id[0:train_end]
    color_codes_train = color_new[0:train_end,:]
    
    x_train_sp = join_path(train_test_saving_path,'x_train.npy')
    y_train_sp = join_path(train_test_saving_path,'y_train.npy')
    y_ac_train_sp = join_path(train_test_saving_path,'y_ac_train.npy')
    chip_id_train_sp = join_path(train_test_saving_path,'chip_id_train.npy')
    color_codes_train_sp = join_path(train_test_saving_path,'color_codes_train.npy')

    
    np.save(x_train_sp,x_train)
    np.save(y_train_sp,y_train)
    np.save(y_ac_train_sp,y_ac_train)
    np.save(chip_id_train_sp,idat_chip_id_train)
    np.save(color_codes_train_sp,color_codes_train)

    # .. Validation samples......
    x_val = data_new[train_end:train_end+val_samples,:]
    y_val = y_encoded_data[train_end:train_end+val_samples]
    y_ac_val = y_data[train_end:train_end+val_samples]
    idat_chip_id_val = idat_chip_id[train_end:train_end+val_samples]
    color_codes_val = color_new[train_end:train_end+val_samples]

    #y_val_one_hot = y_one_hot_encoded_data[train_end+1:train_end+val_samples,:]
      
    x_val_sp = join_path(train_test_saving_path,'x_val.npy')
    y_val_sp = join_path(train_test_saving_path,'y_val.npy')
    y_ac_val_sp = join_path(train_test_saving_path,'y_ac_val.npy')
    chip_id_val_sp = join_path(train_test_saving_path,'chip_id_val.npy')
    color_codes_val_sp = join_path(train_test_saving_path,'color_codes_val.npy')

    
    np.save(x_val_sp,x_val)
    np.save(y_val_sp,y_val)
    np.save(y_ac_val_sp,y_ac_val)
    np.save(chip_id_val_sp,idat_chip_id_val)
    np.save(color_codes_val_sp,color_codes_val)

     
    # testing sampels....
    test_start = train_end+val_samples+1
    x_test = data_new[test_start:,:]
    y_test = y_encoded_data[test_start:]
    y_ac_test = y_data[test_start:]
    idat_chip_id_test = idat_chip_id[test_start:]
    color_codes_test = color_new[test_start:]

       
    x_test_sp = join_path(train_test_saving_path,'x_test.npy')
    y_test_sp = join_path(train_test_saving_path,'y_test.npy')
    y_ac_test_sp = join_path(train_test_saving_path,'y_ac_test.npy')
    chip_id_test_sp = join_path(train_test_saving_path,'chip_id_test.npy')
    color_codes_test_sp = join_path(train_test_saving_path,'color_codes_test.npy')


    #y_test_one_hot_sp = join_path(train_test_saving_path,'class14_final_y_test_one_hot.npy')
    
    np.save(x_test_sp,x_test)
    np.save(y_test_sp,y_test)
    np.save(y_ac_test_sp,y_ac_test)
    np.save(chip_id_test_sp,idat_chip_id_test)
    np.save(color_codes_test_sp,color_codes_test)
  
    return x_train, y_train, y_ac_train, x_val, y_val, y_ac_val, x_test, y_test, y_ac_test


def refine_dataset_4classes (x_path,y_path): 
    
    data = np.load(x_path)
    labels = np.load(y_path)    
    idat_idloc = labels[0]
    actual_labels4 = labels[1]
    #encoded_labels4 = labels[2]   
   
    
    selected_beta = []
    selected_idat = []
    selected_ac_labels4 = []

    for i, idv_ac_label in enumerate(actual_labels4):
        if idv_ac_label == 'NA':
            selected_beta.append(data[i,:])
            selected_idat.append(idat_idloc[i])
            selected_ac_labels4(actual_labels4[i])
            
    return selected_idat,selected_beta,selected_ac_labels4

    
def read_dna_methylation_database(x_path,y_path):
    
    data = np.load(x_path)
    labels = np.load(y_path)
    
    idat_idloc = labels[0]
    actual_labels4 = labels[1]
    encoded_labels4 = labels[2]
    
    actual_labels14 = labels[1]
    encoded_labels14 = labels[2]
    
    
    return data,idat_idloc,actual_labels4,encoded_labels4,actual_labels14,encoded_labels14 
    
    
def save_database_logs(y_ac_data,database_log_saving_path):
    
    number_sampels = len(y_ac_data)
    classes = np.unique(y_ac_data)
    num_classes = len(classes)
    print("Number of classes is : "+str(classes))   
    
    label_list = y_ac_data.tolist()
    
    sample_count_per_class = []
    
    for i, idv_label in enumerate(classes):     
        ns_per_class = label_list.count(idv_label)
        sample_count_per_class.append(str(idv_label)+' = '+str(ns_per_class))
    

    database_log = {}
    database_log["Total samples"] = number_sampels
    database_log["Total_classes"] = num_classes
    database_log["Labels name"] = classes
    database_log["Sample logs"] = sample_count_per_class
     
    #database_log_list = database_log.tolist()
    # make experimental log saving path...
    #pdb.set_trace()
    json_file = os.path.join(database_log_saving_path,'database_logs.json')
    with open(json_file, 'w') as file_path:
        json.dump(database_log, file_path, cls=NumpyArrayEncoder)  
        
    return number_sampels,num_classes
    
    


    
    
#def applyImageAugmentationAndRetrieveGenerator():
#
#
#    # We create two instances with the same arguments
#    data_gen_args = dict(rotation_range=90.,
#                         width_shift_range=0.1,
#                         height_shift_range=0.1,
#                         zoom_range=0.2
#                         )
#    image_datagen = ImageDataGenerator(**data_gen_args)
#    mask_datagen = ImageDataGenerator(**data_gen_args)
#    
#    # Provide the same seed and keyword arguments to the fit and flow methods
#    seed = 1
#    
#    image_generator = image_datagen.flow_from_directory('dataset/train_images',
#                                                        target_size=(360,480),    
#                                                        class_mode=None,
#                                                        seed=seed,
#                                                        batch_size = 32)
#    
#    mask_generator = mask_datagen.flow_from_directory('dataset/train_masks',
#                                                      target_size=(360,480),  
#                                                      class_mode=None,
#                                                      seed=seed,
#                                                      batch_size = 32)
#    
#
#    train_generator = zip(image_generator, mask_generator)
#    
#    return train_generator

def extract_image_patches(full_img,full_mask,patch_h,patch_w, img_name, imd_saving_dir):
        
    height,width, channel = full_img.shape    
    rows = (int) (height/patch_h)
    columns = (int) (width/patch_w)

    k = 0
    pn = 0
    for r_s in range(rows):
        for c_s in range(columns):
            patch_img = full_img[r_s*patch_h: r_s*patch_h+patch_h,c_s*patch_w:c_s*patch_w+patch_w,:]
            patch_mask = full_mask[r_s*patch_h: r_s*patch_h+patch_h,c_s*patch_w:c_s*patch_w+patch_w,:]
            f_img_name =str(img_name)+'_'+str(pn)+'.jpg'
            f_mask_name =str(img_name)+'_'+str(pn)+'_mask'+'.jpg'           
            final_des_img = os.path.join(imd_saving_dir,f_img_name)
            final_des_mask = os.path.join(imd_saving_dir,f_mask_name)
            
            mx_val = patch_mask.max()
            mn_val = patch_mask.min()
            
            print ('max_val : '+str(mx_val))
            print ('min_val : '+str(mn_val))          

            if mx_val > 10:
                cv2.imwrite(final_des_img,patch_img)
                cv2.imwrite(final_des_mask,patch_mask)
            pn+=1
            
        k +=1
        print ('Processing for: ' +str(k))

    return pn

def read_single_pixel_anno_data(image_dir,img_h,img_w):

    all_images = [x for x in sorted(os.listdir(image_dir)) if x[-4:] == '.jpg']
    
    total = int(np.round(len(all_images)/2))

    ac_imgs = np.ndarray((total, img_h,img_w,3), dtype=np.uint8)
    imgs = np.ndarray((total, img_h,img_w), dtype=np.uint8)
    imgs_mask = np.ndarray((total,img_h,img_w), dtype=np.uint8)
    k = 0
    print('Creating training images...')
    #img_patients = np.ndarray((total,), dtype=np.uint8)
    for i, image_name in enumerate(all_images):
         if 'mask' in image_name:
             continue
         image_mask_name = image_name.split('.')[0] + '_mask.jpg'
          # patient_num = image_name.split('_')[0]
         img = cv2.imread(os.path.join(image_dir, image_name), cv2.IMREAD_GRAYSCALE)
         ac_img = cv2.imread(os.path.join(image_dir, image_name))
         img_mask = cv2.imread(os.path.join(image_dir, image_mask_name), cv2.IMREAD_GRAYSCALE)
         img_mask = 255.0*(img_mask[:,:]> 0)
         img_mask = cv2.dilate(img_mask,kernel,iterations = 1)
         img_mask = ndimage.gaussian_filter(img_mask, sigma=(1,1),order = 0)     
         img_mask = 255.0*(img_mask[:,:]> 0.3)
        
         
         ac_imgs[k] = ac_img 
         imgs[k] = img
         imgs_mask[k] = img_mask

         k += 1
         print ('Done',i)
     
    """
    perm = np.random.permutation(len(imgs_mask))
    imgs = imgs[perm]
    imgs_mask = imgs_mask[perm]
    ac_imgs = ac_imgs[perm]
    """
    return ac_imgs, imgs, imgs_mask

def create_dataset_patches_driver(image_dir,saving_dir,patch_h,patch_w):
        
    all_images = [x for x in sorted(os.listdir(image_dir)) if x[-4:] == '.bmp']
    

    
    Total_patches = 0

    for i, name in enumerate(all_images):
        
        if 'anno' in name:
            continue
          
        im = cv2.imread(image_dir + name, cv2.IMREAD_UNCHANGED).astype("int16").astype('float32')
    
        #im = cv2.resize(im, dsize=(IMG_WIDTH, IMG_HEIGHT), interpolation=cv2.INTER_LANCZOS4)

        acc_name = name.split('.')[0]
        mask_name = acc_name +'_anno.bmp'       
        mask_im = cv2.imread(image_dir + mask_name, cv2.IMREAD_UNCHANGED) #.astype('float32')/255.
        #mask_im = cv2.resize(mask_im, dsize=(IMG_WIDTH, IMG_HEIGHT), interpolation=cv2.INTER_NEAREST)
        #y_data[i] = mask_im
        
        mask_im = 255*(mask_im[:,:]>0)
        img_rz = im
        img_mask_rz = mask_im
        
        num_patches = extract_image_patches (img_rz, img_mask_rz, patch_h, patch_w, acc_name, saving_dir)
        
        print ('Processing for: ' +str(i))
        Total_patches = Total_patches + num_patches
    
    return 0


def read_testing_images(data_path,image_h, image_w):
    
    train_data_path = os.path.join(data_path)
    #images = filter((lambda image: 'mask' not in image), os.listdir(train_data_path))
    images = glob.glob(train_data_path + "/*.jpg")
    total = np.round(len(images)) 

    acc_imgs = np.ndarray((total, image_h, image_w,3), dtype=np.uint8)
    gray_mgs = np.zeros((total, image_h, image_w), dtype=np.uint8)
    #imgs_mask = np.zeros((total, image_h, image_w), dtype=np.uint8)
    
    i = 0
    print('Creating training images...')
    #img_patients = np.ndarray((total,), dtype=np.uint8)
    for image_name in images:
        '''
        if 'mask' in image_name:
            continue
        image_mask_name = image_name.split('.')[0] + '_mask.jpg'
        '''
        #image_mask_name = image_name.split('/')[-1]      
        #img_first = image_mask_name.split('.')[0]
        #img_second = img_first.split('_mask')[0]      
        #image_name =img_second+'.jpg'
                     
        acc_img = cv2.imread(os.path.join(train_data_path, image_name))
        gray_img = cv2.imread(os.path.join(train_data_path, image_name),cv2.IMREAD_GRAYSCALE)
        #img_mask = cv2.imread(os.path.join(train_data_path, image_mask_name), cv2.IMREAD_GRAYSCALE)
        
        acc_imgs[i] = acc_img
        gray_mgs[i] = gray_img
        #imgs_mask[i] = img_mask

        i += 1
        print ('Done',i)
    
    acc_imgs = np.array(acc_imgs).astype(np.float32)
    acc_imgs=acc_imgs.transpose((0,1,2,3))
    acc_imgs = preprocess_input(acc_imgs)
    
    return acc_imgs

def read_images_and_masks(data_path, image_h, image_w):
    
    train_data_path = os.path.join(data_path)
    images = glob.glob(train_data_path + "/*mask.jpg")
    total = np.round(len(images)) 

    acc_imgs = np.ndarray((total, image_h, image_w,3), dtype=np.uint8)
    imgs = np.zeros((total, image_h, image_w), dtype=np.uint8)
    imgs_mask = np.zeros((total, image_h, image_w), dtype=np.uint8)
    
    i = 0
    print('Creating training images...')
    #img_patients = np.ndarray((total,), dtype=np.uint8)
    for image_name in images:

        image_mask_name = image_name.split('/')[-1]      
        img_first = image_mask_name.split('.')[0]
        img_second = img_first.split('_mask')[0]      
        image_name =img_second+'.jpg'
                     
        acc_img = cv2.imread(os.path.join(train_data_path, image_name))
        img = cv2.imread(os.path.join(train_data_path, image_name),cv2.IMREAD_GRAYSCALE)
        img_mask = cv2.imread(os.path.join(train_data_path, image_mask_name), cv2.IMREAD_GRAYSCALE)
        
        acc_imgs[i] = acc_img
        imgs[i] = img
        imgs_mask[i] = img_mask

        i += 1
        print ('Done',i)
    
    return acc_imgs,imgs,imgs_mask


def read_traning_data_4classificaiton(base_dir, h,w):
        
    d = defaultdict(list)
    for root, subdirs, files in os.walk(base_dir):
        for filename in files:
            file_path = os.path.join(root, filename)
            assert file_path.startswith(base_dir)
            suffix = file_path[len(base_dir):]
            suffix = suffix.lstrip("/")
            label = suffix.split("/")[0]
            d[label].append(file_path)
      
    tags = sorted(d.keys())
    processed_image_count = 0
    useful_image_count = 0

    X = []
    y = []
    
    #pdb.set_trace()    
    for class_index, class_name in enumerate(tags):
        filenames = d[class_name]
        for filename in filenames:
            processed_image_count += 1         
            img = cv2.imread(filename)
            img_name_1 = filename.split('/')[-1]
            img_name = img_name_1.split('.')[0]
            img_extension = img_name_1.split('.')[1]
            
            if img_extension =='jpg':
                img= np.array(img)               
                img = cv2.resize(img, (h,w), interpolation = cv2.INTER_AREA)
                X.append(img)
                y.append(class_index)                
                useful_image_count += 1        

    X = np.array(X).astype(np.float32)
    X=X.transpose((0,1,2,3))
    X = preprocess_input(X)
    y = np.array(y)

    perm = np.random.permutation(len(y))
    X = X[perm]
    y = y[perm]
    
    print("classes:")
    for class_index, class_name in enumerate(tags):
        print(class_name, sum(y == class_index))
    
    print("\n")

    return X, y, tags


def read_traning_data_4classificaiton_grady_proj(base_dir, h,w):
        
    d = defaultdict(list)
    for root, subdirs, files in os.walk(base_dir):
        for filename in files:
            file_path = os.path.join(root, filename)
            assert file_path.startswith(base_dir)
            suffix = file_path[len(base_dir):]
            suffix = suffix.lstrip("/")
            label = suffix.split("/")[0]
            d[label].append(file_path)
      
    tags = sorted(d.keys())
    processed_image_count = 0
    useful_image_count = 0

    X = []
    y = []
    
    #pdb.set_trace()    
    for class_index, class_name in enumerate(tags):
        filenames = d[class_name]
        for filename in filenames:
            processed_image_count += 1         
            img = cv2.imread(filename)
            img_name_1 = filename.split('/')[-1]
            img_name = img_name_1.split('.')[0]
            img_extension = img_name_1.split('.')[1]
            
            if img_extension =='png' or img_extension =='jpg' :
                img= np.array(img)               
                img = cv2.resize(img, (h,w), interpolation = cv2.INTER_AREA)
                        
                X.append(img)
                y.append(class_index)   
                
                # flip left to right 
                fl_lr = np.fliplr(img)
                X.append(fl_lr)
                y.append(class_index)
                
                # flip up to down
                fl_ud = np.flipud(img)
                X.append(fl_ud)
                y.append(class_index)
                
                useful_image_count += 1        

    X = np.array(X).astype(np.float32)
    X=X.transpose((0,1,2,3))
    X = preprocess_input(X)
    y = np.array(y)

    perm = np.random.permutation(len(y))
    X = X[perm]
    y = y[perm]
    
    print("classes:")
    for class_index, class_name in enumerate(tags):
        print(class_name, sum(y == class_index))
    
    print("\n")

    return X, y, tags    

def read_traning_data_4classificaiton_grady_BLMRI_proj(base_dir, h,w):
        
    d = defaultdict(list)
    for root, subdirs, files in os.walk(base_dir):
        for filename in files:
            file_path = os.path.join(root, filename)
            assert file_path.startswith(base_dir)
            suffix = file_path[len(base_dir):]
            suffix = suffix.lstrip("/")
            label = suffix.split("/")[0]
            d[label].append(file_path)
      
    tags = sorted(d.keys())
    processed_image_count = 0
    useful_image_count = 0

    X = []
    y = []
    
    #pdb.set_trace()    
    for class_index, class_name in enumerate(tags):
        filenames = d[class_name]
        for filename in filenames:
            processed_image_count += 1         
            img = cv2.imread(filename)
            img_name_1 = filename.split('/')[-1]
            img_name = img_name_1.split('.')[0]
            img_extension = img_name_1.split('.')[1]
            
            if img_extension =='png' or img_extension =='jpg' :
                img= np.array(img)               
                img = cv2.resize(img, (h,w), interpolation = cv2.INTER_AREA)
                
                #if class_index>1:
                    
                if class_index == 3:
                    X.append(img)
                    y.append(class_index)         
                        # flip left to right 
                    fl_lr = np.fliplr(img)
                    X.append(fl_lr)
                    y.append(class_index)     
                        
                    fl_lr_up = np.flipud(fl_lr)
                    X.append(fl_lr_up)
                    y.append(class_index)     
                        # flip up to down
                    fl_ud = np.flipud(img)
                    X.append(fl_ud)
                    y.append(class_index)
                        
                    fl_up_lr = np.fliplr(fl_ud)
                    X.append(fl_up_lr)
                    y.append(class_index)
                        
                    useful_image_count+=5
                else:
                    X.append(img)
                    y.append(class_index)         
                        # flip left to right 
                    fl_lr = np.fliplr(img)
                    X.append(fl_lr)
                    y.append(class_index)     
                        # flip up to down
                    fl_ud = np.flipud(img)
                    X.append(fl_ud)
                    y.append(class_index)
                    useful_image_count+=3
                        
#                else:
#                    X.append(img)
#                    y.append(class_index)      
#                    useful_image_count += 1        

    X = np.array(X).astype(np.float32)
    X=X.transpose((0,1,2,3))
    X = preprocess_input(X)
    y = np.array(y)

    perm = np.random.permutation(len(y))
    X = X[perm]
    y = y[perm]
    
    print("classes:")
    for class_index, class_name in enumerate(tags):
        print(class_name, sum(y == class_index))
    
    print("\n")

    return X, y, tags   
    
 
def read_traning_data_4classificaiton_grady_proj_crop_64x64(base_dir, h,w):
        
    d = defaultdict(list)
    for root, subdirs, files in os.walk(base_dir):
        for filename in files:
            file_path = os.path.join(root, filename)
            assert file_path.startswith(base_dir)
            suffix = file_path[len(base_dir):]
            suffix = suffix.lstrip("/")
            label = suffix.split("/")[0]
            d[label].append(file_path)
      
    tags = sorted(d.keys())
    processed_image_count = 0
    useful_image_count = 0

    X = []
    y = []
    
    #pdb.set_trace()    
    for class_index, class_name in enumerate(tags):
        filenames = d[class_name]
        for filename in filenames:
            processed_image_count += 1         
            img = cv2.imread(filename)
            img_name_1 = filename.split('/')[-1]
            img_name = img_name_1.split('.')[0]
            img_extension = img_name_1.split('.')[1]
            
            if img_extension =='png':
                img= np.array(img)               
                img = cv2.resize(img, (h,w), interpolation = cv2.INTER_AREA)
                
                crop_img = img[int((h/2)-32):int((h/2)+32), int((w/2)-32):int((w/2)+32),:]
                
                X.append(crop_img)
                y.append(class_index)   
                
                # flip left to right 
                fl_lr = np.fliplr(crop_img)
                X.append(fl_lr)
                y.append(class_index)
                
                # flip up to down
                fl_ud = np.flipud(crop_img)
                X.append(fl_ud)
                y.append(class_index)
                
                useful_image_count += 1        

    X = np.array(X).astype(np.float32)
    X=X.transpose((0,1,2,3))
    X = preprocess_input(X)
    y = np.array(y)

    perm = np.random.permutation(len(y))
    X = X[perm]
    y = y[perm]
    
    print("classes:")
    for class_index, class_name in enumerate(tags):
        print(class_name, sum(y == class_index))
    
    print("\n")

    return X, y, tags     
def extract_patches_from_image_to_save_in_diretory(full_img,patch_h,patch_w, img_name, patches_saving_dir):
    
    height,width, channel = full_img.shape    
    rows = (int) (height/patch_h)
    columns = (int) (width/patch_w)
    
    k = 0
    pn = 0

     
    for r_s in range(rows):
        for c_s in range(columns):
            patch_img = full_img[r_s*patch_h: r_s*patch_h+patch_h,c_s*patch_w:c_s*patch_w+patch_w,:]
            #patch_mask = full_mask[r_s*patch_h: r_s*patch_h+patch_h,c_s*patch_w:c_s*patch_w+patch_w,:]
            f_img_name =str(pn)+'.jpg'
            #f_mask_name =str(img_name)+'_'+str(pn)+'_mask'+'.jpg'           
            final_des_img = os.path.join(patches_saving_dir,f_img_name)
   
            mx_val = patch_img.max()
            mn_val = patch_img.min()
            
            print ('max_val : '+str(mx_val))
            print ('min_val : '+str(mn_val))          
            cv2.imwrite(final_des_img,patch_img)
            #cv2.imwrite(final_des_mask,patch_mask)
            pn+=1
        k +=1
        print ('Processing for: ' +str(k))
        
    return pn

def extract_patches_from_image(full_img,patch_h,patch_w):
    
    img_size = full_img.shape 
    
    if len(img_size) > 2:
        height = img_size[0]
        width = img_size [1]
        channels = img_size [2]
    else:
        height = img_size[0]
        width = img_size [1]
   
    rows = (int) (height/patch_h)
    columns = (int) (width/patch_w)
    pn = 0   
    start_x = []
    start_y = []
    patches = []       
    for r_s in range(rows):
        for c_s in range(columns):            
            # extract non_overlapping patches...
            if len(img_size) > 2:
                idv_patch_img = full_img[r_s*patch_h: r_s*patch_h+patch_h,c_s*patch_w:c_s*patch_w+patch_w,:]
            else:
                idv_patch_img = full_img[r_s*patch_h: r_s*patch_h+patch_h,c_s*patch_w:c_s*patch_w+patch_w]
            
            start_x.append(r_s)
            start_y.append(c_s)
            patches.append(idv_patch_img)
            pn+=1
       
    patches = np.array(patches).astype(np.float32) 
    
    return patches,pn,rows,columns,start_x,start_y

def extract_patches_from_image_mask(full_img,gray_mask, patch_h,patch_w):
    
    img_size = full_img.shape 
    
    ret,mask = cv2.threshold(gray_mask,127,255,cv2.THRESH_BINARY)

    
    if len(img_size) > 2:
        height = img_size[0]
        width = img_size [1]
        channels = img_size [2]
    else:
        height = img_size[0]
        width = img_size [1]
   
    rows = (int) (height/patch_h)
    columns = (int) (width/patch_w)
    pn = 0    
    start_x = []
    start_y = []
    patches = []       
    for r_s in range(rows):
        for c_s in range(columns):            
            # extract non_overlapping patches...
            if len(img_size) > 2:
                indv_mask = mask[r_s*patch_h: r_s*patch_h+patch_h,c_s*patch_w:c_s*patch_w+patch_w]
                indv_mask = 1*(indv_mask[:,:]>50)
                sum_pixels = indv_mask.sum()
                if sum_pixels > 50:
                    idv_patch_img = full_img[r_s*patch_h: r_s*patch_h+patch_h,c_s*patch_w:c_s*patch_w+patch_w,:]
                    start_x.append(r_s)
                    start_y.append(c_s)
                    patches.append(idv_patch_img)
          
            
            pn+=1
       
    patches = np.array(patches).astype(np.float32) 
    
    return patches,pn,rows,columns,start_x,start_y
    

def extract_patches_from_svs(svs_img_dir, patches_saving_dir, patch_size):
            
        
    if not os.path.isdir("%s/%s"%(patches_saving_dir,"patches")):
        os.makedirs("%s/%s"%(patches_saving_dir,"patches"))
    
    patch_dir_name = 'patches_'+str(patch_size[0])+'/'
    
    patches_dir = join_path(patches_saving_dir+patch_dir_name)
    
    image_svs = [x for x in sorted(os.listdir(svs_img_dir)) if x[-4:] == '.svs']
    
    #pdb.set_trace()
    
    #for f in os.listdir(image_svs):
    for i, f in enumerate(image_svs):
        ext = os.path.splitext(f)[1]
        if ext.lower() not in valid_images:
            continue
        
        dir_name = os.path.splitext(f)[0]       
       
        print(svs_img_dir.split('/')[0])
        
        if not os.path.isdir("%s/%s"%(patches_dir,dir_name)):
            os.makedirs("%s/%s"%(patches_dir,dir_name))
        
        patches_sub_dir = join_path(patches_dir+dir_name+'/')
        # open scan
        svs_img_path = os.path.join(svs_img_dir,f)
        scan = openslide.OpenSlide(svs_img_path)
        
        scan_dimensions = scan.dimensions
        
        orig_w = scan_dimensions[0]
        orig_h = scan_dimensions[1]
        #orig_w = np.int(scan.properties.get('aperio.OriginalWidth'))
        #orig_h = np.int(scan.properties.get('aperio.OriginalHeight'))
        
        
        no_patches_x_axis = orig_w/patch_size[0]
        no_patches_y_axis = orig_h/patch_size[1]
                
        svs_log = {}
        svs_log["ID"] = dir_name
        svs_log["height"] = orig_h
        svs_log["width"] = orig_w
        svs_log["patch_width"] = patch_size[0]
        svs_log["patch_height"] = patch_size[1]
        svs_log["no_patches_x_axis"] = no_patches_x_axis
        svs_log["no_patches_y_axis"] = no_patches_y_axis
        
        # make experimental log saving path...
        json_file = os.path.join(patches_sub_dir,'image_log.json')
        with open(json_file, 'w') as file_path:
            json.dump(svs_log, file_path, indent=4, sort_keys=True)
        
        # create an array to store our image
        #img_np = np.zeros((orig_w,orig_h,3),dtype=np.uint8)
        
        #pdb.set_trace()
        
        
        img_saving_idx = 0
        
        for r in range(0,orig_w,patch_size[0]):
            for c in range(0, orig_h,patch_size[1]):
                
                if c+patch_size[1] > orig_h and r+patch_size[0]<= orig_w:
                    p = orig_h-c
                    img = np.array(scan.read_region((c,r),0,(p,patch_size[1])),dtype=np.uint8)[...,0:3]
                elif c+patch_size[1] <= orig_h and r+patch_size[0] > orig_w:
                    p = orig_w-r
                    img = np.array(scan.read_region((c,r),0,(patch_size[0],p)),dtype=np.uint8)[...,0:3]
                elif  c+patch_size[1] > orig_h and r+patch_size[0] > orig_w:
                    p = orig_h-c
                    pp = orig_w-r
                    img = np.array(scan.read_region((c,r),0,(p,pp)),dtype=np.uint8)[...,0:3]
                else:    
                    img = np.array(scan.read_region((c,r),0,(patch_size[0],patch_size[1])),dtype=np.uint8)[...,0:3]
                    
                           
                print("Processing:"+str(img_saving_idx))                
                ac_img_name =str(img_saving_idx)+'.jpg'
                final_img_des = os.path.join(patches_sub_dir,ac_img_name)
                #cv2.imwrite(final_img_des,img)
                imsave(final_img_des,img)                
                img_saving_idx +=1
      
        scan.close



def patches_to_image_log_from_dir(patches_dir):
    
    image_id = []
    image_h = []
    image_w = []
    patch_h = []
    patch_w = []
    
   
    json_files = [x for x in sorted(os.listdir(patches_dir)) if x[-5:] == '.json']           
    image_files = [x for x in sorted(os.listdir(patches_dir)) if x[-4:] == '.jpg']
    
    
    names_wo_ext = []
    for idx in range(len(image_files)):
        name = image_files[idx]
        name_wo_ext = int(name.split('.')[0])
        names_wo_ext.append(name_wo_ext)
    
   #extension = '.jpg'    
    patches_name_wo_ext = np.array(names_wo_ext)       
    patches_name_wo_ext.sort()
    #patches_name_wo_ext = patches_name_wo_ext.tolist()
    
    json_path = join_path(patches_dir,json_files[0])
    
    if len(json_files)<= 0 :
         print("The json file is not available")
    else:
        with open(json_path, "r") as f:
            image_logs = json.load(f)          

        image_id = image_logs["ID"]
        image_h = image_logs["height"]
        image_w = image_logs["width"]
        patch_w = image_logs["patch_width"]
        patch_h = image_logs["patch_height"]        
        num_rows = image_logs["no_patches_x_axis"]
        num_columns = image_logs["no_patches_y_axis"]
            
    img_from_patches = np.zeros((image_w,image_h,3),dtype=np.uint8)

    
    #pdb.set_trace()     
    patch_idx = 0        
    for r in range(0,num_rows):
        for c in range(0, num_columns):
            name = str(patches_name_wo_ext[patch_idx])+'.jpg'
            patch = cv2.imread(patches_dir + name, cv2.IMREAD_UNCHANGED).astype("int16").astype('float32')
            #img_from_patches[r,c]=patch  
            print(patch.mean())
            print(name)
            print(patch.shape)
            
            img_from_patches[r*patch_w: r*patch_w+patch_w,c*patch_h:c*patch_h+patch_h,:] = patch
            
            print("Merging patch no. :"+str(patch_idx))               
            patch_idx +=1
    
    img_name =str(image_id)+'_merge.jpg'
    final_img_des = os.path.join(patches_dir,img_name)
    imsave(final_img_des,img_from_patches)
    

def image_from_patches(patches,num_patches, num_rows, num_columns):
    
    patches_size = patches.shape
    
    patch_w = patches_size[1]
    patch_h = patches_size[2]
    
    image_w = patches_size[1]*num_rows
    image_h = patches_size[2]*num_columns
    
    if len(patches_size)>3:
        img_from_patches = np.zeros((image_w,image_h,3),dtype=np.uint8)
    else:
        img_from_patches = np.zeros((image_w,image_h),dtype=np.uint8)
    
    patch_idx = 0    
    
    for r in range(0,num_rows):
        for c in range(0, num_columns):

            if len(patches_size)>3:
                img_from_patches[r*patch_w: r*patch_w+patch_w,c*patch_h:c*patch_h+patch_h,:] = patches[patch_idx]
            else:
                img_from_patches[r*patch_w: r*patch_w+patch_w,c*patch_h:c*patch_h+patch_h] = patches[patch_idx]
            
            patch_idx +=1
    
    img_from_patches = np.array(img_from_patches).astype(np.float32) 
     
    return  img_from_patches  
    
    
def image2patches_driver(patches_source, patch_size):
    
    #pdb.set_trace()
    
    dir_name = "patches_"+str(patch_size[0])
    if not os.path.isdir("%s/%s"%(patches_saving_dir,dir_name)):
        os.makedirs("%s/%s"%(patches_saving_dir,dir_name))
    
    patch_dir_name = 'patches_'+str(patch_size[0])+'/'
    
    patches_dir = join_path(patches_saving_dir,patch_dir_name)
    
    image_jpg= [x for x in sorted(os.listdir(patches_source)) if x[-4:] == '.jpg']
   
    #for f in os.listdir(image_svs):
    for i, f in enumerate(image_jpg):
        
        ext = os.path.splitext(f)[1]

        if ext.lower() not in allowed_extensions:
            continue
        
        dir_name = os.path.splitext(f)[0]       
        
        img_name = f
        print(patches_source.split('/')[0])
        
        if not os.path.isdir("%s/%s"%(patches_dir,dir_name)):
            os.makedirs("%s/%s"%(patches_dir,dir_name))
        
        patches_sub_dir = join_path(patches_dir+dir_name+'/')
        # open scan
        img_path = os.path.join(patches_source,f)
        
        img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED).astype("int16").astype('float32')
        
        orig_w,orig_h,channels = img.shape
        no_patches_x_axis = orig_w/patch_size[0]
        no_patches_y_axis = orig_h/patch_size[1]
                
        svs_log = {}
        svs_log["ID"] = dir_name
        svs_log["height"] = orig_h
        svs_log["width"] = orig_w
        svs_log["patch_width"] = patch_size[0]
        svs_log["patch_height"] = patch_size[1]
        svs_log["no_patches_x_axis"] = no_patches_x_axis
        svs_log["no_patches_y_axis"] = no_patches_y_axis
        
        # make experimental log saving path...
        json_file = os.path.join(patches_sub_dir,'image_log.json')
        with open(json_file, 'w') as file_path:
            json.dump(svs_log, file_path, indent=4, sort_keys=True)
        
        patches, patches_number = extract_patches_from_image(img,patch_size[0],patch_size[1])
   
        print(str(patches_number))

    return patches_sub_dir,patches, patches_number
    

def image_and_mask2patches_driver(patches_source, patches_saving_dir,patch_size):
  
    take_dir_name = patches_source.split('/')[-2]
    
    dir_name = take_dir_name
    
    if not os.path.isdir("%s/%s"%(patches_saving_dir,dir_name)):
        os.makedirs("%s/%s"%(patches_saving_dir,dir_name))
    
    patch_dir_name = 'img_mask_patches'+str(patch_size[0])+'/'    
    patches_dir = join_path(patches_saving_dir,patch_dir_name)
    
    if not os.path.isdir("%s/%s"%(patches_dir,"images")):
        os.makedirs("%s/%s"%(patches_saving_dir,"images"))
    
    img_patch_dir_name = 'images'+'/'    
    img_patches_dir = join_path(patches_saving_dir,img_patch_dir_name)
    
    if not os.path.isdir("%s/%s"%(patches_dir,"masks")):
        os.makedirs("%s/%s"%(patches_saving_dir,"masks"))
    
    mask_patch_dir_name = 'masks'+'/'    
    mask_patches_dir = join_path(patches_saving_dir,mask_patch_dir_name)
    
    image_jpg= [x for x in sorted(os.listdir(patches_source)) if x[-4:] == '.jpg']
    #images = filter((lambda image: 'mask' not in image), os.listdir(train_data_path))
    #for f in os.listdir(image_svs):
    for i, img_file_name in enumerate(image_jpg):
        
        if 'mask' in img_file_name:
            continue
        
        if ext.lower() not in allowed_extensions:
            continue
        
        ext = os.path.splitext(img_file_name)[1] 
        
        dir_name = os.path.splitext(img_file_name)[0]       
        img_name = img_name
        mask_name = img_name+'_mask'+ext
        
        print(patches_source.split('/')[0])
        
        if not os.path.isdir("%s/%s"%(patches_dir,dir_name)):
            os.makedirs("%s/%s"%(patches_dir,dir_name))
        
        patches_sub_dir = join_path(patches_dir+dir_name+'/')
        # open scan
        img_path = os.path.join(patches_source,img_file_name)
        mask_path = os.path.join(patches_source,mask_name)
        
        img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED).astype("int16").astype('float32')
        mask_im = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED) #.astype('float32')/255.
        
        orig_w,orig_h,channels = img.shape
        no_patches_x_axis = orig_w/patch_size[0]
        no_patches_y_axis = orig_h/patch_size[1]
                
        svs_log = {}
        svs_log["ID"] = dir_name
        svs_log["height"] = orig_h
        svs_log["width"] = orig_w
        svs_log["patch_width"] = patch_size[0]
        svs_log["patch_height"] = patch_size[1]
        svs_log["no_patches_x_axis"] = no_patches_x_axis
        svs_log["no_patches_y_axis"] = no_patches_y_axis
        
        # make experimental log saving path...
        json_file = os.path.join(patches_sub_dir,'image_log.json')
        with open(json_file, 'w') as file_path:
            json.dump(svs_log, file_path, indent=4, sort_keys=True)
        # extract and save patches for images..
        patches_number = extract_patches_from_image(img,patch_size[0],patch_size[1], img_name, img_patches_dir)
        # extract and save patches for images..
        patches_number = extract_patches_from_image(mask_im,patch_size[0],patch_size[1], img_name, img_patches_dir)
   
        print(str(patches_number))

    return patches_sub_dir
    
def generate_heatmap_image_from_conf_values(logs, patch_h, patch_w, HPF_height, HPF_width):
    
    heat_maps_mat = np.zeros((HPF_height,HPF_width),dtype=int)
    
    num_samples_logs = np.array(logs)
    
    for k in range(num_samples_logs.shape[0]):
        
        single_log = num_samples_logs[k,:]
        row = int(single_log[0]*patch_h)
        column = int(single_log[1]*patch_w)
        conf_value = single_log[2]
        index_value = int(single_log[3]+1)
        
        heat_maps_mat [row:row+patch_h, column: column+patch_w] = int(index_value)
    
    
    return heat_maps_mat
    
def generate_heatmap_image_from_conf_values_on_org(image, logs, patch_h, patch_w, HPF_height, HPF_width):
    
    heat_maps_mat = np.zeros((HPF_height,HPF_width),dtype=int)    
    num_samples_logs = np.array(logs)    
    for k in range(num_samples_logs.shape[0]):        
        single_log = num_samples_logs[k,:]
        row = int(single_log[0]*patch_h)
        column = int(single_log[1]*patch_w)
        conf_value = single_log[2]
        index_value = int(single_log[3])
        
        #pdb.set_trace()
        #print(index_value)
        
        if index_value == 0:
            image [row:row+patch_h, column: column+patch_w, :] = 0
        elif index_value == 1:
            image [row:row+patch_h, column: column+patch_w, :] = 255
        #else:
         #   image [row:row+patch_h, column: column+patch_w, :] = 255
    
    heat_maps_mat = image
    
    return heat_maps_mat