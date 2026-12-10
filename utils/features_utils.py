#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Nov 12 15:30:37 2020

@author: malom
"""

import numpy as np
import os
import glob
from keras.preprocessing.image import ImageDataGenerator
import cv2
from os.path import join as join_path
import pdb
from collections import defaultdict
from skimage.transform import resize
from skimage.color import rgb2gray
import keras
#import shutil
import scipy.ndimage as ndimage
import pandas as pd 

import nibabel as nib
from dipy.segment.mask import median_otsu
from dipy.core.histeq import histeq

from keras.models import Model, Sequential


alpha = 0.6


def fillhole(input_image):
    '''
    input gray binary image  get the filled image by floodfill method
    Note: only holes surrounded in the connected regions will be filled.
    :param input_image:
    :return:
    '''
    im_flood_fill = input_image.copy()
    h, w = input_image.shape[:2]
    mask = np.zeros((h + 2, w + 2), np.uint8)
    im_flood_fill = im_flood_fill.astype("uint8")
    cv2.floodFill(im_flood_fill, mask, (0, 0), 255)
    im_flood_fill_inv = cv2.bitwise_not(im_flood_fill)
    img_out = input_image | im_flood_fill_inv
    
    return img_out 



def dl_feature_saving(feature_saving_path,feature_type,dl_features):
    
    #np.savez('mat.npz', name1=arr1, name2=arr2)
    #data = np.load('mat.npz')
    #print data['name1']
    #print data['name2']

    name = feature_type+'.npy'
    saving_path = join_path(feature_saving_path,name)
    np.save(saving_path,dl_features)
    
    # label_name = feature_type+'_ac_labels.npy'
    # label_saving_path = join_path(feature_saving_path,label_name)
    # np.save(label_saving_path,ac_labels)

    

def dl_feature_and_labels_saving(feature_saving_path,feature_type,ac_labels,dl_features):
    
    #np.savez('mat.npz', name1=arr1, name2=arr2)
    #data = np.load('mat.npz')
    #print data['name1']
    #print data['name2']

    name = feature_type+'.npy'
    saving_path = join_path(feature_saving_path,name)
    np.save(saving_path,dl_features)
    
    label_name = feature_type+'_ac_labels.npy'
    label_saving_path = join_path(feature_saving_path,label_name)
    np.save(label_saving_path,ac_labels)


def DL_feature_mat_to_feature_vector(dlf_train_mat, dlf_test_mat):
    
    mat_train = dlf_train_mat.sum(axis=1)
    vec_train = mat_train.sum(axis=1)
    
    mat_test = dlf_test_mat.sum(axis=1)
    vec_test = mat_test.sum(axis=1)
    
    return vec_train,vec_test

def mapping_CpGIDS_to_Gene_space(Gene_IDs_path, pred_CpG_IDs_path):
    
    file_with_gene_ids = pd.read_csv(Gene_IDs_path)

    CpGs_names_from450K = file_with_gene_ids.IlmnID
    data_only = file_with_gene_ids.values
    #, on_bad_lines='skip')
    #df = pd.read_csv(file_path_gene, sep='delimiter', header=None)
    CpG_ids_prediction = np.load(pred_CpG_IDs_path)
    
    # Extract file name ....
    
    file_name_with_ext = pred_CpG_IDs_path.split('/')[-1]
    file_name_wo_ext = file_name_with_ext.split('.')[0]
    file_name_final_4saving_csv = file_name_wo_ext+'_gene_ids.csv'
    file_name_final_4saving_np = file_name_wo_ext+'_gene_ids.npy'
    
    first_part_path = pred_CpG_IDs_path.split(file_name_wo_ext)[0]
    
    final_path_4csv = join_path(first_part_path, file_name_final_4saving_csv)
    final_path_4np = join_path(first_part_path, file_name_final_4saving_np)
    
    columns_names_gene = file_with_gene_ids.columns
    print('Attribute names :', columns_names_gene)
    
    #IDAT_from_beta = columns_names[1:]
    #pdb.set_trace()
    
    gene_matrix = []
    
    for kk in range(len(CpG_ids_prediction)):
        cpg_idv_ids = CpG_ids_prediction[kk]
        
        row_idx = np.where(CpGs_names_from450K == cpg_idv_ids)
        index_final = int(row_idx[0])
        print('The probs id: '+cpg_idv_ids+' found at '+str(index_final))
        
        gene_matrix.append(data_only[index_final,:])
    
    
    #pdb.set_trace()
    gene_matrix = np.array(gene_matrix)
    np.save(final_path_4np,gene_matrix)
    df_gene_mat = pd.DataFrame(gene_matrix)
    df_gene_mat.columns = columns_names_gene
    df_gene_mat.to_csv(final_path_4csv)

    
def generate_heatmaps_and_save_from_DFL_DNAM(case_ids, labels_ac, y_test, y_hat, original_slices, dl_features, dst_dir_final):
    
    _,img_h,img_w,_ = original_slices.shape
    num_cases,H_in,W_in,NFmaps = dl_features.shape
    
       
    if len(y_test.shape)>1:
        y_test = np.argmax(y_test, axis=1)
       
    y_pred_conf = np.max(y_hat,axis=1)         
    if len(y_hat.shape)>1:
        y_pred = np.argmax(y_hat, axis=1)
    
    unique_encode = np.unique(y_test)
    unique_ac_label = np.unique(labels_ac)
    
    #idx_zero = np.where(y_test == 0)
    #label_zero_ac = y_ac_test[idx_zero]
    #skip_by = 6
    y_pred_ac = []

    
    for kk in range(num_cases):
        
        idv_label = y_pred[kk]
        
        idx_encoded_value = np.where(idv_label == unique_encode)
        #label_zero_ac = y_ac_test[idx_zero]
        y_pred_ac.append(unique_ac_label[idx_encoded_value[0][0]])
        
        # if (idv_label == unique_encode[0]):
        #     y_pred_ac.append(unique_ac_label[0])
        # else: 
        #     y_pred_ac.append(unique_ac_label[1])
    
        idv_case_id = case_ids[kk]
        idv_case_label = labels_ac[kk]
        input_images = original_slices[kk]
        
        #input_image_gray = np.squeeze(input_images[:,:,:])
        input_images_color = np.concatenate((input_images,input_images,input_images),axis=-1)
        input_images_color = (input_images_color.astype(np.float64)-input_images_color.min()) / (input_images_color.max()-input_images_color.min()) # normalize the data to 0 - 1
        input_images_color = 255 * input_images_color # Now scale by 255
        input_images_color = input_images_color.astype(np.uint8)
        
        conv_output = np.squeeze(dl_features[kk])
        
        #H_idv, W_idv, NFmaps_idv = conv_output.shape 
        #average_fm = np.mean(array, axis=0)).
        #rand_samples = random.sample(range(0,NFmaps_idv),how_many_samples)
            # generate heatmap
        #cam = conv_output[:, :, feature_number - 1] 
        
        cam_init = np.mean(conv_output, axis=2)
        #cam = conv_output
        #cam /= np.max(cam)
        cam = (cam_init-cam_init.min())/(cam_init.max()-cam_init.min())
        cam = cv2.resize(cam, (img_h,img_w))
        heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
        # overlay heatmap on original image

        #pdb.set_trace()
        
        heatmap_flair = cv2.addWeighted(input_images_color, alpha, heatmap, 1 - alpha, 0)
                      
        #fam, conv_output_fm, class_probs = self._heatmap_of_feature_helper(image_path, feature_number)
        final_dst_image = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'.png')
        final_dst_heatmap = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_hp.png')
        #cv2.imwrite(final_dst_image_flair, input_slice_flair[:,:,1])
        #pdb.set_trace()
        
        #cv2.imwrite(final_dst_image_flair, cv2.normalize(src=input_slice_4modalities[:,:,3], dst=None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U))
        cv2.imwrite(final_dst_image, input_images_color.astype(np.uint8, copy=False))

        cv2.imwrite(final_dst_heatmap, heatmap_flair.astype(np.uint8, copy=False))

        
                            
             
    y_pred_ac = np.array(y_pred_ac)
    
    ## Expand the dimension to save the file....
    case_ids = np.expand_dims(case_ids,axis=-1)
    labels_ac = np.expand_dims(labels_ac,axis=-1)
    y_pred_ac = np.expand_dims(y_pred_ac,axis=-1)
    y_pred_conf = np.expand_dims(y_pred_conf, axis=-1)
    
    name_row = ['Case_IDs','GT','PRED_CLASS','CONT_value']
    name_row_exp = np.expand_dims(name_row, axis = 0)
    mat_to_save = np.concatenate((case_ids,labels_ac,y_pred_ac,y_pred_conf),axis = 1)
    mat_to_save = np.array(mat_to_save)
    
    #pdb.set_trace()  
    mat_to_save_final = np.concatenate((name_row_exp,mat_to_save),axis = 0)

    #csv_saving_path = join_path(dst_dir_final, unique_ac_label[0]+'_vs_'+unique_ac_label[1]+'_outputs.csv')
    csv_saving_path = join_path(dst_dir_final, 'model_predictions.csv')
    pd.DataFrame(mat_to_save_final).to_csv(csv_saving_path)


def generate_heatmaps_and_save_from_DFL_DNAM_WITH_DENSE_WEIGHTS(case_ids, labels_ac, y_test, y_hat, original_slices, dl_features, dense_weights, dst_dir_final):

    _,img_h,img_w,_ = original_slices.shape
    num_cases,H_in,W_in,NFmaps = dl_features.shape
    
       
    if len(y_test.shape)>1:
        y_test = np.argmax(y_test, axis=1)
       
    y_pred_conf = np.max(y_hat,axis=1)         
    if len(y_hat.shape)>1:
        y_pred = np.argmax(y_hat, axis=1)
    
    unique_encode = np.unique(y_test)
    unique_ac_label = np.unique(labels_ac)
    
    #idx_zero = np.where(y_test == 0)
    #label_zero_ac = y_ac_test[idx_zero]
    #skip_by = 6
    y_pred_ac = []

    
    for kk in range(num_cases):
        
        idv_label = y_pred[kk]
        
        idx_encoded_value = np.where(idv_label == unique_encode)
        #label_zero_ac = y_ac_test[idx_zero]
        y_pred_ac.append(unique_ac_label[idx_encoded_value[0][0]])
        
        
        # Get weights of dense layer for class_of_interest
        
        class_of_interest = int(idx_encoded_value[0][0])
        dense_weights_curent_class = dense_weights[:, class_of_interest]
        
        # if (idv_label == unique_encode[0]):
        #     y_pred_ac.append(unique_ac_label[0])
        # else: 
        #     y_pred_ac.append(unique_ac_label[1])
    
        idv_case_id = case_ids[kk]
        idv_case_label = labels_ac[kk]
        input_images = original_slices[kk]
        
        #input_image_gray = np.squeeze(input_images[:,:,:])
        input_images_color = np.concatenate((input_images,input_images,input_images),axis=-1)
        input_images_color = (input_images_color.astype(np.float64)-input_images_color.min()) / (input_images_color.max()-input_images_color.min()) # normalize the data to 0 - 1
        input_images_color = 255 * input_images_color # Now scale by 255
        input_images_color = input_images_color.astype(np.uint8)
        
        # Dot product of last conv layer (8,8,2048) with dense_weights_current_class (2048,,)
        last_conv_layer = np.squeeze(dl_features[kk])
        class_activation_map = np.dot(last_conv_layer, dense_weights_curent_class)
        
        # Normalize to -1 1 and rescale to 299, 299
        class_activation_map_resized = resize((class_activation_map - class_activation_map.min())/(class_activation_map.max() - class_activation_map.min()), (img_h,img_w))
        
        
        # cam_init = np.mean(conv_output, axis=2)
        # #cam = conv_output
        # #cam /= np.max(cam)
        # cam = (cam_init-cam_init.min())/(cam_init.max()-cam_init.min())
        # cam = cv2.resize(cam, (img_h,img_w))
        heatmap = cv2.applyColorMap(np.uint8(255 * class_activation_map_resized), cv2.COLORMAP_JET)
        # overlay heatmap on original image

        #pdb.set_trace()
        
        heatmap_flair = cv2.addWeighted(input_images_color, alpha, heatmap, 1 - alpha, 0)
                      
        #fam, conv_output_fm, class_probs = self._heatmap_of_feature_helper(image_path, feature_number)
        final_dst_image = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'.png')
        final_dst_heatmap = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_hp.png')
        #cv2.imwrite(final_dst_image_flair, input_slice_flair[:,:,1])
        #pdb.set_trace()
        
        #cv2.imwrite(final_dst_image_flair, cv2.normalize(src=input_slice_4modalities[:,:,3], dst=None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U))
        cv2.imwrite(final_dst_image, input_images_color.astype(np.uint8, copy=False))

        cv2.imwrite(final_dst_heatmap, heatmap_flair.astype(np.uint8, copy=False))
             
    y_pred_ac = np.array(y_pred_ac)
    
    ## Expand the dimension to save the file....
    case_ids = np.expand_dims(case_ids,axis=-1)
    labels_ac = np.expand_dims(labels_ac,axis=-1)
    y_pred_ac = np.expand_dims(y_pred_ac,axis=-1)
    y_pred_conf = np.expand_dims(y_pred_conf, axis=-1)
    
    name_row = ['Case_IDs','GT','PRED_CLASS','CONT_value']
    name_row_exp = np.expand_dims(name_row, axis = 0)
    mat_to_save = np.concatenate((case_ids,labels_ac,y_pred_ac,y_pred_conf),axis = 1)
    mat_to_save = np.array(mat_to_save)
    
    #pdb.set_trace()  
    mat_to_save_final = np.concatenate((name_row_exp,mat_to_save),axis = 0)

    #csv_saving_path = join_path(dst_dir_final, unique_ac_label[0]+'_vs_'+unique_ac_label[1]+'_outputs.csv')
    csv_saving_path = join_path(dst_dir_final, 'model_predictions.csv')
    pd.DataFrame(mat_to_save_final).to_csv(csv_saving_path)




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

        

def generate_heatmaps_to_avg_heatmaps_wrt_class_and_mapping_to_CpG_and_Genes(case_ids, CpG_probs_ids_65536, labels_ac, y_test, y_hat, original_slices, dl_features, Gene_IDs_path, dst_dir_final):
    
    _,img_h,img_w,_ = original_slices.shape
    num_cases,H_in,W_in,NFmaps = dl_features.shape
    
       
    if len(y_test.shape)>1:
        y_test = np.argmax(y_test, axis=1)
       
    y_pred_conf = np.max(y_hat,axis=1)         
    if len(y_hat.shape)>1:
        y_pred = np.argmax(y_hat, axis=1)
    
    unique_encode = np.unique(y_test)
    unique_ac_label = np.unique(labels_ac)
    
    y_pred_ac = []
    for kk in range(num_cases):
        idv_label = y_pred[kk]
        idx_encoded_value = np.where(idv_label == unique_encode)
        #label_zero_ac = y_ac_test[idx_zero]
        y_pred_ac.append(unique_ac_label[idx_encoded_value[0][0]])
   
    y_pred_ac = np.array(y_pred_ac)


    cpg_mask_all_classes = []
    conf_values_for_all_classes = []
    cpg_ids_for_all_classes = []
    
   # pdb.set_trace()
    
    for kl, label_idv in enumerate(unique_ac_label):
        print(kl, label_idv)
        
        
        if not os.path.isdir("%s/%s"%(dst_dir_final,label_idv)):
            os.makedirs("%s/%s"%(dst_dir_final,label_idv))

        dst_dir_final_idv_class = join_path(dst_dir_final, label_idv+'/')

        # select all necessary information (labels, matrix, .... ) 
        idx_sets = np.where(y_pred_ac == label_idv)
        
        ids_for_selected_class = case_ids[idx_sets[0]]
        GT_for_selected_class = labels_ac[idx_sets[0]]
        PD_for_selected_class = y_pred_ac[idx_sets[0]]
        X_for_selected_class = original_slices[idx_sets[0]]
        DLF_for_selected_class = dl_features[idx_sets[0]]

        # TP_indecs = []
        # FP_indecs = []

        # for cc in range(len(GT_for_selected_class)):
            
        #     gt_idv = GT_for_selected_class[cc]
        #     pd_idv = PD_for_selected_class[cc]
            
        #     if gt_idv == pd_idv:
        #         TP_indecs.append(cc)
        #     else:
        #         FP_indecs.append(cc)
    
        # TP_indecs = np.array(TP_indecs)
        # FP_indecs = np.array(FP_indecs)
        
        # TP_ids_sc = ids_for_selected_class[TP_indecs]
        # FP_ids_sc = ids_for_selected_class[FP_indecs]
        # TP_gt_sc = GT_for_selected_class[TP_indecs]
        # FP_gt_sc = GT_for_selected_class[FP_indecs]
        # TP_pd_sc = PD_for_selected_class[TP_indecs]
        # FP_pd_sc = PD_for_selected_class[FP_indecs]
        # TP_x_sc = X_for_selected_class[TP_indecs]
        # FP_x_sc = X_for_selected_class[FP_indecs]
        # TP_DLF_sc = DLF_for_selected_class[TP_indecs]
        # FP_DLF_sc = DLF_for_selected_class[FP_indecs]
        
        cam_all_idvc = []
        
        num_samples_in_each_class = len(ids_for_selected_class)
        ### process for TP sampels.....
        for tp_id in range(num_samples_in_each_class):
            idv_case_id = ids_for_selected_class[tp_id]
            idv_case_label = PD_for_selected_class[tp_id]
            input_images = X_for_selected_class[tp_id]
            
            #input_image_gray = np.squeeze(input_images[:,:,:])
            input_images_color = np.concatenate((input_images,input_images,input_images),axis=-1)
            input_images_color = (input_images_color.astype(np.float64)-input_images_color.min()) / (input_images_color.max()-input_images_color.min()) # normalize the data to 0 - 1
            input_images_color = 255 * input_images_color # Now scale by 255
            input_images_color = input_images_color.astype(np.uint8)
            
            conv_output = np.squeeze(DLF_for_selected_class[tp_id])
            
            #H_idv, W_idv, NFmaps_idv = conv_output.shape 
            #average_fm = np.mean(array, axis=0)).
            #rand_samples = random.sample(range(0,NFmaps_idv),how_many_samples)
                # generate heatmap
            #cam = conv_output[:, :, feature_number - 1] 
            
            cam_init = np.mean(conv_output, axis=2)
            #cam = conv_output
            #cam /= np.max(cam)
            cam = (cam_init-cam_init.min())/(cam_init.max()-cam_init.min())
            cam = cv2.resize(cam, (img_h,img_w))
            
            if GT_for_selected_class[tp_id] == PD_for_selected_class[tp_id]:
                cam_all_idvc.append(cam)
                
            heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
            # overlay heatmap on original image
    
            #pdb.set_trace()
            heatmap_flair = cv2.addWeighted(input_images_color, alpha, heatmap, 1 - alpha, 0)
                          
            #fam, conv_output_fm, class_probs = self._heatmap_of_feature_helper(image_path, feature_number)
            final_dst_image = join_path(dst_dir_final_idv_class, idv_case_id+'_'+idv_case_label+'.png')
            final_dst_heatmap = join_path(dst_dir_final_idv_class, idv_case_id+'_'+idv_case_label+'_hp.png')
            cv2.imwrite(final_dst_image, input_images_color.astype(np.uint8, copy=False))
            cv2.imwrite(final_dst_heatmap, heatmap_flair.astype(np.uint8, copy=False))


        
        # Save the average heatmaps......
        cam_all_idvc = np.array(cam_all_idvc)
        avg_cam_all_idvc_init = np.mean(cam_all_idvc, axis=0)
    
        
        avg_norm_cam_idv_class = (avg_cam_all_idvc_init-avg_cam_all_idvc_init.min())/(avg_cam_all_idvc_init.max()-avg_cam_all_idvc_init.min())

        avg_heatmap_idv_class = cv2.applyColorMap(np.uint8(255 * avg_norm_cam_idv_class), cv2.COLORMAP_JET)
        hp_avg_saving_path = join_path(dst_dir_final_idv_class ,label_idv+'_mean_heatmaps.png')                    
        cv2.imwrite(hp_avg_saving_path, avg_heatmap_idv_class.astype(np.uint8, copy=False))
        # Create Binary image from the average heatmaps......   
        threshold_value = 0.70
        binary_for_heatmaps_idv_cls = (avg_norm_cam_idv_class>threshold_value)*255
        hp_avg_mask_saving_path = join_path(dst_dir_final_idv_class ,label_idv+'_mean_heatmaps_mask.png')                    
        cv2.imwrite(hp_avg_mask_saving_path, binary_for_heatmaps_idv_cls.astype(np.uint8, copy=False))
        
        # Now convert the matrix to vector represnetation....and select the CpG ids...      
        #matrix.flatten(order='C') ### columns wise matrix to vector represenation...
        mask_for_cpg_ids = (avg_norm_cam_idv_class>threshold_value)*1
        vec_representation_mask_idv_class = mask_for_cpg_ids.flatten()
        
        npy_saving_path_for_mask = join_path(dst_dir_final_idv_class, label_idv+'_vec_representation_mask_idv_class.npy')
        np.save(npy_saving_path_for_mask,vec_representation_mask_idv_class)
        csv_saving_path_for_mask = join_path(dst_dir_final_idv_class, label_idv+'_vec_representation_mask_idv_class.csv')
        pd.DataFrame(vec_representation_mask_idv_class).to_csv(csv_saving_path_for_mask)
        
        ## Now extract the actual confidence values ....
    
       
        vec_representation_conf_values_idv_class = avg_norm_cam_idv_class.flatten()
        
        npy_saving_path_for_conf_values = join_path(dst_dir_final_idv_class, label_idv+'_vec_representation_conf_values_idv_class.npy')
        np.save(npy_saving_path_for_conf_values,vec_representation_conf_values_idv_class)
        csv_saving_path_for_conf_values = join_path(dst_dir_final_idv_class, label_idv+'_vec_representation_conf_values_idv_class.csv')
        pd.DataFrame(vec_representation_conf_values_idv_class).to_csv(csv_saving_path_for_conf_values)
        
        ## select the probs ids from the mask....
        
        mask_for_cpg_ids_final = (avg_norm_cam_idv_class>threshold_value)  
        flatten_mask_for_cpg_ids_final = mask_for_cpg_ids_final.flatten()
        cpg_wrt_mask_for_idv_class =  CpG_probs_ids_65536[flatten_mask_for_cpg_ids_final]
        
        npy_saving_path_for_cpgids_values = join_path(dst_dir_final_idv_class, label_idv+'_vec_representation_cpgids_idv_class.npy')
        np.save(npy_saving_path_for_cpgids_values,cpg_wrt_mask_for_idv_class)
        csv_saving_path_for_cpgids_values = join_path(dst_dir_final_idv_class, label_idv+'_vec_representation_cpgids_idv_class.csv')
        pd.DataFrame(cpg_wrt_mask_for_idv_class).to_csv(csv_saving_path_for_cpgids_values)
        
        
        # select the probs IDS locaiton and extract coordinates ....
        
        probs_coordinates = np.where(mask_for_cpg_ids==1)
        
        row_x = probs_coordinates[0]
        row_x_exp = np.expand_dims(row_x, axis = -1)
        column_y = probs_coordinates[1]
        column_y_exp = np.expand_dims(column_y, axis = -1)
        
        #conf_values_for_selected_probs = vec_representation_conf_values_idv_class[vec_representation_mask_idv_class]
        #conf_values_for_selected_probs_exp = np.expand_dims(conf_values_for_selected_probs, axis = -1)   
        conf_values_for_selected_probs_masked =  vec_representation_conf_values_idv_class[flatten_mask_for_cpg_ids_final]
        conf_values_for_selected_probs_exp_masked = np.expand_dims(conf_values_for_selected_probs_masked,axis=-1)

        vcpg_wrt_mask_for_idv_class_exp = np.expand_dims(cpg_wrt_mask_for_idv_class,axis=-1)
        
        ids_xy_conf_values = np.concatenate((vcpg_wrt_mask_for_idv_class_exp,row_x_exp,column_y_exp,conf_values_for_selected_probs_exp_masked),axis = 1)
    
        npy_saving_path_for_cpgids_xy_class_conf = join_path(dst_dir_final_idv_class, label_idv+'_vcpgids_xy_class_conf.npy')
        np.save(npy_saving_path_for_cpgids_xy_class_conf,ids_xy_conf_values)
        csv_saving_path_for_cpgids_xy_class_conf = join_path(dst_dir_final_idv_class, label_idv+'_vcpgids_xy_class_conf.csv')
        pd.DataFrame(ids_xy_conf_values).to_csv(csv_saving_path_for_cpgids_xy_class_conf)
        
        
        ### Mapping to the gene space ..........
        #pdb.set_trace()
        
        mapping_CpGIDS_to_Gene_space(Gene_IDs_path, npy_saving_path_for_cpgids_values)

    
    #     pdb.set_trace()
        
    #     if kl ==0:
    #         cpg_mask_all_classes = vec_representation_mask_idv_class
    #         conf_values_for_all_classes = vec_representation_conf_values_idv_class
    #         cpg_ids_for_all_classes = cpg_wrt_mask_for_idv_class
    #     else:
    #         cpg_mask_all_classes = np.concatenate((cpg_mask_all_classes,vec_representation_mask_idv_class) ,axis = 0)
    #         conf_values_for_all_classes = np.concatenate((conf_values_for_all_classes,vec_representation_conf_values_idv_class),axis = 0)
    #         cpg_ids_for_all_classes = np.concatenate((cpg_ids_for_all_classes,cpg_wrt_mask_for_idv_class),axis = 0)
            
    
    # pdb.set_trace()
    
    # cpg_mask_all_classes = np.array(cpg_mask_all_classes)
    # npy_saving_path_for_mask_all_cases= join_path(dst_dir_final, 'vec_representation_mask_all_class.npy')
    # np.save(npy_saving_path_for_mask_all_cases,cpg_mask_all_classes)
    # csv_saving_path_for_masks_all_cases = join_path(dst_dir_final, 'vec_representation_mask_all_class.csv')
    # pd.DataFrame(cpg_mask_all_classes).to_csv(csv_saving_path_for_masks_all_cases)
    
    # conf_values_for_all_classes = np.array(conf_values_for_all_classes)
    # npy_saving_path_for_conf_values_all_cases= join_path(dst_dir_final, 'vec_representation_conf_values_all_class.npy')
    # np.save(npy_saving_path_for_conf_values_all_cases,conf_values_for_all_classes)
    # csv_saving_path_for_conf_values_all_cases = join_path(dst_dir_final, 'vec_representation_conf_values_all_class.csv')
    # pd.DataFrame(conf_values_for_all_classes).to_csv(csv_saving_path_for_conf_values_all_cases)
    
    # cpg_ids_for_all_classes = np.array(cpg_ids_for_all_classes)
    # npy_saving_path_for_cpgids_all_cases= join_path(dst_dir_final, 'vec_representation_cpgids_all_class.npy')
    # np.save(npy_saving_path_for_cpgids_all_cases,cpg_ids_for_all_classes)
    # csv_saving_path_for_cpgids_all_cases = join_path(dst_dir_final, 'vec_representation_cpgids_all_class.csv')
    # pd.DataFrame(cpg_ids_for_all_classes).to_csv(csv_saving_path_for_cpgids_all_cases)
    
    #y_pred_ac = np.array(y_pred_ac)
    ## Expand the dimension to save the file....
    case_ids = np.expand_dims(case_ids,axis=-1)
    labels_ac = np.expand_dims(labels_ac,axis=-1)
    y_pred_ac = np.expand_dims(y_pred_ac,axis=-1)
    y_pred_conf = np.expand_dims(y_pred_conf, axis=-1)
    name_row = ['Case_IDs','GT','PRED_CLASS','CONT_value']
    name_row_exp = np.expand_dims(name_row, axis = 0)
    mat_to_save = np.concatenate((case_ids,labels_ac,y_pred_ac,y_pred_conf),axis = 1)
    mat_to_save = np.array(mat_to_save)
    #pdb.set_trace()  
    mat_to_save_final = np.concatenate((name_row_exp,mat_to_save),axis = 0)
    #csv_saving_path = join_path(dst_dir_final, unique_ac_label[0]+'_vs_'+unique_ac_label[1]+'_outputs.csv')
    csv_saving_path = join_path(dst_dir_final, 'model_predictions.csv')
    pd.DataFrame(mat_to_save_final).to_csv(csv_saving_path)
    

def generate_heatmaps_to_avg_heatmaps_wrt_class_and_mapping_to_CpG_and_Genes_mapping_beta_space(case_ids, CpG_probs_ids_65536, labels_ac, y_test, y_hat, original_slices, dl_features, Gene_IDs_path, dst_dir_final):
    
    _,img_h,img_w,_ = original_slices.shape
    num_cases,H_in,W_in,NFmaps = dl_features.shape
    
       
    if len(y_test.shape)>1:
        y_test = np.argmax(y_test, axis=1)
       
    y_pred_conf = np.max(y_hat,axis=1)         
    if len(y_hat.shape)>1:
        y_pred = np.argmax(y_hat, axis=1)
    
    unique_encode = np.unique(y_test)
    unique_ac_label = np.unique(labels_ac)
    
    y_pred_ac = []
    for kk in range(num_cases):
        idv_label = y_pred[kk]
        idx_encoded_value = np.where(idv_label == unique_encode)
        #label_zero_ac = y_ac_test[idx_zero]
        y_pred_ac.append(unique_ac_label[idx_encoded_value[0][0]])
   
    y_pred_ac = np.array(y_pred_ac)


    cpg_mask_all_classes = []
    conf_values_for_all_classes = []
    cpg_ids_for_all_classes = []
    
   # pdb.set_trace()
    
    for kl, label_idv in enumerate(unique_ac_label):
        print(kl, label_idv)
        
        
        if not os.path.isdir("%s/%s"%(dst_dir_final,label_idv)):
            os.makedirs("%s/%s"%(dst_dir_final,label_idv))

        dst_dir_final_idv_class = join_path(dst_dir_final, label_idv+'/')

        # select all necessary information (labels, matrix, .... ) 
        idx_sets = np.where(y_pred_ac == label_idv)
        
        ids_for_selected_class = case_ids[idx_sets[0]]
        GT_for_selected_class = labels_ac[idx_sets[0]]
        PD_for_selected_class = y_pred_ac[idx_sets[0]]
        X_for_selected_class = original_slices[idx_sets[0]]
        DLF_for_selected_class = dl_features[idx_sets[0]]

        # TP_indecs = []
        # FP_indecs = []

        # for cc in range(len(GT_for_selected_class)):
            
        #     gt_idv = GT_for_selected_class[cc]
        #     pd_idv = PD_for_selected_class[cc]
            
        #     if gt_idv == pd_idv:
        #         TP_indecs.append(cc)
        #     else:
        #         FP_indecs.append(cc)
    
        # TP_indecs = np.array(TP_indecs)
        # FP_indecs = np.array(FP_indecs)
        
        # TP_ids_sc = ids_for_selected_class[TP_indecs]
        # FP_ids_sc = ids_for_selected_class[FP_indecs]
        # TP_gt_sc = GT_for_selected_class[TP_indecs]
        # FP_gt_sc = GT_for_selected_class[FP_indecs]
        # TP_pd_sc = PD_for_selected_class[TP_indecs]
        # FP_pd_sc = PD_for_selected_class[FP_indecs]
        # TP_x_sc = X_for_selected_class[TP_indecs]
        # FP_x_sc = X_for_selected_class[FP_indecs]
        # TP_DLF_sc = DLF_for_selected_class[TP_indecs]
        # FP_DLF_sc = DLF_for_selected_class[FP_indecs]
        
        cam_all_idvc = []
        
        num_samples_in_each_class = len(ids_for_selected_class)
        ### process for TP sampels.....
        for tp_id in range(num_samples_in_each_class):
            idv_case_id = ids_for_selected_class[tp_id]
            idv_case_label = PD_for_selected_class[tp_id]
            input_images = X_for_selected_class[tp_id]
            
            #input_image_gray = np.squeeze(input_images[:,:,:])
            input_images_color = np.concatenate((input_images,input_images,input_images),axis=-1)
            input_images_color = (input_images_color.astype(np.float64)-input_images_color.min()) / (input_images_color.max()-input_images_color.min()) # normalize the data to 0 - 1
            input_images_color = 255 * input_images_color # Now scale by 255
            input_images_color = input_images_color.astype(np.uint8)
            
            conv_output = np.squeeze(DLF_for_selected_class[tp_id])
            
            #H_idv, W_idv, NFmaps_idv = conv_output.shape 
            #average_fm = np.mean(array, axis=0)).
            #rand_samples = random.sample(range(0,NFmaps_idv),how_many_samples)
                # generate heatmap
            #cam = conv_output[:, :, feature_number - 1] 
            
            cam_init = np.mean(conv_output, axis=2)
            #cam = conv_output
            #cam /= np.max(cam)
            cam = (cam_init-cam_init.min())/(cam_init.max()-cam_init.min())
            cam = cv2.resize(cam, (img_h,img_w))
            
            if GT_for_selected_class[tp_id] == PD_for_selected_class[tp_id]:
                cam_all_idvc.append(cam)
                
            heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
            # overlay heatmap on original image
    
            #pdb.set_trace()
            heatmap_flair = cv2.addWeighted(input_images_color, alpha, heatmap, 1 - alpha, 0)
                          
            #fam, conv_output_fm, class_probs = self._heatmap_of_feature_helper(image_path, feature_number)
            final_dst_image = join_path(dst_dir_final_idv_class, idv_case_id+'_'+idv_case_label+'.png')
            final_dst_heatmap = join_path(dst_dir_final_idv_class, idv_case_id+'_'+idv_case_label+'_hp.png')
            cv2.imwrite(final_dst_image, input_images_color.astype(np.uint8, copy=False))
            cv2.imwrite(final_dst_heatmap, heatmap_flair.astype(np.uint8, copy=False))


        
        # Save the average heatmaps......
        cam_all_idvc = np.array(cam_all_idvc)
        avg_cam_all_idvc_init = np.mean(cam_all_idvc, axis=0)
    
        
        avg_norm_cam_idv_class = (avg_cam_all_idvc_init-avg_cam_all_idvc_init.min())/(avg_cam_all_idvc_init.max()-avg_cam_all_idvc_init.min())

        avg_heatmap_idv_class = cv2.applyColorMap(np.uint8(255 * avg_norm_cam_idv_class), cv2.COLORMAP_JET)
        hp_avg_saving_path = join_path(dst_dir_final_idv_class ,label_idv+'_mean_heatmaps.png')                    
        cv2.imwrite(hp_avg_saving_path, avg_heatmap_idv_class.astype(np.uint8, copy=False))
        # Create Binary image from the average heatmaps......   
        threshold_value = 0.70
        binary_for_heatmaps_idv_cls = (avg_norm_cam_idv_class>threshold_value)*255
        hp_avg_mask_saving_path = join_path(dst_dir_final_idv_class ,label_idv+'_mean_heatmaps_mask.png')                    
        cv2.imwrite(hp_avg_mask_saving_path, binary_for_heatmaps_idv_cls.astype(np.uint8, copy=False))
        
        # Now convert the matrix to vector represnetation....and select the CpG ids...      
        #matrix.flatten(order='C') ### columns wise matrix to vector represenation...
        mask_for_cpg_ids = (avg_norm_cam_idv_class>threshold_value)*1
        vec_representation_mask_idv_class = mask_for_cpg_ids.flatten()
        
        npy_saving_path_for_mask = join_path(dst_dir_final_idv_class, label_idv+'_vec_representation_mask_idv_class.npy')
        np.save(npy_saving_path_for_mask,vec_representation_mask_idv_class)
        csv_saving_path_for_mask = join_path(dst_dir_final_idv_class, label_idv+'_vec_representation_mask_idv_class.csv')
        pd.DataFrame(vec_representation_mask_idv_class).to_csv(csv_saving_path_for_mask)
        
        ## Now extract the actual confidence values ....
    
       
        vec_representation_conf_values_idv_class = avg_norm_cam_idv_class.flatten()
        
        npy_saving_path_for_conf_values = join_path(dst_dir_final_idv_class, label_idv+'_vec_representation_conf_values_idv_class.npy')
        np.save(npy_saving_path_for_conf_values,vec_representation_conf_values_idv_class)
        csv_saving_path_for_conf_values = join_path(dst_dir_final_idv_class, label_idv+'_vec_representation_conf_values_idv_class.csv')
        pd.DataFrame(vec_representation_conf_values_idv_class).to_csv(csv_saving_path_for_conf_values)
        
        ## select the probs ids from the mask....
        
        mask_for_cpg_ids_final = (avg_norm_cam_idv_class>threshold_value)  
        flatten_mask_for_cpg_ids_final = mask_for_cpg_ids_final.flatten()
        cpg_wrt_mask_for_idv_class =  CpG_probs_ids_65536[flatten_mask_for_cpg_ids_final]
        
        npy_saving_path_for_cpgids_values = join_path(dst_dir_final_idv_class, label_idv+'_vec_representation_cpgids_idv_class.npy')
        np.save(npy_saving_path_for_cpgids_values,cpg_wrt_mask_for_idv_class)
        csv_saving_path_for_cpgids_values = join_path(dst_dir_final_idv_class, label_idv+'_vec_representation_cpgids_idv_class.csv')
        pd.DataFrame(cpg_wrt_mask_for_idv_class).to_csv(csv_saving_path_for_cpgids_values)
        
        
        # select the probs IDS locaiton and extract coordinates ....
        
        probs_coordinates = np.where(mask_for_cpg_ids==1)
        
        row_x = probs_coordinates[0]
        row_x_exp = np.expand_dims(row_x, axis = -1)
        column_y = probs_coordinates[1]
        column_y_exp = np.expand_dims(column_y, axis = -1)
        
        #conf_values_for_selected_probs = vec_representation_conf_values_idv_class[vec_representation_mask_idv_class]
        #conf_values_for_selected_probs_exp = np.expand_dims(conf_values_for_selected_probs, axis = -1)   
        conf_values_for_selected_probs_masked =  vec_representation_conf_values_idv_class[flatten_mask_for_cpg_ids_final]
        conf_values_for_selected_probs_exp_masked = np.expand_dims(conf_values_for_selected_probs_masked,axis=-1)

        vcpg_wrt_mask_for_idv_class_exp = np.expand_dims(cpg_wrt_mask_for_idv_class,axis=-1)
        
        ids_xy_conf_values = np.concatenate((vcpg_wrt_mask_for_idv_class_exp,row_x_exp,column_y_exp,conf_values_for_selected_probs_exp_masked),axis = 1)
    
        npy_saving_path_for_cpgids_xy_class_conf = join_path(dst_dir_final_idv_class, label_idv+'_vcpgids_xy_class_conf.npy')
        np.save(npy_saving_path_for_cpgids_xy_class_conf,ids_xy_conf_values)
        csv_saving_path_for_cpgids_xy_class_conf = join_path(dst_dir_final_idv_class, label_idv+'_vcpgids_xy_class_conf.csv')
        pd.DataFrame(ids_xy_conf_values).to_csv(csv_saving_path_for_cpgids_xy_class_conf)
        
        
        ### Mapping to the gene space ..........
        #pdb.set_trace()
        
        mapping_CpGIDS_to_Gene_space(Gene_IDs_path, npy_saving_path_for_cpgids_values)

        ### >>>>>>>>>>>>>>>>>>>>>>>>>. SELECT THE MAX-MIN-AVERAGE VAlues of the probs for the indvidula class for selected probs...
        mask = vec_representation_mask_idv_class
        del vec_representation_mask_idv_class
        idv_beta = X_for_selected_class
         
        beta_max_idv_class = idv_beta.max(axis=0)
        flatten_beta_max_idv_class = (np.squeeze(beta_max_idv_class)).flatten()
        beta_min_idv_class = idv_beta.min(axis=0)
        flatten_beta_min_idv_class = (np.squeeze(beta_min_idv_class)).flatten()
        beta_mean_idv_class = idv_beta.mean(axis=0)
        flatten_beta_mean_idv_class = (np.squeeze(beta_mean_idv_class)).flatten()

        #beta_max_idv_class_exp = np.expand_dims(flatten_beta_max_idv_class,axis=-1)
        #beta_min_idv_class_exp  = np.expand_dims(flatten_beta_min_idv_class,axis=-1)
        #beta_mean_idv_class_exp  = np.expand_dims(flatten_beta_mean_idv_class,axis=-1)
        
        nonzero_index = np.nonzero(mask)
        mx_beta_final = flatten_beta_max_idv_class[nonzero_index]  
        beta_max_idv_class_exp = np.expand_dims(mx_beta_final,axis=-1)
        mn_beta_final = flatten_beta_min_idv_class[nonzero_index]
        beta_min_idv_class_exp = np.expand_dims(mn_beta_final,axis=-1)
        avg_beta_final = flatten_beta_mean_idv_class[nonzero_index]
        beta_mean_idv_class_exp = np.expand_dims(avg_beta_final,axis=-1)

        concate_mx_mn_mean = np.concatenate((beta_max_idv_class_exp,beta_min_idv_class_exp,beta_mean_idv_class_exp),axis=1)
        
        class_n_to_use = label_idv
        beta_mx_mn_mean_sp = join_path(dst_dir_final_idv_class,class_n_to_use[0]+'_beta_mx_mn_mean_for_selected_probs.npy')
        np.save(beta_mx_mn_mean_sp,concate_mx_mn_mean)
        
        #pdb.set_trace()
        
        name_row = ['MAX','MIN','MEAN']
        name_row_exp = np.expand_dims(name_row, axis = 0)
        concate_mx_mn_mean_final = np.concatenate((name_row_exp,concate_mx_mn_mean),axis = 0)
        csv_beta_mx_mn_mean_sp = join_path(dst_dir_final_idv_class, class_n_to_use[0]+'_beta_mx_mn_mean_for_selected_probs.csv')
        pd.DataFrame(concate_mx_mn_mean_final).to_csv(csv_beta_mx_mn_mean_sp)

        ### >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>..

    #     pdb.set_trace()
        
    #     if kl ==0:
    #         cpg_mask_all_classes = vec_representation_mask_idv_class
    #         conf_values_for_all_classes = vec_representation_conf_values_idv_class
    #         cpg_ids_for_all_classes = cpg_wrt_mask_for_idv_class
    #     else:
    #         cpg_mask_all_classes = np.concatenate((cpg_mask_all_classes,vec_representation_mask_idv_class) ,axis = 0)
    #         conf_values_for_all_classes = np.concatenate((conf_values_for_all_classes,vec_representation_conf_values_idv_class),axis = 0)
    #         cpg_ids_for_all_classes = np.concatenate((cpg_ids_for_all_classes,cpg_wrt_mask_for_idv_class),axis = 0)
            
    
    # pdb.set_trace()
    
    # cpg_mask_all_classes = np.array(cpg_mask_all_classes)
    # npy_saving_path_for_mask_all_cases= join_path(dst_dir_final, 'vec_representation_mask_all_class.npy')
    # np.save(npy_saving_path_for_mask_all_cases,cpg_mask_all_classes)
    # csv_saving_path_for_masks_all_cases = join_path(dst_dir_final, 'vec_representation_mask_all_class.csv')
    # pd.DataFrame(cpg_mask_all_classes).to_csv(csv_saving_path_for_masks_all_cases)
    
    # conf_values_for_all_classes = np.array(conf_values_for_all_classes)
    # npy_saving_path_for_conf_values_all_cases= join_path(dst_dir_final, 'vec_representation_conf_values_all_class.npy')
    # np.save(npy_saving_path_for_conf_values_all_cases,conf_values_for_all_classes)
    # csv_saving_path_for_conf_values_all_cases = join_path(dst_dir_final, 'vec_representation_conf_values_all_class.csv')
    # pd.DataFrame(conf_values_for_all_classes).to_csv(csv_saving_path_for_conf_values_all_cases)
    
    # cpg_ids_for_all_classes = np.array(cpg_ids_for_all_classes)
    # npy_saving_path_for_cpgids_all_cases= join_path(dst_dir_final, 'vec_representation_cpgids_all_class.npy')
    # np.save(npy_saving_path_for_cpgids_all_cases,cpg_ids_for_all_classes)
    # csv_saving_path_for_cpgids_all_cases = join_path(dst_dir_final, 'vec_representation_cpgids_all_class.csv')
    # pd.DataFrame(cpg_ids_for_all_classes).to_csv(csv_saving_path_for_cpgids_all_cases)
    
    #y_pred_ac = np.array(y_pred_ac)
    ## Expand the dimension to save the file....
    case_ids = np.expand_dims(case_ids,axis=-1)
    labels_ac = np.expand_dims(labels_ac,axis=-1)
    y_pred_ac = np.expand_dims(y_pred_ac,axis=-1)
    y_pred_conf = np.expand_dims(y_pred_conf, axis=-1)
    name_row = ['Case_IDs','GT','PRED_CLASS','CONT_value']
    name_row_exp = np.expand_dims(name_row, axis = 0)
    mat_to_save = np.concatenate((case_ids,labels_ac,y_pred_ac,y_pred_conf),axis = 1)
    mat_to_save = np.array(mat_to_save)
    #pdb.set_trace()  
    mat_to_save_final = np.concatenate((name_row_exp,mat_to_save),axis = 0)
    #csv_saving_path = join_path(dst_dir_final, unique_ac_label[0]+'_vs_'+unique_ac_label[1]+'_outputs.csv')
    csv_saving_path = join_path(dst_dir_final, 'model_predictions.csv')
    pd.DataFrame(mat_to_save_final).to_csv(csv_saving_path)


def generate_heatmaps_to_avg_heatmaps_wrt_class_and_mapping_to_CpG_and_Genes_mapping_beta_space_with_DENSE_WEIGHTS(case_ids, CpG_probs_ids_65536, labels_ac, y_test, y_hat, original_slices, dl_features, dense_weights, Gene_IDs_path, dst_dir_final):
    
    _,img_h,img_w,_ = original_slices.shape
    num_cases,H_in,W_in,NFmaps = dl_features.shape
    
       
    if len(y_test.shape)>1:
        y_test = np.argmax(y_test, axis=1)
       
    y_pred_conf = np.max(y_hat,axis=1)         
    if len(y_hat.shape)>1:
        y_pred = np.argmax(y_hat, axis=1)
    
    unique_encode = np.unique(y_test)
    unique_ac_label = np.unique(labels_ac)
    
    y_pred_ac = []
    for kk in range(num_cases):
        idv_label = y_pred[kk]
        idx_encoded_value = np.where(idv_label == unique_encode)
        #label_zero_ac = y_ac_test[idx_zero]
        y_pred_ac.append(unique_ac_label[idx_encoded_value[0][0]])
   
    y_pred_ac = np.array(y_pred_ac)


    cpg_mask_all_classes = []
    conf_values_for_all_classes = []
    cpg_ids_for_all_classes = []
    
   # pdb.set_trace()
    
    for kl, label_idv in enumerate(unique_ac_label):
        print(kl, label_idv)
        
        
        if not os.path.isdir("%s/%s"%(dst_dir_final,label_idv)):
            os.makedirs("%s/%s"%(dst_dir_final,label_idv))

        dst_dir_final_idv_class = join_path(dst_dir_final, label_idv+'/')

        # select all necessary information (labels, matrix, .... ) 
        idx_sets = np.where(y_pred_ac == label_idv)
        
        ids_for_selected_class = case_ids[idx_sets[0]]
        GT_for_selected_class = labels_ac[idx_sets[0]]
        PD_for_selected_class = y_pred_ac[idx_sets[0]]
        X_for_selected_class = original_slices[idx_sets[0]]
        DLF_for_selected_class = dl_features[idx_sets[0]]
        
        cam_all_idvc = []
        
        num_samples_in_each_class = len(ids_for_selected_class)
        ### process for TP sampels.....
        for tp_id in range(num_samples_in_each_class):
            idv_case_id = ids_for_selected_class[tp_id]
            idv_case_label = PD_for_selected_class[tp_id]
            input_images = X_for_selected_class[tp_id]
            
            
            # Get weights of dense layer for class_of_interest
        
            class_of_interest = int(idx_encoded_value[0][0])
            dense_weights_curent_class = dense_weights[:, class_of_interest]
            
            # if (idv_label == unique_encode[0]):
            #     y_pred_ac.append(unique_ac_label[0])
            # else: 
            #     y_pred_ac.append(unique_ac_label[1])
        
            idv_case_id = case_ids[kk]
            idv_case_label = labels_ac[kk]
            input_images = original_slices[kk]
            
            #input_image_gray = np.squeeze(input_images[:,:,:])
            input_images_color = np.concatenate((input_images,input_images,input_images),axis=-1)
            input_images_color = (input_images_color.astype(np.float64)-input_images_color.min()) / (input_images_color.max()-input_images_color.min()) # normalize the data to 0 - 1
            input_images_color = 255 * input_images_color # Now scale by 255
            input_images_color = input_images_color.astype(np.uint8)
            
            # Dot product of last conv layer (8,8,2048) with dense_weights_current_class (2048,,)
            last_conv_layer = np.squeeze(dl_features[kk])
            class_activation_map = np.dot(last_conv_layer, dense_weights_curent_class)
            
            # Normalize to -1 1 and rescale to 299, 299
            class_activation_map_resized = resize((class_activation_map - class_activation_map.min())/(class_activation_map.max() - class_activation_map.min()), (img_h,img_w))
            
            # #input_image_gray = np.squeeze(input_images[:,:,:])
            # input_images_color = np.concatenate((input_images,input_images,input_images),axis=-1)
            # input_images_color = (input_images_color.astype(np.float64)-input_images_color.min()) / (input_images_color.max()-input_images_color.min()) # normalize the data to 0 - 1
            # input_images_color = 255 * input_images_color # Now scale by 255
            # input_images_color = input_images_color.astype(np.uint8)
            
            # conv_output = np.squeeze(DLF_for_selected_class[tp_id])
            
            # #H_idv, W_idv, NFmaps_idv = conv_output.shape 
            # #average_fm = np.mean(array, axis=0)).
            # #rand_samples = random.sample(range(0,NFmaps_idv),how_many_samples)
            #     # generate heatmap
            # #cam = conv_output[:, :, feature_number - 1] 
            
            # cam_init = np.mean(conv_output, axis=2)
            # #cam = conv_output
            # #cam /= np.max(cam)
            # cam = (cam_init-cam_init.min())/(cam_init.max()-cam_init.min())
            # cam = cv2.resize(cam, (img_h,img_w))
            
            if GT_for_selected_class[tp_id] == PD_for_selected_class[tp_id]:
                cam_all_idvc.append(class_activation_map_resized)
                
            heatmap = cv2.applyColorMap(np.uint8(255 * class_activation_map_resized), cv2.COLORMAP_JET)
            # overlay heatmap on original image
    
            #pdb.set_trace()
            heatmap_flair = cv2.addWeighted(input_images_color, alpha, heatmap, 1 - alpha, 0)
                          
            #fam, conv_output_fm, class_probs = self._heatmap_of_feature_helper(image_path, feature_number)
            final_dst_image = join_path(dst_dir_final_idv_class, idv_case_id+'_'+idv_case_label+'.png')
            final_dst_heatmap = join_path(dst_dir_final_idv_class, idv_case_id+'_'+idv_case_label+'_hp.png')
            cv2.imwrite(final_dst_image, input_images_color.astype(np.uint8, copy=False))
            cv2.imwrite(final_dst_heatmap, heatmap_flair.astype(np.uint8, copy=False))


        
        # Save the average heatmaps......
        cam_all_idvc = np.array(cam_all_idvc)
        avg_cam_all_idvc_init = np.mean(cam_all_idvc, axis=0)
    
        
        avg_norm_cam_idv_class = (avg_cam_all_idvc_init-avg_cam_all_idvc_init.min())/(avg_cam_all_idvc_init.max()-avg_cam_all_idvc_init.min())

        avg_heatmap_idv_class = cv2.applyColorMap(np.uint8(255 * avg_norm_cam_idv_class), cv2.COLORMAP_JET)
        hp_avg_saving_path = join_path(dst_dir_final_idv_class ,label_idv+'_mean_heatmaps.png')                    
        cv2.imwrite(hp_avg_saving_path, avg_heatmap_idv_class.astype(np.uint8, copy=False))
        # Create Binary image from the average heatmaps......   
        threshold_value = 0.75
        binary_for_heatmaps_idv_cls = (avg_norm_cam_idv_class>threshold_value)*255
        hp_avg_mask_saving_path = join_path(dst_dir_final_idv_class ,label_idv+'_mean_heatmaps_mask.png')                    
        cv2.imwrite(hp_avg_mask_saving_path, binary_for_heatmaps_idv_cls.astype(np.uint8, copy=False))
        
        # Now convert the matrix to vector represnetation....and select the CpG ids...      
        #matrix.flatten(order='C') ### columns wise matrix to vector represenation...
        mask_for_cpg_ids = (avg_norm_cam_idv_class>threshold_value)*1
        vec_representation_mask_idv_class = mask_for_cpg_ids.flatten()
        
        npy_saving_path_for_mask = join_path(dst_dir_final_idv_class, label_idv+'_vec_representation_mask_idv_class.npy')
        np.save(npy_saving_path_for_mask,vec_representation_mask_idv_class)
        csv_saving_path_for_mask = join_path(dst_dir_final_idv_class, label_idv+'_vec_representation_mask_idv_class.csv')
        pd.DataFrame(vec_representation_mask_idv_class).to_csv(csv_saving_path_for_mask)
        
        ## Now extract the actual confidence values ....
    
       
        vec_representation_conf_values_idv_class = avg_norm_cam_idv_class.flatten()
        
        npy_saving_path_for_conf_values = join_path(dst_dir_final_idv_class, label_idv+'_vec_representation_conf_values_idv_class.npy')
        np.save(npy_saving_path_for_conf_values,vec_representation_conf_values_idv_class)
        csv_saving_path_for_conf_values = join_path(dst_dir_final_idv_class, label_idv+'_vec_representation_conf_values_idv_class.csv')
        pd.DataFrame(vec_representation_conf_values_idv_class).to_csv(csv_saving_path_for_conf_values)
        
        ## select the probs ids from the mask....
        
        mask_for_cpg_ids_final = (avg_norm_cam_idv_class>threshold_value)  
        flatten_mask_for_cpg_ids_final = mask_for_cpg_ids_final.flatten()
        cpg_wrt_mask_for_idv_class =  CpG_probs_ids_65536[flatten_mask_for_cpg_ids_final]
        
        npy_saving_path_for_cpgids_values = join_path(dst_dir_final_idv_class, label_idv+'_vec_representation_cpgids_idv_class.npy')
        np.save(npy_saving_path_for_cpgids_values,cpg_wrt_mask_for_idv_class)
        csv_saving_path_for_cpgids_values = join_path(dst_dir_final_idv_class, label_idv+'_vec_representation_cpgids_idv_class.csv')
        pd.DataFrame(cpg_wrt_mask_for_idv_class).to_csv(csv_saving_path_for_cpgids_values)
        
        
        # select the probs IDS locaiton and extract coordinates ....
        
        probs_coordinates = np.where(mask_for_cpg_ids==1)
        
        row_x = probs_coordinates[0]
        row_x_exp = np.expand_dims(row_x, axis = -1)
        column_y = probs_coordinates[1]
        column_y_exp = np.expand_dims(column_y, axis = -1)
        
        #conf_values_for_selected_probs = vec_representation_conf_values_idv_class[vec_representation_mask_idv_class]
        #conf_values_for_selected_probs_exp = np.expand_dims(conf_values_for_selected_probs, axis = -1)   
        conf_values_for_selected_probs_masked =  vec_representation_conf_values_idv_class[flatten_mask_for_cpg_ids_final]
        conf_values_for_selected_probs_exp_masked = np.expand_dims(conf_values_for_selected_probs_masked,axis=-1)

        vcpg_wrt_mask_for_idv_class_exp = np.expand_dims(cpg_wrt_mask_for_idv_class,axis=-1)
        
        ids_xy_conf_values = np.concatenate((vcpg_wrt_mask_for_idv_class_exp,row_x_exp,column_y_exp,conf_values_for_selected_probs_exp_masked),axis = 1)
    
        npy_saving_path_for_cpgids_xy_class_conf = join_path(dst_dir_final_idv_class, label_idv+'_vcpgids_xy_class_conf.npy')
        np.save(npy_saving_path_for_cpgids_xy_class_conf,ids_xy_conf_values)
        csv_saving_path_for_cpgids_xy_class_conf = join_path(dst_dir_final_idv_class, label_idv+'_vcpgids_xy_class_conf.csv')
        pd.DataFrame(ids_xy_conf_values).to_csv(csv_saving_path_for_cpgids_xy_class_conf)
        
        
        ### Mapping to the gene space ..........
        
        mapping_CpGIDS_to_Gene_space(Gene_IDs_path, npy_saving_path_for_cpgids_values)

        ### >>>>>>>>>>>>>>>>>>>>>>>>>. SELECT THE MAX-MIN-AVERAGE VAlues of the probs for the indvidula class for selected probs...
        mask = vec_representation_mask_idv_class
        del vec_representation_mask_idv_class
        idv_beta = X_for_selected_class
        del X_for_selected_class
        
        #pdb.set_trace()
        
        beta_max_idv_class = idv_beta.max(axis=0)
        flatten_beta_max_idv_class = (np.squeeze(beta_max_idv_class)).flatten()
        beta_min_idv_class = idv_beta.min(axis=0)
        flatten_beta_min_idv_class = (np.squeeze(beta_min_idv_class)).flatten()
        beta_mean_idv_class = idv_beta.mean(axis=0)
        flatten_beta_mean_idv_class = (np.squeeze(beta_mean_idv_class)).flatten()

        #beta_max_idv_class_exp = np.expand_dims(flatten_beta_max_idv_class,axis=-1)
        #beta_min_idv_class_exp  = np.expand_dims(flatten_beta_min_idv_class,axis=-1)
        #beta_mean_idv_class_exp  = np.expand_dims(flatten_beta_mean_idv_class,axis=-1)
        
        #nonzero_index = np.nonzero(mask==1)
        nonzero_index = np.flatnonzero(mask==1)
        mx_beta_final = flatten_beta_max_idv_class[nonzero_index]  
        beta_max_idv_class_exp = np.expand_dims(mx_beta_final,axis=-1)
        mn_beta_final = flatten_beta_min_idv_class[nonzero_index]
        beta_min_idv_class_exp = np.expand_dims(mn_beta_final,axis=-1)
        avg_beta_final = flatten_beta_mean_idv_class[nonzero_index]
        beta_mean_idv_class_exp = np.expand_dims(avg_beta_final,axis=-1)

        concate_mx_mn_mean = np.concatenate((beta_max_idv_class_exp,beta_min_idv_class_exp,beta_mean_idv_class_exp),axis=1)
        
        class_n_to_use = label_idv
        beta_mx_mn_mean_sp = join_path(dst_dir_final_idv_class,class_n_to_use+'_beta_mx_mn_mean_for_selected_probs.npy')
        np.save(beta_mx_mn_mean_sp,concate_mx_mn_mean)
        
        #pdb.set_trace()
        name_row = ['MAX','MIN','MEAN']
        name_row_exp = np.expand_dims(name_row, axis = 0)
        concate_mx_mn_mean_final = np.concatenate((name_row_exp,concate_mx_mn_mean),axis = 0)
        csv_beta_mx_mn_mean_sp = join_path(dst_dir_final_idv_class, class_n_to_use+'_beta_mx_mn_mean_for_selected_probs.csv')
        pd.DataFrame(concate_mx_mn_mean_final).to_csv(csv_beta_mx_mn_mean_sp)

        ### >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>..

    #     pdb.set_trace()
        
    #     if kl ==0:
    #         cpg_mask_all_classes = vec_representation_mask_idv_class
    #         conf_values_for_all_classes = vec_representation_conf_values_idv_class
    #         cpg_ids_for_all_classes = cpg_wrt_mask_for_idv_class
    #     else:
    #         cpg_mask_all_classes = np.concatenate((cpg_mask_all_classes,vec_representation_mask_idv_class) ,axis = 0)
    #         conf_values_for_all_classes = np.concatenate((conf_values_for_all_classes,vec_representation_conf_values_idv_class),axis = 0)
    #         cpg_ids_for_all_classes = np.concatenate((cpg_ids_for_all_classes,cpg_wrt_mask_for_idv_class),axis = 0)
            
    
    # pdb.set_trace()
    
    # cpg_mask_all_classes = np.array(cpg_mask_all_classes)
    # npy_saving_path_for_mask_all_cases= join_path(dst_dir_final, 'vec_representation_mask_all_class.npy')
    # np.save(npy_saving_path_for_mask_all_cases,cpg_mask_all_classes)
    # csv_saving_path_for_masks_all_cases = join_path(dst_dir_final, 'vec_representation_mask_all_class.csv')
    # pd.DataFrame(cpg_mask_all_classes).to_csv(csv_saving_path_for_masks_all_cases)
    
    # conf_values_for_all_classes = np.array(conf_values_for_all_classes)
    # npy_saving_path_for_conf_values_all_cases= join_path(dst_dir_final, 'vec_representation_conf_values_all_class.npy')
    # np.save(npy_saving_path_for_conf_values_all_cases,conf_values_for_all_classes)
    # csv_saving_path_for_conf_values_all_cases = join_path(dst_dir_final, 'vec_representation_conf_values_all_class.csv')
    # pd.DataFrame(conf_values_for_all_classes).to_csv(csv_saving_path_for_conf_values_all_cases)
    
    # cpg_ids_for_all_classes = np.array(cpg_ids_for_all_classes)
    # npy_saving_path_for_cpgids_all_cases= join_path(dst_dir_final, 'vec_representation_cpgids_all_class.npy')
    # np.save(npy_saving_path_for_cpgids_all_cases,cpg_ids_for_all_classes)
    # csv_saving_path_for_cpgids_all_cases = join_path(dst_dir_final, 'vec_representation_cpgids_all_class.csv')
    # pd.DataFrame(cpg_ids_for_all_classes).to_csv(csv_saving_path_for_cpgids_all_cases)
    
    #y_pred_ac = np.array(y_pred_ac)
    ## Expand the dimension to save the file....
    case_ids = np.expand_dims(case_ids,axis=-1)
    labels_ac = np.expand_dims(labels_ac,axis=-1)
    y_pred_ac = np.expand_dims(y_pred_ac,axis=-1)
    y_pred_conf = np.expand_dims(y_pred_conf, axis=-1)
    name_row = ['Case_IDs','GT','PRED_CLASS','CONT_value']
    name_row_exp = np.expand_dims(name_row, axis = 0)
    mat_to_save = np.concatenate((case_ids,labels_ac,y_pred_ac,y_pred_conf),axis = 1)
    mat_to_save = np.array(mat_to_save)
    #pdb.set_trace()  
    mat_to_save_final = np.concatenate((name_row_exp,mat_to_save),axis = 0)
    #csv_saving_path = join_path(dst_dir_final, unique_ac_label[0]+'_vs_'+unique_ac_label[1]+'_outputs.csv')
    csv_saving_path = join_path(dst_dir_final, 'model_predictions.csv')
    pd.DataFrame(mat_to_save_final).to_csv(csv_saving_path)

        

def generate_heatmaps_and_save_from_DFL_MRI(case_ids, labels_ac, y_test, y_hat, original_slices, dl_features, dst_dir_final):
    
    _,img_h,img_w,_ = original_slices.shape
    num_cases,H_in,W_in,NFmaps = dl_features.shape
    
       
    if len(y_test.shape)>1:
        y_test = np.argmax(y_test, axis=1)
       
    y_pred_conf = np.max(y_hat,axis=1)         
    if len(y_hat.shape)>1:
        y_pred = np.argmax(y_hat, axis=1)
    
    unique_encode = np.unique(y_test)
    unique_ac_label = np.unique(labels_ac)
    
    #idx_zero = np.where(y_test == 0)
    #label_zero_ac = y_ac_test[idx_zero]
    #skip_by = 6
    y_pred_ac = []

    
    for kk in range(num_cases):
        
        idv_label = y_pred[kk]
        
        if (idv_label == unique_encode[0]):
            y_pred_ac.append(unique_ac_label[0])
        else: 
            y_pred_ac.append(unique_ac_label[1])
    
        idv_case_id = case_ids[kk]
        idv_case_label = labels_ac[kk]
        input_slice_4modalities = np.squeeze(original_slices[kk])
        
        input_slice_flair = np.squeeze(input_slice_4modalities[:,:,2:5])
        input_slice_flair = input_slice_flair.astype(np.float64) / input_slice_flair.max() # normalize the data to 0 - 1
        input_slice_flair = 255 * input_slice_flair # Now scale by 255
        input_slice_flair = input_slice_flair.astype(np.uint8)
        
        input_slice_t1 = np.squeeze(input_slice_4modalities[:,:,8:11])
        input_slice_t1 = input_slice_t1.astype(np.float64) / input_slice_t1.max() # normalize the data to 0 - 1
        input_slice_t1 = 255 * input_slice_t1 # Now scale by 255
        input_slice_t1 = input_slice_t1.astype(np.uint8)
        
        input_slice_t1gd = np.squeeze(input_slice_4modalities[:,:,14:17])
        input_slice_t1gd = input_slice_t1gd.astype(np.float64) / input_slice_t1gd.max() # normalize the data to 0 - 1
        input_slice_t1gd = 255 * input_slice_t1gd # Now scale by 255
        input_slice_t1gd = input_slice_t1gd.astype(np.uint8)
        
        input_slice_t2 = np.squeeze(input_slice_4modalities[:,:,20:23])
        input_slice_t2 = input_slice_t2.astype(np.float64) / input_slice_t2.max() # normalize the data to 0 - 1
        input_slice_t2 = 255 * input_slice_t2 # Now scale by 255
        input_slice_t2 = input_slice_t2.astype(np.uint8)

        conv_output = np.squeeze(dl_features[kk])
        
        #H_idv, W_idv, NFmaps_idv = conv_output.shape 
        #average_fm = np.mean(array, axis=0)).
        #rand_samples = random.sample(range(0,NFmaps_idv),how_many_samples)
            # generate heatmap
        #cam = conv_output[:, :, feature_number - 1] 
        
        cam = np.mean(conv_output, axis=2)
        #cam = conv_output
        cam /= np.max(cam)
        cam = cv2.resize(cam, (img_h,img_w))
        heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
        # overlay heatmap on original image

        #pdb.set_trace()
        
        heatmap_flair = cv2.addWeighted(input_slice_flair, alpha, heatmap, 1 - alpha, 0)
        heatmap_t1 = cv2.addWeighted(input_slice_t1, alpha, heatmap, 1 - alpha, 0)
        heatmap_t1gd = cv2.addWeighted(input_slice_t1gd, alpha, heatmap, 1 - alpha, 0)
        heatmap_t2 = cv2.addWeighted(input_slice_t2, alpha, heatmap, 1 - alpha, 0)
                      
        #fam, conv_output_fm, class_probs = self._heatmap_of_feature_helper(image_path, feature_number)
        final_dst_image_flair = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_flair.png')
        final_dst_heatmap_flair = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_flair_hp.png')
        #cv2.imwrite(final_dst_image_flair, input_slice_flair[:,:,1])
        #pdb.set_trace()
        
        cv2.imwrite(final_dst_image_flair, cv2.normalize(src=input_slice_4modalities[:,:,3], dst=None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U))

        cv2.imwrite(final_dst_heatmap_flair, heatmap_flair.astype(np.uint8, copy=False))
        
        final_dst_image_t1 = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_t1.png')
        final_dst_heatmap_t1 = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_t1_hp.png')
        cv2.imwrite(final_dst_image_t1, cv2.normalize(src=input_slice_4modalities[:,:,9], dst=None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U))
        cv2.imwrite(final_dst_heatmap_t1, heatmap_t1.astype(np.uint8, copy=False))
        
        final_dst_image_t1gd = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_t1gd.png')
        final_dst_heatmap_t1gd = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_t1gd_hp.png')
        cv2.imwrite(final_dst_image_t1gd, cv2.normalize(src=input_slice_4modalities[:,:,15], dst=None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U))
        cv2.imwrite(final_dst_heatmap_t1gd, heatmap_t1gd.astype(np.uint8, copy=False))
        
        final_dst_image_t2 = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_t2.png')
        final_dst_heatmap_t2 = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_t2_hp.png')
        cv2.imwrite(final_dst_image_t2, cv2.normalize(src=input_slice_4modalities[:,:,21], dst=None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U))
        cv2.imwrite(final_dst_heatmap_t2, heatmap_t2.astype(np.uint8, copy=False))
        
                            
             
    y_pred_ac = np.array(y_pred_ac)
    
    ## Expand the dimension to save the file....
    case_ids = np.expand_dims(case_ids,axis=-1)
    labels_ac = np.expand_dims(labels_ac,axis=-1)
    y_pred_ac = np.expand_dims(y_pred_ac,axis=-1)
    y_pred_conf = np.expand_dims(y_pred_conf, axis=-1)
    
    name_row = ['Case_IDs','GT','PRED_CLASS','CONT_value']
    name_row_exp = np.expand_dims(name_row, axis = 0)
    mat_to_save = np.concatenate((case_ids,labels_ac,y_pred_ac,y_pred_conf),axis = 1)
    mat_to_save = np.array(mat_to_save)
    
    #pdb.set_trace()  
    mat_to_save_final = np.concatenate((name_row_exp,mat_to_save),axis = 0)

    #csv_saving_path = join_path(dst_dir_final, unique_ac_label[0]+'_vs_'+unique_ac_label[1]+'_outputs.csv')
    csv_saving_path = join_path(dst_dir_final, 'model_predictions.csv')
    pd.DataFrame(mat_to_save_final).to_csv(csv_saving_path)
    

def generate_heatmaps_and_identify_most_important_modality_family_subclasses(case_ids, labels_ac, labels_ac_subclass, y_test, y_hat, original_slices, dl_features, dst_dir_final):
    
    _,img_h,img_w,_ = original_slices.shape
    num_cases,H_in,W_in,NFmaps = dl_features.shape
    
       
    if len(y_test.shape)>1:
        y_test = np.argmax(y_test, axis=1)
       
    y_pred_conf = np.max(y_hat,axis=1)         
    if len(y_hat.shape)>1:
        y_pred = np.argmax(y_hat, axis=1)
    
    unique_encode = np.unique(y_test)
    unique_ac_label = np.unique(labels_ac)
    
    #idx_zero = np.where(y_test == 0)
    #label_zero_ac = y_ac_test[idx_zero]
    #skip_by = 6
    y_pred_ac = []

    
    for kk in range(num_cases):
        
        idv_label = y_pred[kk]
        
        if (idv_label == unique_encode[0]):
            y_pred_ac.append(unique_ac_label[0])
        else: 
            y_pred_ac.append(unique_ac_label[1])
    
        idv_case_id = case_ids[kk]
        idv_case_label = labels_ac[kk]
        input_slice_4modalities = np.squeeze(original_slices[kk])
        
        input_slice_flair = np.squeeze(input_slice_4modalities[:,:,2:5])
        input_slice_flair = input_slice_flair.astype(np.float64) / input_slice_flair.max() # normalize the data to 0 - 1
        input_slice_flair = 255 * input_slice_flair # Now scale by 255
        input_slice_flair = input_slice_flair.astype(np.uint8)
        
        input_slice_t1 = np.squeeze(input_slice_4modalities[:,:,8:11])
        input_slice_t1 = input_slice_t1.astype(np.float64) / input_slice_t1.max() # normalize the data to 0 - 1
        input_slice_t1 = 255 * input_slice_t1 # Now scale by 255
        input_slice_t1 = input_slice_t1.astype(np.uint8)
        
        input_slice_t1gd = np.squeeze(input_slice_4modalities[:,:,14:17])
        input_slice_t1gd = input_slice_t1gd.astype(np.float64) / input_slice_t1gd.max() # normalize the data to 0 - 1
        input_slice_t1gd = 255 * input_slice_t1gd # Now scale by 255
        input_slice_t1gd = input_slice_t1gd.astype(np.uint8)
        
        input_slice_t2 = np.squeeze(input_slice_4modalities[:,:,20:23])
        input_slice_t2 = input_slice_t2.astype(np.float64) / input_slice_t2.max() # normalize the data to 0 - 1
        input_slice_t2 = 255 * input_slice_t2 # Now scale by 255
        input_slice_t2 = input_slice_t2.astype(np.uint8)

        conv_output = np.squeeze(dl_features[kk])
        
        #H_idv, W_idv, NFmaps_idv = conv_output.shape 
        #average_fm = np.mean(array, axis=0)).
        #rand_samples = random.sample(range(0,NFmaps_idv),how_many_samples)
            # generate heatmap
        #cam = conv_output[:, :, feature_number - 1] 
        
        cam = np.mean(conv_output, axis=2)
        #cam = conv_output
        cam /= np.max(cam)
        cam = cv2.resize(cam, (img_h,img_w))
        heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
        # overlay heatmap on original image

        #pdb.set_trace()
        
        ## Generate the heatmaps and saving the images......
        
        heatmap_flair = cv2.addWeighted(input_slice_flair, alpha, heatmap, 1 - alpha, 0)
        heatmap_t1 = cv2.addWeighted(input_slice_t1, alpha, heatmap, 1 - alpha, 0)
        heatmap_t1gd = cv2.addWeighted(input_slice_t1gd, alpha, heatmap, 1 - alpha, 0)
        heatmap_t2 = cv2.addWeighted(input_slice_t2, alpha, heatmap, 1 - alpha, 0)
                      
        #fam, conv_output_fm, class_probs = self._heatmap_of_feature_helper(image_path, feature_number)
        final_dst_image_flair = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_flair.png')
        final_dst_heatmap_flair = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_flair_hp.png')
        #cv2.imwrite(final_dst_image_flair, input_slice_flair[:,:,1])
        #pdb.set_trace()
        
        cv2.imwrite(final_dst_image_flair, cv2.normalize(src=input_slice_4modalities[:,:,3], dst=None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U))

        cv2.imwrite(final_dst_heatmap_flair, heatmap_flair.astype(np.uint8, copy=False))
        
        final_dst_image_t1 = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_t1.png')
        final_dst_heatmap_t1 = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_t1_hp.png')
        cv2.imwrite(final_dst_image_t1, cv2.normalize(src=input_slice_4modalities[:,:,9], dst=None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U))
        cv2.imwrite(final_dst_heatmap_t1, heatmap_t1.astype(np.uint8, copy=False))
        
        final_dst_image_t1gd = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_t1gd.png')
        final_dst_heatmap_t1gd = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_t1gd_hp.png')
        cv2.imwrite(final_dst_image_t1gd, cv2.normalize(src=input_slice_4modalities[:,:,15], dst=None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U))
        cv2.imwrite(final_dst_heatmap_t1gd, heatmap_t1gd.astype(np.uint8, copy=False))
        
        final_dst_image_t2 = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_t2.png')
        final_dst_heatmap_t2 = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_t2_hp.png')
        cv2.imwrite(final_dst_image_t2, cv2.normalize(src=input_slice_4modalities[:,:,21], dst=None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U))
        cv2.imwrite(final_dst_heatmap_t2, heatmap_t2.astype(np.uint8, copy=False))
        
        ## Find the best modality from the heatmaps......   

        # Create the binary image from the HEATMAPS images....
        predicted_conf_images = np.uint8(255 * cam)
        predicted_conf_images_norm = predicted_conf_images/predicted_conf_images.max()
        
        threshold_value = 210
        ret,binary_img = cv2.threshold(predicted_conf_images,threshold_value,255,cv2.THRESH_BINARY)    # Mask for the forground region....(expected the tumor regions)
        binary_img_fg = (binary_img>125)*1
        invert_binary_img = cv2.bitwise_not(binary_img)     ## Mask for backgournd ....   
        binary_img_bg = (invert_binary_img>125)*1
        
        # masking the heatmaps coefficent with binray mask
        HFPxls = predicted_conf_images_norm*binary_img_fg
        HFPxls_total = HFPxls.sum()        
        HBPxls = predicted_conf_images_norm*binary_img_bg
        HBPxls_total = HBPxls.sum()

        #pdb.set_trace()        
        # Generating the importantancy for flair modality ...... 
        input_slice_flair_4ipt = np.squeeze(input_slice_4modalities[:,:,0:7])
        input_slice_flair_4ipt_mean = np.mean(input_slice_flair_4ipt, axis=2)
        input_slice_flair_4ipt_mean = (input_slice_flair_4ipt_mean-input_slice_flair_4ipt_mean.min())/(input_slice_flair_4ipt_mean.max()-input_slice_flair_4ipt_mean.min())

        HFPxls_flair = input_slice_flair_4ipt_mean*binary_img_fg
        HFPxls_flair_total = HFPxls_flair.sum()
        
        HBPxls_flair = input_slice_flair_4ipt_mean*binary_img_bg
        HBPxls_flair_total = HBPxls_flair.sum()

        
        flair_fg_normalized = HFPxls_total/HFPxls_flair_total
        flair_bg_normalized = HBPxls_total/HBPxls_flair_total
        
        flair_combined = flair_fg_normalized*binary_img_fg+flair_bg_normalized*binary_img_bg
        
        flair_expl_final_image = cv2.applyColorMap(np.uint8(255 * flair_combined), cv2.COLORMAP_JET)
        final_dst_image_flair_exp = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_flair_pxlimp.png')
        cv2.imwrite(final_dst_image_flair_exp, flair_expl_final_image.astype(np.uint8, copy=False))

        # Generating the importantancy for >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>> T1 modality ...... 
        input_slice_t1_4ipt = np.squeeze(input_slice_4modalities[:,:,7:14])
        input_slice_t1_4ipt_mean = np.mean(input_slice_t1_4ipt, axis=2)
        input_slice_t1_4ipt_mean = (input_slice_t1_4ipt_mean-input_slice_t1_4ipt_mean.min())/(input_slice_t1_4ipt_mean.max()-input_slice_t1_4ipt_mean.min())

        HFPxls_t1 = input_slice_t1_4ipt_mean*binary_img_fg
        HFPxls_t1_total = HFPxls_t1.sum()
        
        HBPxls_t1 = input_slice_t1_4ipt_mean*binary_img_bg
        HBPxls_t1_total = HBPxls_t1.sum()

        
        t1_fg_normalized = HFPxls_total/HFPxls_t1_total
        t1_bg_normalized = HBPxls_total/HBPxls_t1_total
        
        t1_combined = t1_fg_normalized*binary_img_fg+t1_bg_normalized*binary_img_bg
        
        t1_expl_final_image = cv2.applyColorMap(np.uint8(255 * t1_combined), cv2.COLORMAP_JET)
        final_dst_image_t1_exp = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_t1_pxlimp.png')
        cv2.imwrite(final_dst_image_t1_exp, t1_expl_final_image.astype(np.uint8, copy=False))
        
        # Generating the importantancy for >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>T1gd modality ...... 
        input_slice_t1gd_4ipt = np.squeeze(input_slice_4modalities[:,:,14:21])
        input_slice_t1gd_4ipt_mean = np.mean(input_slice_t1gd_4ipt, axis=2)
        input_slice_t1gd_4ipt_mean = (input_slice_t1gd_4ipt_mean-input_slice_t1gd_4ipt_mean.min())/(input_slice_t1gd_4ipt_mean.max()-input_slice_t1gd_4ipt_mean.min())

        HFPxls_t1gd = input_slice_t1gd_4ipt_mean*binary_img_fg
        HFPxls_t1gd_total = HFPxls_t1gd.sum()
        
        HBPxls_t1gd = input_slice_t1gd_4ipt_mean*binary_img_bg
        HBPxls_t1gd_total = HBPxls_t1gd.sum()

        
        t1gd_fg_normalized = HFPxls_total/HFPxls_t1gd_total
        t1gd_bg_normalized = HBPxls_total/HBPxls_t1gd_total
        
        t1gd_combined = t1gd_fg_normalized*binary_img_fg+t1gd_bg_normalized*binary_img_bg
        
        t1gd_expl_final_image = cv2.applyColorMap(np.uint8(255 * t1gd_combined), cv2.COLORMAP_JET)
        final_dst_image_t1gd_exp = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_t1gd_pxlimp.png')
        cv2.imwrite(final_dst_image_t1gd_exp, t1gd_expl_final_image.astype(np.uint8, copy=False))
        
        
        # Generating the importantancy for T2 modality ...... 
        input_slice_t2_4ipt = np.squeeze(input_slice_4modalities[:,:,21:28])
        input_slice_t2_4ipt_mean = np.mean(input_slice_t2_4ipt, axis=2)
        input_slice_t2_4ipt_mean = (input_slice_t2_4ipt_mean-input_slice_t2_4ipt_mean.min())/(input_slice_t2_4ipt_mean.max()-input_slice_t2_4ipt_mean.min())

        HFPxls_t2 = input_slice_t2_4ipt_mean*binary_img_fg
        HFPxls_t2_total = HFPxls_t2.sum()
        
        HBPxls_t2 = input_slice_t2_4ipt_mean*binary_img_bg
        HBPxls_t2_total = HBPxls_t2.sum()

        
        t2_fg_normalized = HFPxls_total/HFPxls_t2_total
        t2_bg_normalized = HBPxls_total/HBPxls_t2_total
        
        t2_combined = t2_fg_normalized*binary_img_fg+t2_bg_normalized*binary_img_bg
        
        ft2_expl_final_image = cv2.applyColorMap(np.uint8(255 * t2_combined), cv2.COLORMAP_JET)
        final_dst_image_t2_exp = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_t2_pxlimp.png')
        cv2.imwrite(final_dst_image_t2_exp, ft2_expl_final_image.astype(np.uint8, copy=False))
        
        
             
    y_pred_ac = np.array(y_pred_ac)
    
    #pdb.set_trace()
    ## Expand the dimension to save the file....
    case_ids = np.expand_dims(case_ids,axis=-1)
    labels_ac = np.expand_dims(labels_ac,axis=-1)
    #labels_ac_subclass = np.expand_dims(np.array(labels_ac_subclass),axis=-1)
    labels_ac_subclass = np.array(labels_ac_subclass)
    y_pred_ac = np.expand_dims(y_pred_ac,axis=-1)
    y_pred_conf = np.expand_dims(y_pred_conf, axis=-1)
    
    name_row = ['Case_IDs','GT','GT-subclasses','PRED_CLASS','CONT_value']
    name_row_exp = np.expand_dims(name_row, axis = 0)
    mat_to_save = np.concatenate((case_ids,labels_ac,labels_ac_subclass,y_pred_ac,y_pred_conf),axis = 1)
    mat_to_save = np.array(mat_to_save)
    
    #pdb.set_trace()  
    mat_to_save_final = np.concatenate((name_row_exp,mat_to_save),axis = 0)

    #csv_saving_path = join_path(dst_dir_final, unique_ac_label[0]+'_vs_'+unique_ac_label[1]+'_outputs.csv')
    csv_saving_path = join_path(dst_dir_final, 'model_predictions.csv')
    pd.DataFrame(mat_to_save_final).to_csv(csv_saving_path)
    
def generate_heatmaps_and_identify_most_important_modality(case_ids, labels_ac, y_test, y_hat, original_slices, dl_features, dst_dir_final):
    
    _,img_h,img_w,_ = original_slices.shape
    num_cases,H_in,W_in,NFmaps = dl_features.shape
    
       
    if len(y_test.shape)>1:
        y_test = np.argmax(y_test, axis=1)
       
    y_pred_conf = np.max(y_hat,axis=1)         
    if len(y_hat.shape)>1:
        y_pred = np.argmax(y_hat, axis=1)
    
    unique_encode = np.unique(y_test)
    unique_ac_label = np.unique(labels_ac)
    
    #idx_zero = np.where(y_test == 0)
    #label_zero_ac = y_ac_test[idx_zero]
    #skip_by = 6
    y_pred_ac = []

    
    for kk in range(num_cases):
        
        idv_label = y_pred[kk]
        
        if (idv_label == unique_encode[0]):
            y_pred_ac.append(unique_ac_label[0])
        else: 
            y_pred_ac.append(unique_ac_label[1])
    
        idv_case_id = case_ids[kk]
        idv_case_label = labels_ac[kk]
        input_slice_4modalities = np.squeeze(original_slices[kk])
        
        input_slice_flair = np.squeeze(input_slice_4modalities[:,:,2:5])
        input_slice_flair = input_slice_flair.astype(np.float64) / input_slice_flair.max() # normalize the data to 0 - 1
        input_slice_flair = 255 * input_slice_flair # Now scale by 255
        input_slice_flair = input_slice_flair.astype(np.uint8)
        
        input_slice_t1 = np.squeeze(input_slice_4modalities[:,:,8:11])
        input_slice_t1 = input_slice_t1.astype(np.float64) / input_slice_t1.max() # normalize the data to 0 - 1
        input_slice_t1 = 255 * input_slice_t1 # Now scale by 255
        input_slice_t1 = input_slice_t1.astype(np.uint8)
        
        input_slice_t1gd = np.squeeze(input_slice_4modalities[:,:,14:17])
        input_slice_t1gd = input_slice_t1gd.astype(np.float64) / input_slice_t1gd.max() # normalize the data to 0 - 1
        input_slice_t1gd = 255 * input_slice_t1gd # Now scale by 255
        input_slice_t1gd = input_slice_t1gd.astype(np.uint8)
        
        input_slice_t2 = np.squeeze(input_slice_4modalities[:,:,20:23])
        input_slice_t2 = input_slice_t2.astype(np.float64) / input_slice_t2.max() # normalize the data to 0 - 1
        input_slice_t2 = 255 * input_slice_t2 # Now scale by 255
        input_slice_t2 = input_slice_t2.astype(np.uint8)

        conv_output = np.squeeze(dl_features[kk])
        
        #H_idv, W_idv, NFmaps_idv = conv_output.shape 
        #average_fm = np.mean(array, axis=0)).
        #rand_samples = random.sample(range(0,NFmaps_idv),how_many_samples)
            # generate heatmap
        #cam = conv_output[:, :, feature_number - 1] 
        
        cam = np.mean(conv_output, axis=2)
        #cam = conv_output
        cam /= np.max(cam)
        cam = cv2.resize(cam, (img_h,img_w))
        heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
        # overlay heatmap on original image

        #pdb.set_trace()
        
        ## Generate the heatmaps and saving the images......
        
        heatmap_flair = cv2.addWeighted(input_slice_flair, alpha, heatmap, 1 - alpha, 0)
        heatmap_t1 = cv2.addWeighted(input_slice_t1, alpha, heatmap, 1 - alpha, 0)
        heatmap_t1gd = cv2.addWeighted(input_slice_t1gd, alpha, heatmap, 1 - alpha, 0)
        heatmap_t2 = cv2.addWeighted(input_slice_t2, alpha, heatmap, 1 - alpha, 0)
                      
        #fam, conv_output_fm, class_probs = self._heatmap_of_feature_helper(image_path, feature_number)
        final_dst_image_flair = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_flair.png')
        final_dst_heatmap_flair = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_flair_hp.png')
        #cv2.imwrite(final_dst_image_flair, input_slice_flair[:,:,1])
        #pdb.set_trace()
        
        cv2.imwrite(final_dst_image_flair, cv2.normalize(src=input_slice_4modalities[:,:,3], dst=None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U))

        cv2.imwrite(final_dst_heatmap_flair, heatmap_flair.astype(np.uint8, copy=False))
        
        final_dst_image_t1 = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_t1.png')
        final_dst_heatmap_t1 = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_t1_hp.png')
        cv2.imwrite(final_dst_image_t1, cv2.normalize(src=input_slice_4modalities[:,:,9], dst=None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U))
        cv2.imwrite(final_dst_heatmap_t1, heatmap_t1.astype(np.uint8, copy=False))
        
        final_dst_image_t1gd = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_t1gd.png')
        final_dst_heatmap_t1gd = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_t1gd_hp.png')
        cv2.imwrite(final_dst_image_t1gd, cv2.normalize(src=input_slice_4modalities[:,:,15], dst=None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U))
        cv2.imwrite(final_dst_heatmap_t1gd, heatmap_t1gd.astype(np.uint8, copy=False))
        
        final_dst_image_t2 = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_t2.png')
        final_dst_heatmap_t2 = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_t2_hp.png')
        cv2.imwrite(final_dst_image_t2, cv2.normalize(src=input_slice_4modalities[:,:,21], dst=None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U))
        cv2.imwrite(final_dst_heatmap_t2, heatmap_t2.astype(np.uint8, copy=False))
        
        ## Find the best modality from the heatmaps......   

        # Create the binary image from the HEATMAPS images....
        predicted_conf_images = np.uint8(255 * cam)
        predicted_conf_images_norm = predicted_conf_images/predicted_conf_images.max()
        
        threshold_value = 190
        ret,binary_img = cv2.threshold(predicted_conf_images,threshold_value,255,cv2.THRESH_BINARY)    # Mask for the forground region....(expected the tumor regions)
        binary_img_fg = (binary_img>125)*1
        invert_binary_img = cv2.bitwise_not(binary_img)     ## Mask for backgournd ....   
        binary_img_bg = (invert_binary_img>125)*1
        
        # masking the heatmaps coefficent with binray mask
        HFPxls = predicted_conf_images_norm*binary_img_fg
        HFPxls_total = HFPxls.sum()        
        HBPxls = predicted_conf_images_norm*binary_img_bg
        HBPxls_total = HBPxls.sum()

        #pdb.set_trace()        
        # Generating the importantancy for flair modality ...... 
        input_slice_flair_4ipt = np.squeeze(input_slice_4modalities[:,:,0:7])
        input_slice_flair_4ipt_mean = np.mean(input_slice_flair_4ipt, axis=2)
        input_slice_flair_4ipt_mean = (input_slice_flair_4ipt_mean-input_slice_flair_4ipt_mean.min())/(input_slice_flair_4ipt_mean.max()-input_slice_flair_4ipt_mean.min())

        HFPxls_flair = input_slice_flair_4ipt_mean*binary_img_fg
        HFPxls_flair_total = HFPxls_flair.sum()
        
        HBPxls_flair = input_slice_flair_4ipt_mean*binary_img_bg
        HBPxls_flair_total = HBPxls_flair.sum()

        
        flair_fg_normalized = HFPxls_total/HFPxls_flair_total
        flair_bg_normalized = HBPxls_total/HBPxls_flair_total
        
        flair_combined = flair_fg_normalized*binary_img_fg+flair_bg_normalized*binary_img_bg
        #flair_combined = flair_fg_normalized*binary_img_fg+flair_bg_normalized*binary_img_bg*0

        flair_expl_final_image = cv2.applyColorMap(np.uint8(255 * flair_combined), cv2.COLORMAP_JET)
        final_dst_image_flair_exp = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_flair_pxlimp.png')
        cv2.imwrite(final_dst_image_flair_exp, flair_expl_final_image.astype(np.uint8, copy=False))

        # Generating the importantancy for >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>> T1 modality ...... 
        input_slice_t1_4ipt = np.squeeze(input_slice_4modalities[:,:,7:14])
        input_slice_t1_4ipt_mean = np.mean(input_slice_t1_4ipt, axis=2)
        input_slice_t1_4ipt_mean = (input_slice_t1_4ipt_mean-input_slice_t1_4ipt_mean.min())/(input_slice_t1_4ipt_mean.max()-input_slice_t1_4ipt_mean.min())

        HFPxls_t1 = input_slice_t1_4ipt_mean*binary_img_fg
        HFPxls_t1_total = HFPxls_t1.sum()
        
        HBPxls_t1 = input_slice_t1_4ipt_mean*binary_img_bg
        HBPxls_t1_total = HBPxls_t1.sum()

        
        t1_fg_normalized = HFPxls_total/HFPxls_t1_total
        t1_bg_normalized = HBPxls_total/HBPxls_t1_total
        
        t1_combined = t1_fg_normalized*binary_img_fg+t1_bg_normalized*binary_img_bg
        #t1_combined = t1_fg_normalized*binary_img_fg+t1_bg_normalized*binary_img_bg*0

        t1_expl_final_image = cv2.applyColorMap(np.uint8(255 * t1_combined), cv2.COLORMAP_JET)
        final_dst_image_t1_exp = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_t1_pxlimp.png')
        cv2.imwrite(final_dst_image_t1_exp, t1_expl_final_image.astype(np.uint8, copy=False))
        
        # Generating the importantancy for >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>T1gd modality ...... 
        input_slice_t1gd_4ipt = np.squeeze(input_slice_4modalities[:,:,14:21])
        input_slice_t1gd_4ipt_mean = np.mean(input_slice_t1gd_4ipt, axis=2)
        input_slice_t1gd_4ipt_mean = (input_slice_t1gd_4ipt_mean-input_slice_t1gd_4ipt_mean.min())/(input_slice_t1gd_4ipt_mean.max()-input_slice_t1gd_4ipt_mean.min())

        HFPxls_t1gd = input_slice_t1gd_4ipt_mean*binary_img_fg
        HFPxls_t1gd_total = HFPxls_t1gd.sum()
        
        HBPxls_t1gd = input_slice_t1gd_4ipt_mean*binary_img_bg
        HBPxls_t1gd_total = HBPxls_t1gd.sum()

        
        t1gd_fg_normalized = HFPxls_total/HFPxls_t1gd_total
        t1gd_bg_normalized = HBPxls_total/HBPxls_t1gd_total
        
        t1gd_combined = t1gd_fg_normalized*binary_img_fg+t1gd_bg_normalized*binary_img_bg
        #t1gd_combined = t1gd_fg_normalized*binary_img_fg+t1gd_bg_normalized*binary_img_bg*0
        
        t1gd_expl_final_image = cv2.applyColorMap(np.uint8(255 * t1gd_combined), cv2.COLORMAP_JET)
        final_dst_image_t1gd_exp = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_t1gd_pxlimp.png')
        cv2.imwrite(final_dst_image_t1gd_exp, t1gd_expl_final_image.astype(np.uint8, copy=False))
        
        
        # Generating the importantancy for T2 modality ...... 
        input_slice_t2_4ipt = np.squeeze(input_slice_4modalities[:,:,21:28])
        input_slice_t2_4ipt_mean = np.mean(input_slice_t2_4ipt, axis=2)
        input_slice_t2_4ipt_mean = (input_slice_t2_4ipt_mean-input_slice_t2_4ipt_mean.min())/(input_slice_t2_4ipt_mean.max()-input_slice_t2_4ipt_mean.min())

        HFPxls_t2 = input_slice_t2_4ipt_mean*binary_img_fg
        HFPxls_t2_total = HFPxls_t2.sum()
        
        HBPxls_t2 = input_slice_t2_4ipt_mean*binary_img_bg
        HBPxls_t2_total = HBPxls_t2.sum()

        
        t2_fg_normalized = HFPxls_total/HFPxls_t2_total
        t2_bg_normalized = HBPxls_total/HBPxls_t2_total
        
        t2_combined = t2_fg_normalized*binary_img_fg+t2_bg_normalized*binary_img_bg
        #t2_combined = t2_fg_normalized*binary_img_fg+t2_bg_normalized*binary_img_bg*0
        
        ft2_expl_final_image = cv2.applyColorMap(np.uint8(255 * t2_combined), cv2.COLORMAP_JET)
        final_dst_image_t2_exp = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_t2_pxlimp.png')
        cv2.imwrite(final_dst_image_t2_exp, ft2_expl_final_image.astype(np.uint8, copy=False))
        
        
             
    y_pred_ac = np.array(y_pred_ac)
    
    ## Expand the dimension to save the file....
    case_ids = np.expand_dims(case_ids,axis=-1)
    labels_ac = np.expand_dims(labels_ac,axis=-1)
    y_pred_ac = np.expand_dims(y_pred_ac,axis=-1)
    y_pred_conf = np.expand_dims(y_pred_conf, axis=-1)
    
    name_row = ['Case_IDs','GT','PRED_CLASS','CONT_value']
    name_row_exp = np.expand_dims(name_row, axis = 0)
    mat_to_save = np.concatenate((case_ids,labels_ac,y_pred_ac,y_pred_conf),axis = 1)
    mat_to_save = np.array(mat_to_save)
    
    #pdb.set_trace()  
    mat_to_save_final = np.concatenate((name_row_exp,mat_to_save),axis = 0)

    #csv_saving_path = join_path(dst_dir_final, unique_ac_label[0]+'_vs_'+unique_ac_label[1]+'_outputs.csv')
    csv_saving_path = join_path(dst_dir_final, 'model_predictions.csv')
    pd.DataFrame(mat_to_save_final).to_csv(csv_saving_path)    
    
    
    
def generate_heatmaps_and_identify_most_important_modality_with_skull_stripping(case_ids, labels_ac, y_test, y_hat, original_slices, dl_features, file_name, dst_dir_final):
    
    ## Load the skull stripping model.... first....
    # model_loading_path = model_path+'model.h5'
    # model = keras.models.load_model(model_loading_path)
    # model.summary() 
    
    ## Take input shape and others....
    _,img_h,img_w,_ = original_slices.shape
    num_cases,H_in,W_in,NFmaps = dl_features.shape
    
       
    if len(y_test.shape)>1:
        y_test = np.argmax(y_test, axis=1)
       
    y_pred_conf = np.max(y_hat,axis=1)         
    if len(y_hat.shape)>1:
        y_pred = np.argmax(y_hat, axis=1)
    
    unique_encode = np.unique(y_test)
    unique_ac_label = np.unique(labels_ac)
    
    #idx_zero = np.where(y_test == 0)
    #label_zero_ac = y_ac_test[idx_zero]
    #skip_by = 6
    y_pred_ac = []

    fBR = []
    fTR = []
    t1BR = []
    t1TR = []
    t1gdBR = []
    t1gdTR = []
    t2BR = []
    t2TR = []
    
    for kk in range(num_cases):
        
        idv_label = y_pred[kk]
        
        if (idv_label == unique_encode[0]):
            y_pred_ac.append(unique_ac_label[0])
        else: 
            y_pred_ac.append(unique_ac_label[1])
    
        idv_case_id = case_ids[kk]
        idv_case_label = labels_ac[kk]
        input_slice_4modalities = np.squeeze(original_slices[kk])
        
        input_slice_flair = np.squeeze(input_slice_4modalities[:,:,2:5])
        input_slice_flair = input_slice_flair.astype(np.float64) / input_slice_flair.max() # normalize the data to 0 - 1
        input_slice_flair = 255 * input_slice_flair # Now scale by 255
        input_slice_flair = input_slice_flair.astype(np.uint8)
        
        input_slice_t1 = np.squeeze(input_slice_4modalities[:,:,8:11])
        input_slice_t1 = input_slice_t1.astype(np.float64) / input_slice_t1.max() # normalize the data to 0 - 1
        input_slice_t1 = 255 * input_slice_t1 # Now scale by 255
        input_slice_t1 = input_slice_t1.astype(np.uint8)
        
        input_slice_t1gd = np.squeeze(input_slice_4modalities[:,:,14:17])
        input_slice_t1gd = input_slice_t1gd.astype(np.float64) / input_slice_t1gd.max() # normalize the data to 0 - 1
        input_slice_t1gd = 255 * input_slice_t1gd # Now scale by 255
        input_slice_t1gd = input_slice_t1gd.astype(np.uint8)
        
        input_slice_t2 = np.squeeze(input_slice_4modalities[:,:,20:23])
        input_slice_t2 = input_slice_t2.astype(np.float64) / input_slice_t2.max() # normalize the data to 0 - 1
        input_slice_t2 = 255 * input_slice_t2 # Now scale by 255
        input_slice_t2 = input_slice_t2.astype(np.uint8)

        conv_output = np.squeeze(dl_features[kk])
        
        #H_idv, W_idv, NFmaps_idv = conv_output.shape 
        #average_fm = np.mean(array, axis=0)).
        #rand_samples = random.sample(range(0,NFmaps_idv),how_many_samples)
            # generate heatmap
        #cam = conv_output[:, :, feature_number - 1] 
        
        cam = np.mean(conv_output, axis=2)
        #cam = conv_output
        cam /= np.max(cam)
        cam = cv2.resize(cam, (img_h,img_w))
        heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
        # overlay heatmap on original image

        #pdb.set_trace()
        
        ## Generate the heatmaps and saving the images......
        
        heatmap_flair = cv2.addWeighted(input_slice_flair, alpha, heatmap, 1 - alpha, 0)
        heatmap_t1 = cv2.addWeighted(input_slice_t1, alpha, heatmap, 1 - alpha, 0)
        heatmap_t1gd = cv2.addWeighted(input_slice_t1gd, alpha, heatmap, 1 - alpha, 0)
        heatmap_t2 = cv2.addWeighted(input_slice_t2, alpha, heatmap, 1 - alpha, 0)
                      
        #fam, conv_output_fm, class_probs = self._heatmap_of_feature_helper(image_path, feature_number)
        final_dst_image_flair = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_flair.png')
        final_dst_heatmap_flair = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_flair_hp.png')
        final_dst_heatmap_flair_brain = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_flair_hp_brain.png')

        #cv2.imwrite(final_dst_image_flair, input_slice_flair[:,:,1])
        #pdb.set_trace()
        
        cv2.imwrite(final_dst_image_flair, cv2.normalize(src=input_slice_4modalities[:,:,3], dst=None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U))
        cv2.imwrite(final_dst_heatmap_flair, heatmap_flair.astype(np.uint8, copy=False))
        
        final_dst_image_t1 = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_t1.png')
        final_dst_heatmap_t1 = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_t1_hp.png')
        final_dst_heatmap_t1_brain = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_t1_hp_brain.png')

        cv2.imwrite(final_dst_image_t1, cv2.normalize(src=input_slice_4modalities[:,:,9], dst=None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U))
        cv2.imwrite(final_dst_heatmap_t1, heatmap_t1.astype(np.uint8, copy=False))
        
        final_dst_image_t1gd = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_t1gd.png')
        final_dst_heatmap_t1gd = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_t1gd_hp.png')
        final_dst_heatmap_t1gd_brain = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_t1gd_hp_brain.png')

        cv2.imwrite(final_dst_image_t1gd, cv2.normalize(src=input_slice_4modalities[:,:,15], dst=None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U))
        cv2.imwrite(final_dst_heatmap_t1gd, heatmap_t1gd.astype(np.uint8, copy=False))
        
        final_dst_image_t2 = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_t2.png')
        final_dst_heatmap_t2 = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_t2_hp.png')
        final_dst_heatmap_t2_brain = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_t2_hp_brain.png')

        cv2.imwrite(final_dst_image_t2, cv2.normalize(src=input_slice_4modalities[:,:,21], dst=None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U))
        cv2.imwrite(final_dst_heatmap_t2, heatmap_t2.astype(np.uint8, copy=False))
        
        ## Find the best modality from the heatmaps......   

        # Create the binary image from the HEATMAPS images....
        predicted_conf_images = np.uint8(255 * cam)
        predicted_conf_images_norm = predicted_conf_images/predicted_conf_images.max()
        
        threshold_value = 120
        ret,binary_img = cv2.threshold(predicted_conf_images,threshold_value,255,cv2.THRESH_BINARY)    # Mask for the forground region....(expected the tumor regions)
        binary_img_fg = (binary_img>125)*1
        invert_binary_img = cv2.bitwise_not(binary_img)     ## Mask for backgournd ....   
        binary_img_bg = (invert_binary_img>125)*1
        
        # masking the heatmaps coefficent with binray mask
        HFPxls = predicted_conf_images_norm*binary_img_fg
        HFPxls_total = HFPxls.sum()        
     
        #pdb.set_trace()        
        # Generating the importantancy for flair modality ...... 
        input_slice_flair_4ipt = np.squeeze(input_slice_4modalities[:,:,0:7])
        
        ####>>>>>>>>>>>>>>>>>>>>> APPLY THE SKULL SEGMENTATION MODEL HERE <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<  
        b0_mask_flair, mask_flair = median_otsu(input_slice_flair_4ipt, median_radius=2, numpass=1)
        flair_combined_mask =((mask_flair.sum(axis=2))>0)*1
        #flair_combined_mask = flair_combined_mask.T
        binary_img_bg_brain = fillhole(flair_combined_mask)
        binary_img_bg_brain_stack = np.stack([binary_img_bg_brain,binary_img_bg_brain,binary_img_bg_brain],axis=2)
        binary_img_bg_brain_stack = (binary_img_bg_brain_stack>0)
        
        input_slice_flair_4ipt_mean = np.mean(b0_mask_flair, axis=2)
        input_slice_flair_4ipt_mean = (input_slice_flair_4ipt_mean-input_slice_flair_4ipt_mean.min())/(input_slice_flair_4ipt_mean.max()-input_slice_flair_4ipt_mean.min())
        
        ## Save heatmaps only for the brain region.... 
        
        #pdb.set_trace()
        cv2.imwrite(final_dst_heatmap_flair_brain, binary_img_bg_brain_stack*heatmap_flair.astype(np.uint8, copy=False))

        ## >>>>>>>>>>>>>>>>>>>>>.. END OF BRAIN MASK EXTRACTION <<<<<<<<<<<<<<<<<<<<<<<<<<<
        
        # Generate binary mask except tumor ...
        binary_img_brain_except_tumor= cv2.bitwise_and(binary_img_bg,binary_img_bg_brain)

        # calculate the values for background pixels .......
        HBPxls = predicted_conf_images_norm*binary_img_brain_except_tumor
        HBPxls_total = HBPxls.sum() 
        
        HFPxls_flair = input_slice_flair_4ipt_mean*binary_img_fg
        HFPxls_flair_total = HFPxls_flair.sum()
        HBPxls_flair = input_slice_flair_4ipt_mean*binary_img_brain_except_tumor
        HBPxls_flair_total = HBPxls_flair.sum()

        #flair_fg_normalized = HFPxls_total/HFPxls_flair_total
        #flair_bg_normalized = HBPxls_total/HBPxls_flair_total
        
        flair_fg_normalized = HFPxls_flair_total/HFPxls_total
        flair_bg_normalized = HBPxls_flair_total/HFPxls_total
        
        fTR.append(flair_fg_normalized)
        fBR.append(flair_bg_normalized)

    
        cv2.imwrite(join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_mask_bg.png'), binary_img_bg * 255)
        cv2.imwrite(join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'mask_fg.png'), binary_img_fg * 255)
        cv2.imwrite(join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_mask_bg_brain_except_tumor.png'), binary_img_brain_except_tumor * 255)
        cv2.imwrite(join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_mask_bg_brain.png'), binary_img_bg_brain * 255)
        
        #pdb.set_trace()

        non_tissue_mask = cv2.bitwise_not(binary_img_bg_brain)+256
        cv2.imwrite(join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_mask_non_tissue.png'), non_tissue_mask * 255)

        flair_combined = flair_fg_normalized*binary_img_fg+flair_bg_normalized*binary_img_brain_except_tumor
        #flair_combined = cv2.bitwise_and(flair_combined, binary_img_bg_brain)
        #flair_combined = flair_fg_normalized*binary_img_fg+flair_bg_normalized*binary_img_bg*0

        flair_expl_final_image = cv2.applyColorMap(np.uint8(255 * flair_combined), cv2.COLORMAP_JET)
        final_dst_image_flair_exp = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_flair_pxlimp.png')
        cv2.imwrite(final_dst_image_flair_exp, flair_expl_final_image.astype(np.uint8, copy=False))

        # Generating the importantancy for >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>> T1 modality ...... 
        input_slice_t1_4ipt = np.squeeze(input_slice_4modalities[:,:,7:14])

        ####>>>>>>>>>>>>>>>>>>>>> APPLY THE SKULL SEGMENTATION MODEL HERE <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<  
        b0_mask_t1, mask_t1 = median_otsu(input_slice_t1_4ipt, median_radius=2, numpass=1)
        t1_combined_mask =((mask_t1.sum(axis=2))>0)*1
        #t1_combined_mask = t1_combined_mask.T
        binary_img_bg_brain = fillhole(t1_combined_mask)

        input_slice_t1_4ipt_mean = np.mean(b0_mask_t1, axis=2)
        input_slice_t1_4ipt_mean = (input_slice_t1_4ipt_mean-input_slice_t1_4ipt_mean.min())/(input_slice_t1_4ipt_mean.max()-input_slice_t1_4ipt_mean.min())

        cv2.imwrite(final_dst_heatmap_t1_brain, binary_img_bg_brain_stack*heatmap_t1.astype(np.uint8, copy=False))

        ## >>>>>>>>>>>>>>>>>>>>>.. END OF MASK EXTRACTION <<<<<<<<<<<<<<<<<<<<<<<<<<<
        
        # Generate binary mask except tumor ...
        #binary_img_brain_except_tumor= cv2.bitwise_and(binary_img_bg,binary_img_bg_brain)


        HFPxls_t1 = input_slice_t1_4ipt_mean*binary_img_fg
        HFPxls_t1_total = HFPxls_t1.sum()
        
        HBPxls_t1 = input_slice_t1_4ipt_mean*binary_img_brain_except_tumor
        HBPxls_t1_total = HBPxls_t1.sum()

        
        #t1_fg_normalized = HFPxls_total/HFPxls_t1_total
        #t1_bg_normalized = HBPxls_total/HBPxls_t1_total
        
        t1_fg_normalized = HFPxls_t1_total/HFPxls_total
        t1_bg_normalized = HBPxls_t1_total/HFPxls_total
        
        t1TR.append(t1_fg_normalized)
        t1BR.append(t1_bg_normalized)
        
        t1_combined = t1_fg_normalized*binary_img_fg+t1_bg_normalized*binary_img_brain_except_tumor
        #t1_combined = t1_fg_normalized*binary_img_fg+t1_bg_normalized*binary_img_bg*0

        t1_expl_final_image = cv2.applyColorMap(np.uint8(255 * t1_combined), cv2.COLORMAP_JET)
        final_dst_image_t1_exp = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_t1_pxlimp.png')
        cv2.imwrite(final_dst_image_t1_exp, t1_expl_final_image.astype(np.uint8, copy=False))
        
        # Generating the importantancy for >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>T1gd modality ...... 
        input_slice_t1gd_4ipt = np.squeeze(input_slice_4modalities[:,:,14:21])
        ####>>>>>>>>>>>>>>>>>>>>> APPLY THE SKULL SEGMENTATION MODEL HERE <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<
        b0_mask_t1gd, mask_t1gd = median_otsu(input_slice_t1gd_4ipt, median_radius=2, numpass=1)
        t1gd_combined_mask =((mask_t1gd.sum(axis=2))>0)*1
        #t1gd_combined_mask = t1gd_combined_mask.T
        #binary_img_bg = t1gd_combined_mask
        input_slice_t1gd_4ipt_mean = np.mean(b0_mask_t1gd, axis=2)
        input_slice_t1gd_4ipt_mean = (input_slice_t1gd_4ipt_mean-input_slice_t1gd_4ipt_mean.min())/(input_slice_t1gd_4ipt_mean.max()-input_slice_t1gd_4ipt_mean.min())

        cv2.imwrite(final_dst_heatmap_t1gd_brain, binary_img_bg_brain_stack*heatmap_t1gd.astype(np.uint8, copy=False))

        ### >>>>>>>>>>>>>>>>>>> Process END <<<<<<<<<<<<<<<<<<<<<
        HFPxls_t1gd = input_slice_t1gd_4ipt_mean*binary_img_fg
        HFPxls_t1gd_total = HFPxls_t1gd.sum()
        
        HBPxls_t1gd = input_slice_t1gd_4ipt_mean*binary_img_brain_except_tumor
        HBPxls_t1gd_total = HBPxls_t1gd.sum()

        
        #t1gd_fg_normalized = HFPxls_total/HFPxls_t1gd_total
        #t1gd_bg_normalized = HBPxls_total/HBPxls_t1gd_total
        
        t1gd_fg_normalized = HFPxls_t1gd_total/HBPxls_total
        t1gd_bg_normalized = HBPxls_t1gd_total/HBPxls_total
        
        t1gdTR.append(t1gd_fg_normalized)
        t1gdBR.append(t1gd_bg_normalized)
        
        t1gd_combined = t1gd_fg_normalized*binary_img_fg+t1gd_bg_normalized*binary_img_brain_except_tumor
        #t1gd_combined = t1gd_fg_normalized*binary_img_fg+t1gd_bg_normalized*binary_img_bg*0
        
        t1gd_expl_final_image = cv2.applyColorMap(np.uint8(255 * t1gd_combined), cv2.COLORMAP_JET)
        final_dst_image_t1gd_exp = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_t1gd_pxlimp.png')
        cv2.imwrite(final_dst_image_t1gd_exp, t1gd_expl_final_image.astype(np.uint8, copy=False))
        
        
        # Generating the importantancy for T2 modality ...... 
        input_slice_t2_4ipt = np.squeeze(input_slice_4modalities[:,:,21:28])
        
         ####>>>>>>>>>>>>>>>>>>>>> APPLY THE SKULL SEGMENTATION MODEL HERE <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<
        b0_mask_t2, mask_t2 = median_otsu(input_slice_t2_4ipt, median_radius=2, numpass=1)
        t2_combined_mask =((mask_t2.sum(axis=2))>0)*1
        #t2_combined_mask = t2_combined_mask.T
        #binary_img_bg = t2_combined_mask
        
        input_slice_t2_4ipt_mean = np.mean(b0_mask_t2, axis=2)
        input_slice_t2_4ipt_mean = (input_slice_t2_4ipt_mean-input_slice_t2_4ipt_mean.min())/(input_slice_t2_4ipt_mean.max()-input_slice_t2_4ipt_mean.min())
        
        cv2.imwrite(final_dst_heatmap_t2_brain, binary_img_bg_brain_stack*heatmap_t2.astype(np.uint8, copy=False))

        ### End process..............
        
        HFPxls_t2 = input_slice_t2_4ipt_mean*binary_img_fg
        HFPxls_t2_total = HFPxls_t2.sum()
        
        HBPxls_t2 = input_slice_t2_4ipt_mean*binary_img_brain_except_tumor
        HBPxls_t2_total = HBPxls_t2.sum()

        
        #t2_fg_normalized = HFPxls_total/HFPxls_t2_total
        #t2_bg_normalized = HBPxls_total/HBPxls_t2_total
        
        t2_fg_normalized = HFPxls_t2_total/HFPxls_total
        t2_bg_normalized = HBPxls_t2_total/HFPxls_total
        
        t2TR.append(t2_fg_normalized)
        t2BR.append(t2_bg_normalized)
        
        t2_combined = t2_fg_normalized*binary_img_fg+t2_bg_normalized*binary_img_brain_except_tumor
        #t2_combined = t2_fg_normalized*binary_img_fg+t2_bg_normalized*binary_img_bg*0
        
        ft2_expl_final_image = cv2.applyColorMap(np.uint8(255 * t2_combined), cv2.COLORMAP_JET)
        final_dst_image_t2_exp = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_t2_pxlimp.png')
        cv2.imwrite(final_dst_image_t2_exp, ft2_expl_final_image.astype(np.uint8, copy=False))
        
        
    
    fBR = np.expand_dims(np.array(fBR),axis = -1)
    fTR = np.expand_dims(np.array(fTR),axis = -1)
    t1BR = np.expand_dims(np.array(t1BR),axis = -1)
    t1TR = np.expand_dims(np.array(t1TR),axis = -1)
    t1gdBR = np.expand_dims(np.array(t1gdBR),axis = -1)
    t1gdTR = np.expand_dims(np.array(t1gdTR),axis = -1)
    t2BR = np.expand_dims(np.array(t2BR),axis = -1)
    t2TR = np.expand_dims(np.array(t2TR),axis = -1)

         
    y_pred_ac = np.array(y_pred_ac)
    
    ## Expand the dimension to save the file....
    case_ids = np.expand_dims(case_ids,axis=-1)
    labels_ac = np.expand_dims(labels_ac,axis=-1)
    y_pred_ac = np.expand_dims(y_pred_ac,axis=-1)
    y_pred_conf = np.expand_dims(y_pred_conf, axis=-1)
    
    name_row = ['Case_IDs','GT','PRED_CLASS','CONT_value','FLAIR_BR','FLAIR_TR','T1_BR','T1_TR','T1GD_BR','T1GD_TR','T2_BR','T2_TR']
    name_row_exp = np.expand_dims(name_row, axis = 0)
    mat_to_save = np.concatenate((case_ids,labels_ac,y_pred_ac,y_pred_conf,fBR,fTR,t1BR,t1TR,t1gdBR,t1gdTR,t2BR,t2TR),axis = 1)
    mat_to_save = np.array(mat_to_save)
    
    #pdb.set_trace()  
    mat_to_save_final = np.concatenate((name_row_exp,mat_to_save),axis = 0)

    #csv_saving_path = join_path(dst_dir_final, unique_ac_label[0]+'_vs_'+unique_ac_label[1]+'_outputs.csv')
    csv_saving_path = join_path(dst_dir_final, file_name+'_model_pred.csv')
    pd.DataFrame(mat_to_save_final).to_csv(csv_saving_path)    
    
    #return mat_to_save


def generate_heatmaps_and_identify_most_important_modality_with_skull_stripping_return_conf_mat(case_ids, labels_ac, y_test, y_hat, original_slices, dl_features, file_name, dst_dir_final):
    
    ## Load the skull stripping model.... first....
    # model_loading_path = model_path+'model.h5'
    # model = keras.models.load_model(model_loading_path)
    # model.summary() 
    
    ## Take input shape and others....
    _,img_h,img_w,_ = original_slices.shape
    num_cases,H_in,W_in,NFmaps = dl_features.shape
    
       
    if len(y_test.shape)>1:
        y_test = np.argmax(y_test, axis=1)
       
    y_pred_conf = np.max(y_hat,axis=1)         
    if len(y_hat.shape)>1:
        y_pred = np.argmax(y_hat, axis=1)
    
    unique_encode = np.unique(y_test)
    unique_ac_label = np.unique(labels_ac)
    
    #idx_zero = np.where(y_test == 0)
    #label_zero_ac = y_ac_test[idx_zero]
    #skip_by = 6
    y_pred_ac = []

    fBR = []
    fTR = []
    t1BR = []
    t1TR = []
    t1gdBR = []
    t1gdTR = []
    t2BR = []
    t2TR = []
    
    for kk in range(num_cases):
        
        idv_label = y_pred[kk]
        
        if (idv_label == unique_encode[0]):
            y_pred_ac.append(unique_ac_label[0])
        else: 
            y_pred_ac.append(unique_ac_label[1])
    
        idv_case_id = case_ids[kk]
        idv_case_label = labels_ac[kk]
        input_slice_4modalities = np.squeeze(original_slices[kk])
        
        input_slice_flair = np.squeeze(input_slice_4modalities[:,:,2:5])
        input_slice_flair = input_slice_flair.astype(np.float64) / input_slice_flair.max() # normalize the data to 0 - 1
        input_slice_flair = 255 * input_slice_flair # Now scale by 255
        input_slice_flair = input_slice_flair.astype(np.uint8)
        
        input_slice_t1 = np.squeeze(input_slice_4modalities[:,:,8:11])
        input_slice_t1 = input_slice_t1.astype(np.float64) / input_slice_t1.max() # normalize the data to 0 - 1
        input_slice_t1 = 255 * input_slice_t1 # Now scale by 255
        input_slice_t1 = input_slice_t1.astype(np.uint8)
        
        input_slice_t1gd = np.squeeze(input_slice_4modalities[:,:,14:17])
        input_slice_t1gd = input_slice_t1gd.astype(np.float64) / input_slice_t1gd.max() # normalize the data to 0 - 1
        input_slice_t1gd = 255 * input_slice_t1gd # Now scale by 255
        input_slice_t1gd = input_slice_t1gd.astype(np.uint8)
        
        input_slice_t2 = np.squeeze(input_slice_4modalities[:,:,20:23])
        input_slice_t2 = input_slice_t2.astype(np.float64) / input_slice_t2.max() # normalize the data to 0 - 1
        input_slice_t2 = 255 * input_slice_t2 # Now scale by 255
        input_slice_t2 = input_slice_t2.astype(np.uint8)

        conv_output = np.squeeze(dl_features[kk])
        
        #H_idv, W_idv, NFmaps_idv = conv_output.shape 
        #average_fm = np.mean(array, axis=0)).
        #rand_samples = random.sample(range(0,NFmaps_idv),how_many_samples)
            # generate heatmap
        #cam = conv_output[:, :, feature_number - 1] 
        
        cam = np.mean(conv_output, axis=2)
        #cam = conv_output
        cam /= np.max(cam)
        cam = cv2.resize(cam, (img_h,img_w))
        heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
        # overlay heatmap on original image

        #pdb.set_trace()
        
        ## Generate the heatmaps and saving the images......
        
        heatmap_flair = cv2.addWeighted(input_slice_flair, alpha, heatmap, 1 - alpha, 0)
        heatmap_t1 = cv2.addWeighted(input_slice_t1, alpha, heatmap, 1 - alpha, 0)
        heatmap_t1gd = cv2.addWeighted(input_slice_t1gd, alpha, heatmap, 1 - alpha, 0)
        heatmap_t2 = cv2.addWeighted(input_slice_t2, alpha, heatmap, 1 - alpha, 0)
                      
        #fam, conv_output_fm, class_probs = self._heatmap_of_feature_helper(image_path, feature_number)
        final_dst_image_flair = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_flair.png')
        final_dst_heatmap_flair = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_flair_hp.png')
        final_dst_heatmap_flair_brain = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_flair_hp_brain.png')

        #cv2.imwrite(final_dst_image_flair, input_slice_flair[:,:,1])
        #pdb.set_trace()
        
        cv2.imwrite(final_dst_image_flair, cv2.normalize(src=input_slice_4modalities[:,:,3], dst=None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U))
        cv2.imwrite(final_dst_heatmap_flair, heatmap_flair.astype(np.uint8, copy=False))
        
        final_dst_image_t1 = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_t1.png')
        final_dst_heatmap_t1 = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_t1_hp.png')
        final_dst_heatmap_t1_brain = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_t1_hp_brain.png')

        cv2.imwrite(final_dst_image_t1, cv2.normalize(src=input_slice_4modalities[:,:,9], dst=None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U))
        cv2.imwrite(final_dst_heatmap_t1, heatmap_t1.astype(np.uint8, copy=False))
        
        final_dst_image_t1gd = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_t1gd.png')
        final_dst_heatmap_t1gd = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_t1gd_hp.png')
        final_dst_heatmap_t1gd_brain = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_t1gd_hp_brain.png')

        cv2.imwrite(final_dst_image_t1gd, cv2.normalize(src=input_slice_4modalities[:,:,15], dst=None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U))
        cv2.imwrite(final_dst_heatmap_t1gd, heatmap_t1gd.astype(np.uint8, copy=False))
        
        final_dst_image_t2 = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_t2.png')
        final_dst_heatmap_t2 = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_t2_hp.png')
        final_dst_heatmap_t2_brain = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_t2_hp_brain.png')

        cv2.imwrite(final_dst_image_t2, cv2.normalize(src=input_slice_4modalities[:,:,21], dst=None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U))
        cv2.imwrite(final_dst_heatmap_t2, heatmap_t2.astype(np.uint8, copy=False))
        
        ## Find the best modality from the heatmaps......   

        # Create the binary image from the HEATMAPS images....
        predicted_conf_images = np.uint8(255 * cam)
        predicted_conf_images_norm = predicted_conf_images/predicted_conf_images.max()
        
        threshold_value = 190
        ret,binary_img = cv2.threshold(predicted_conf_images,threshold_value,255,cv2.THRESH_BINARY)    # Mask for the forground region....(expected the tumor regions)
        binary_img_fg = (binary_img>125)*1
        invert_binary_img = cv2.bitwise_not(binary_img)     ## Mask for backgournd ....   
        binary_img_bg = (invert_binary_img>125)*1
        
        # masking the heatmaps coefficent with binray mask
        HFPxls = predicted_conf_images_norm*binary_img_fg
        HFPxls_total = HFPxls.sum()        
     
        #pdb.set_trace()        
        # Generating the importantancy for flair modality ...... 
        input_slice_flair_4ipt = np.squeeze(input_slice_4modalities[:,:,0:7])
        
        ####>>>>>>>>>>>>>>>>>>>>> APPLY THE SKULL SEGMENTATION MODEL HERE <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<  
        b0_mask_flair, mask_flair = median_otsu(input_slice_flair_4ipt, median_radius=2, numpass=1)
        flair_combined_mask =((mask_flair.sum(axis=2))>0)*1
        #flair_combined_mask = flair_combined_mask.T
        binary_img_bg_brain = fillhole(flair_combined_mask)
        binary_img_bg_brain_stack = np.stack([binary_img_bg_brain,binary_img_bg_brain,binary_img_bg_brain],axis=2)
        binary_img_bg_brain_stack = (binary_img_bg_brain_stack>0)
        
        input_slice_flair_4ipt_mean = np.mean(b0_mask_flair, axis=2)
        input_slice_flair_4ipt_mean = (input_slice_flair_4ipt_mean-input_slice_flair_4ipt_mean.min())/(input_slice_flair_4ipt_mean.max()-input_slice_flair_4ipt_mean.min())
        
        ## Save heatmaps only for the brain region.... 
        
        #pdb.set_trace()
        cv2.imwrite(final_dst_heatmap_flair_brain, binary_img_bg_brain_stack*heatmap_flair.astype(np.uint8, copy=False))

        ## >>>>>>>>>>>>>>>>>>>>>.. END OF BRAIN MASK EXTRACTION <<<<<<<<<<<<<<<<<<<<<<<<<<<
        
        # Generate binary mask except tumor ...
        binary_img_brain_except_tumor= cv2.bitwise_and(binary_img_bg,binary_img_bg_brain)

        # calculate the values for background pixels .......
        HBPxls = predicted_conf_images_norm*binary_img_brain_except_tumor
        HBPxls_total = HBPxls.sum() 
        
        HFPxls_flair = input_slice_flair_4ipt_mean*binary_img_fg
        HFPxls_flair_total = HFPxls_flair.sum()
        HBPxls_flair = input_slice_flair_4ipt_mean*binary_img_brain_except_tumor
        HBPxls_flair_total = HBPxls_flair.sum()

        #flair_fg_normalized = HFPxls_total/HFPxls_flair_total
        #flair_bg_normalized = HBPxls_total/HBPxls_flair_total
        
        flair_fg_normalized = HFPxls_flair_total/HFPxls_total
        flair_bg_normalized = HBPxls_flair_total/HFPxls_total
        
        fTR.append(flair_fg_normalized)
        fBR.append(flair_bg_normalized)

    
        cv2.imwrite(join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_mask_bg.png'), binary_img_bg * 255)
        cv2.imwrite(join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'mask_fg.png'), binary_img_fg * 255)
        cv2.imwrite(join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_mask_bg_brain_except_tumor.png'), binary_img_brain_except_tumor * 255)
        cv2.imwrite(join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_mask_bg_brain.png'), binary_img_bg_brain * 255)
        
        #pdb.set_trace()

        non_tissue_mask = cv2.bitwise_not(binary_img_bg_brain)+256
        cv2.imwrite(join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_mask_non_tissue.png'), non_tissue_mask * 255)

        flair_combined = flair_fg_normalized*binary_img_fg+flair_bg_normalized*binary_img_brain_except_tumor
        #flair_combined = cv2.bitwise_and(flair_combined, binary_img_bg_brain)
        #flair_combined = flair_fg_normalized*binary_img_fg+flair_bg_normalized*binary_img_bg*0

        flair_expl_final_image = cv2.applyColorMap(np.uint8(255 * flair_combined), cv2.COLORMAP_JET)
        final_dst_image_flair_exp = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_flair_pxlimp.png')
        cv2.imwrite(final_dst_image_flair_exp, flair_expl_final_image.astype(np.uint8, copy=False))

        # Generating the importantancy for >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>> T1 modality ...... 
        input_slice_t1_4ipt = np.squeeze(input_slice_4modalities[:,:,7:14])

        ####>>>>>>>>>>>>>>>>>>>>> APPLY THE SKULL SEGMENTATION MODEL HERE <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<  
        b0_mask_t1, mask_t1 = median_otsu(input_slice_t1_4ipt, median_radius=2, numpass=1)
        t1_combined_mask =((mask_t1.sum(axis=2))>0)*1
        #t1_combined_mask = t1_combined_mask.T
        binary_img_bg_brain = fillhole(t1_combined_mask)

        input_slice_t1_4ipt_mean = np.mean(b0_mask_t1, axis=2)
        input_slice_t1_4ipt_mean = (input_slice_t1_4ipt_mean-input_slice_t1_4ipt_mean.min())/(input_slice_t1_4ipt_mean.max()-input_slice_t1_4ipt_mean.min())

        cv2.imwrite(final_dst_heatmap_t1_brain, binary_img_bg_brain_stack*heatmap_t1.astype(np.uint8, copy=False))

        ## >>>>>>>>>>>>>>>>>>>>>.. END OF MASK EXTRACTION <<<<<<<<<<<<<<<<<<<<<<<<<<<
        
        # Generate binary mask except tumor ...
        #binary_img_brain_except_tumor= cv2.bitwise_and(binary_img_bg,binary_img_bg_brain)


        HFPxls_t1 = input_slice_t1_4ipt_mean*binary_img_fg
        HFPxls_t1_total = HFPxls_t1.sum()
        
        HBPxls_t1 = input_slice_t1_4ipt_mean*binary_img_brain_except_tumor
        HBPxls_t1_total = HBPxls_t1.sum()

        
        #t1_fg_normalized = HFPxls_total/HFPxls_t1_total
        #t1_bg_normalized = HBPxls_total/HBPxls_t1_total
        
        t1_fg_normalized = HFPxls_t1_total/HFPxls_total
        t1_bg_normalized = HBPxls_t1_total/HFPxls_total
        
        t1TR.append(t1_fg_normalized)
        t1BR.append(t1_bg_normalized)
        
        t1_combined = t1_fg_normalized*binary_img_fg+t1_bg_normalized*binary_img_brain_except_tumor
        #t1_combined = t1_fg_normalized*binary_img_fg+t1_bg_normalized*binary_img_bg*0

        t1_expl_final_image = cv2.applyColorMap(np.uint8(255 * t1_combined), cv2.COLORMAP_JET)
        final_dst_image_t1_exp = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_t1_pxlimp.png')
        cv2.imwrite(final_dst_image_t1_exp, t1_expl_final_image.astype(np.uint8, copy=False))
        
        # Generating the importantancy for >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>T1gd modality ...... 
        input_slice_t1gd_4ipt = np.squeeze(input_slice_4modalities[:,:,14:21])
        ####>>>>>>>>>>>>>>>>>>>>> APPLY THE SKULL SEGMENTATION MODEL HERE <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<
        b0_mask_t1gd, mask_t1gd = median_otsu(input_slice_t1gd_4ipt, median_radius=2, numpass=1)
        t1gd_combined_mask =((mask_t1gd.sum(axis=2))>0)*1
        #t1gd_combined_mask = t1gd_combined_mask.T
        #binary_img_bg = t1gd_combined_mask
        input_slice_t1gd_4ipt_mean = np.mean(b0_mask_t1gd, axis=2)
        input_slice_t1gd_4ipt_mean = (input_slice_t1gd_4ipt_mean-input_slice_t1gd_4ipt_mean.min())/(input_slice_t1gd_4ipt_mean.max()-input_slice_t1gd_4ipt_mean.min())

        cv2.imwrite(final_dst_heatmap_t1gd_brain, binary_img_bg_brain_stack*heatmap_t1gd.astype(np.uint8, copy=False))

        ### >>>>>>>>>>>>>>>>>>> Process END <<<<<<<<<<<<<<<<<<<<<
        HFPxls_t1gd = input_slice_t1gd_4ipt_mean*binary_img_fg
        HFPxls_t1gd_total = HFPxls_t1gd.sum()
        
        HBPxls_t1gd = input_slice_t1gd_4ipt_mean*binary_img_brain_except_tumor
        HBPxls_t1gd_total = HBPxls_t1gd.sum()

        
        #t1gd_fg_normalized = HFPxls_total/HFPxls_t1gd_total
        #t1gd_bg_normalized = HBPxls_total/HBPxls_t1gd_total
        
        t1gd_fg_normalized = HFPxls_t1gd_total/HBPxls_total
        t1gd_bg_normalized = HBPxls_t1gd_total/HBPxls_total
        
        t1gdTR.append(t1gd_fg_normalized)
        t1gdBR.append(t1gd_bg_normalized)
        
        t1gd_combined = t1gd_fg_normalized*binary_img_fg+t1gd_bg_normalized*binary_img_brain_except_tumor
        #t1gd_combined = t1gd_fg_normalized*binary_img_fg+t1gd_bg_normalized*binary_img_bg*0
        
        t1gd_expl_final_image = cv2.applyColorMap(np.uint8(255 * t1gd_combined), cv2.COLORMAP_JET)
        final_dst_image_t1gd_exp = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_t1gd_pxlimp.png')
        cv2.imwrite(final_dst_image_t1gd_exp, t1gd_expl_final_image.astype(np.uint8, copy=False))
        
        
        # Generating the importantancy for T2 modality ...... 
        input_slice_t2_4ipt = np.squeeze(input_slice_4modalities[:,:,21:28])
        
         ####>>>>>>>>>>>>>>>>>>>>> APPLY THE SKULL SEGMENTATION MODEL HERE <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<
        b0_mask_t2, mask_t2 = median_otsu(input_slice_t2_4ipt, median_radius=2, numpass=1)
        t2_combined_mask =((mask_t2.sum(axis=2))>0)*1
        #t2_combined_mask = t2_combined_mask.T
        #binary_img_bg = t2_combined_mask
        
        input_slice_t2_4ipt_mean = np.mean(b0_mask_t2, axis=2)
        input_slice_t2_4ipt_mean = (input_slice_t2_4ipt_mean-input_slice_t2_4ipt_mean.min())/(input_slice_t2_4ipt_mean.max()-input_slice_t2_4ipt_mean.min())
        
        cv2.imwrite(final_dst_heatmap_t2_brain, binary_img_bg_brain_stack*heatmap_t2.astype(np.uint8, copy=False))

        ### End process..............
        
        HFPxls_t2 = input_slice_t2_4ipt_mean*binary_img_fg
        HFPxls_t2_total = HFPxls_t2.sum()
        
        HBPxls_t2 = input_slice_t2_4ipt_mean*binary_img_brain_except_tumor
        HBPxls_t2_total = HBPxls_t2.sum()

        
        #t2_fg_normalized = HFPxls_total/HFPxls_t2_total
        #t2_bg_normalized = HBPxls_total/HBPxls_t2_total
        
        t2_fg_normalized = HFPxls_t2_total/HFPxls_total
        t2_bg_normalized = HBPxls_t2_total/HFPxls_total
        
        t2TR.append(t2_fg_normalized)
        t2BR.append(t2_bg_normalized)
        
        t2_combined = t2_fg_normalized*binary_img_fg+t2_bg_normalized*binary_img_brain_except_tumor
        #t2_combined = t2_fg_normalized*binary_img_fg+t2_bg_normalized*binary_img_bg*0
        
        ft2_expl_final_image = cv2.applyColorMap(np.uint8(255 * t2_combined), cv2.COLORMAP_JET)
        final_dst_image_t2_exp = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_t2_pxlimp.png')
        cv2.imwrite(final_dst_image_t2_exp, ft2_expl_final_image.astype(np.uint8, copy=False))
        
        
    
    fBR = np.expand_dims(np.array(fBR),axis = -1)
    fTR = np.expand_dims(np.array(fTR),axis = -1)
    t1BR = np.expand_dims(np.array(t1BR),axis = -1)
    t1TR = np.expand_dims(np.array(t1TR),axis = -1)
    t1gdBR = np.expand_dims(np.array(t1gdBR),axis = -1)
    t1gdTR = np.expand_dims(np.array(t1gdTR),axis = -1)
    t2BR = np.expand_dims(np.array(t2BR),axis = -1)
    t2TR = np.expand_dims(np.array(t2TR),axis = -1)

         
    y_pred_ac = np.array(y_pred_ac)
    
    ## Expand the dimension to save the file....
    case_ids = np.expand_dims(case_ids,axis=-1)
    labels_ac = np.expand_dims(labels_ac,axis=-1)
    y_pred_ac = np.expand_dims(y_pred_ac,axis=-1)
    y_pred_conf = np.expand_dims(y_pred_conf, axis=-1)
    
    name_row = ['Case_IDs','GT','PRED_CLASS','CONT_value','FLAIR_BR','FLAIR_TR','T1_BR','T1_TR','T1GD_BR','T1GD_TR','T2_BR','T2_TR',]
    name_row_exp = np.expand_dims(name_row, axis = 0)
    mat_to_save = np.concatenate((case_ids,labels_ac,y_pred_ac,y_pred_conf,fBR,fTR,t1BR,t1TR,t1gdBR,t1gdTR,t2BR,t2TR),axis = 1)
    mat_to_save = np.array(mat_to_save)
    
    #pdb.set_trace()  
    mat_to_save_final = np.concatenate((name_row_exp,mat_to_save),axis = 0)

    #csv_saving_path = join_path(dst_dir_final, unique_ac_label[0]+'_vs_'+unique_ac_label[1]+'_outputs.csv')
    csv_saving_path = join_path(dst_dir_final, file_name+'_model_pred.csv')
    pd.DataFrame(mat_to_save_final).to_csv(csv_saving_path)    
    
    return mat_to_save


def generate_heatmaps_and_identify_most_important_modality_with_skull_stripping_1mtdp(case_ids, labels_ac, y_test, y_hat, original_slices, dl_features, dst_dir_final):
    
    ## Load the skull stripping model.... first....
    # model_loading_path = model_path+'model.h5'
    # model = keras.models.load_model(model_loading_path)
    # model.summary() 
    
    ## Take input shape and others....
    _,img_h,img_w,_ = original_slices.shape
    num_cases,H_in,W_in,NFmaps = dl_features.shape
    
       
    if len(y_test.shape)>1:
        y_test = np.argmax(y_test, axis=1)
       
    y_pred_conf = np.max(y_hat,axis=1)         
    if len(y_hat.shape)>1:
        y_pred = np.argmax(y_hat, axis=1)
    
    unique_encode = np.unique(y_test)
    unique_ac_label = np.unique(labels_ac)
    
    #idx_zero = np.where(y_test == 0)
    #label_zero_ac = y_ac_test[idx_zero]
    #skip_by = 6
    y_pred_ac = []

    fBR = []
    fTR = []
    t1BR = []
    t1TR = []
    t1gdBR = []
    t1gdTR = []
    t2BR = []
    t2TR = []
    
    for kk in range(num_cases):
        
        idv_label = y_pred[kk]
        
        if (idv_label == unique_encode[0]):
            y_pred_ac.append(unique_ac_label[0])
        else: 
            y_pred_ac.append(unique_ac_label[1])
    
        idv_case_id = case_ids[kk]
        idv_case_label = labels_ac[kk]
        input_slice_4modalities = np.squeeze(original_slices[kk])
        
        input_slice_flair = np.squeeze(input_slice_4modalities[:,:,2:5])
        input_slice_flair = input_slice_flair.astype(np.float64) / input_slice_flair.max() # normalize the data to 0 - 1
        input_slice_flair = 255 * input_slice_flair # Now scale by 255
        input_slice_flair = input_slice_flair.astype(np.uint8)
        
        input_slice_t1 = np.squeeze(input_slice_4modalities[:,:,8:11])
        input_slice_t1 = input_slice_t1.astype(np.float64) / input_slice_t1.max() # normalize the data to 0 - 1
        input_slice_t1 = 255 * input_slice_t1 # Now scale by 255
        input_slice_t1 = input_slice_t1.astype(np.uint8)
        
        input_slice_t1gd = np.squeeze(input_slice_4modalities[:,:,14:17])
        input_slice_t1gd = input_slice_t1gd.astype(np.float64) / input_slice_t1gd.max() # normalize the data to 0 - 1
        input_slice_t1gd = 255 * input_slice_t1gd # Now scale by 255
        input_slice_t1gd = input_slice_t1gd.astype(np.uint8)
        
        input_slice_t2 = np.squeeze(input_slice_4modalities[:,:,20:23])
        input_slice_t2 = input_slice_t2.astype(np.float64) / input_slice_t2.max() # normalize the data to 0 - 1
        input_slice_t2 = 255 * input_slice_t2 # Now scale by 255
        input_slice_t2 = input_slice_t2.astype(np.uint8)

        conv_output = np.squeeze(dl_features[kk])
        
        #H_idv, W_idv, NFmaps_idv = conv_output.shape 
        #average_fm = np.mean(array, axis=0)).
        #rand_samples = random.sample(range(0,NFmaps_idv),how_many_samples)
            # generate heatmap
        #cam = conv_output[:, :, feature_number - 1] 
        
        cam = np.mean(conv_output, axis=2)
        #cam = conv_output
        cam /= np.max(cam)
        cam = cv2.resize(cam, (img_h,img_w))
        heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
        # overlay heatmap on original image

        #pdb.set_trace()
        
        ## Generate the heatmaps and saving the images......
        
        heatmap_flair = cv2.addWeighted(input_slice_flair, alpha, heatmap, 1 - alpha, 0)
        heatmap_t1 = cv2.addWeighted(input_slice_t1, alpha, heatmap, 1 - alpha, 0)
        heatmap_t1gd = cv2.addWeighted(input_slice_t1gd, alpha, heatmap, 1 - alpha, 0)
        heatmap_t2 = cv2.addWeighted(input_slice_t2, alpha, heatmap, 1 - alpha, 0)
                      
        #fam, conv_output_fm, class_probs = self._heatmap_of_feature_helper(image_path, feature_number)
        final_dst_image_flair = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_flair.png')
        final_dst_heatmap_flair = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_flair_hp.png')
        final_dst_heatmap_flair_brain = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_flair_hp_brain.png')

        #cv2.imwrite(final_dst_image_flair, input_slice_flair[:,:,1])
        #pdb.set_trace()
        
        cv2.imwrite(final_dst_image_flair, cv2.normalize(src=input_slice_4modalities[:,:,3], dst=None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U))
        cv2.imwrite(final_dst_heatmap_flair, heatmap_flair.astype(np.uint8, copy=False))
        
        final_dst_image_t1 = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_t1.png')
        final_dst_heatmap_t1 = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_t1_hp.png')
        final_dst_heatmap_t1_brain = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_t1_hp_brain.png')

        cv2.imwrite(final_dst_image_t1, cv2.normalize(src=input_slice_4modalities[:,:,9], dst=None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U))
        cv2.imwrite(final_dst_heatmap_t1, heatmap_t1.astype(np.uint8, copy=False))
        
        final_dst_image_t1gd = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_t1gd.png')
        final_dst_heatmap_t1gd = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_t1gd_hp.png')
        final_dst_heatmap_t1gd_brain = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_t1gd_hp_brain.png')

        cv2.imwrite(final_dst_image_t1gd, cv2.normalize(src=input_slice_4modalities[:,:,15], dst=None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U))
        cv2.imwrite(final_dst_heatmap_t1gd, heatmap_t1gd.astype(np.uint8, copy=False))
        
        final_dst_image_t2 = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_t2.png')
        final_dst_heatmap_t2 = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_t2_hp.png')
        final_dst_heatmap_t2_brain = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_t2_hp_brain.png')

        cv2.imwrite(final_dst_image_t2, cv2.normalize(src=input_slice_4modalities[:,:,21], dst=None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U))
        cv2.imwrite(final_dst_heatmap_t2, heatmap_t2.astype(np.uint8, copy=False))
        
        ## Find the best modality from the heatmaps......   

        # Create the binary image from the HEATMAPS images....
        predicted_conf_images = np.uint8(255 * cam)
        predicted_conf_images_norm = predicted_conf_images/predicted_conf_images.max()
        
        threshold_value = 120
        ret,binary_img = cv2.threshold(predicted_conf_images,threshold_value,255,cv2.THRESH_BINARY)    # Mask for the forground region....(expected the tumor regions)
        binary_img_fg = (binary_img>125)*1
        invert_binary_img = cv2.bitwise_not(binary_img)     ## Mask for backgournd ....   
        binary_img_bg = (invert_binary_img>125)*1
        
        # masking the heatmaps coefficent with binray mask
        HFPxls = predicted_conf_images_norm*binary_img_fg
        HFPxls_total = HFPxls.sum()        
     
        #pdb.set_trace()        
        # Generating the importantancy for flair modality ...... 
        input_slice_flair_4ipt = np.squeeze(input_slice_4modalities[:,:,0:7])
        
        ####>>>>>>>>>>>>>>>>>>>>> APPLY THE SKULL SEGMENTATION MODEL HERE <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<  
        b0_mask_flair, mask_flair = median_otsu(input_slice_flair_4ipt, median_radius=2, numpass=1)
        flair_combined_mask =((mask_flair.sum(axis=2))>0)*1
        #flair_combined_mask = flair_combined_mask.T
        binary_img_bg_brain = fillhole(flair_combined_mask)
        binary_img_bg_brain_stack = np.stack([binary_img_bg_brain,binary_img_bg_brain,binary_img_bg_brain],axis=2)
        binary_img_bg_brain_stack = (binary_img_bg_brain_stack>0)
        
        input_slice_flair_4ipt_mean = np.mean(b0_mask_flair, axis=2)
        input_slice_flair_4ipt_mean = (input_slice_flair_4ipt_mean-input_slice_flair_4ipt_mean.min())/(input_slice_flair_4ipt_mean.max()-input_slice_flair_4ipt_mean.min())
        
        ## Save heatmaps only for the brain region.... 
        
        #pdb.set_trace()
        cv2.imwrite(final_dst_heatmap_flair_brain, binary_img_bg_brain_stack*heatmap_flair.astype(np.uint8, copy=False))

        ## >>>>>>>>>>>>>>>>>>>>>.. END OF BRAIN MASK EXTRACTION <<<<<<<<<<<<<<<<<<<<<<<<<<<
        
        # Generate binary mask except tumor ...
        binary_img_brain_except_tumor= cv2.bitwise_and(binary_img_bg,binary_img_bg_brain)

        # calculate the values for background pixels .......
        HBPxls = predicted_conf_images_norm*binary_img_brain_except_tumor
        HBPxls_total = HBPxls.sum() 
        
        HFPxls_flair = input_slice_flair_4ipt_mean*binary_img_fg
        HFPxls_flair_total = HFPxls_flair.sum()
        HBPxls_flair = input_slice_flair_4ipt_mean*binary_img_brain_except_tumor
        HBPxls_flair_total = HBPxls_flair.sum()

        flair_fg_normalized = 1-HFPxls_total/HFPxls_flair_total
        flair_bg_normalized = 1-HBPxls_total/HBPxls_flair_total
        
        #flair_fg_normalized = HFPxls_flair_total/HFPxls_total
        #flair_bg_normalized = HBPxls_flair_total/HFPxls_total
        
        fTR.append(flair_fg_normalized)
        fBR.append(flair_bg_normalized)

    
        cv2.imwrite(join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_mask_bg.png'), binary_img_bg * 255)
        cv2.imwrite(join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'mask_fg.png'), binary_img_fg * 255)
        cv2.imwrite(join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_mask_bg_brain_except_tumor.png'), binary_img_brain_except_tumor * 255)
        cv2.imwrite(join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_mask_bg_brain.png'), binary_img_bg_brain * 255)
        
        #pdb.set_trace()

        non_tissue_mask = cv2.bitwise_not(binary_img_bg_brain)+256
        cv2.imwrite(join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_mask_non_tissue.png'), non_tissue_mask * 255)

        flair_combined = flair_fg_normalized*binary_img_fg+flair_bg_normalized*binary_img_brain_except_tumor
        #flair_combined = cv2.bitwise_and(flair_combined, binary_img_bg_brain)
        #flair_combined = flair_fg_normalized*binary_img_fg+flair_bg_normalized*binary_img_bg*0

        flair_expl_final_image = cv2.applyColorMap(np.uint8(255 * flair_combined), cv2.COLORMAP_JET)
        final_dst_image_flair_exp = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_flair_pxlimp.png')
        cv2.imwrite(final_dst_image_flair_exp, flair_expl_final_image.astype(np.uint8, copy=False))

        # Generating the importantancy for >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>> T1 modality ...... 
        input_slice_t1_4ipt = np.squeeze(input_slice_4modalities[:,:,7:14])

        ####>>>>>>>>>>>>>>>>>>>>> APPLY THE SKULL SEGMENTATION MODEL HERE <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<  
        b0_mask_t1, mask_t1 = median_otsu(input_slice_t1_4ipt, median_radius=2, numpass=1)
        t1_combined_mask =((mask_t1.sum(axis=2))>0)*1
        #t1_combined_mask = t1_combined_mask.T
        binary_img_bg_brain = fillhole(t1_combined_mask)

        input_slice_t1_4ipt_mean = np.mean(b0_mask_t1, axis=2)
        input_slice_t1_4ipt_mean = (input_slice_t1_4ipt_mean-input_slice_t1_4ipt_mean.min())/(input_slice_t1_4ipt_mean.max()-input_slice_t1_4ipt_mean.min())

        cv2.imwrite(final_dst_heatmap_t1_brain, binary_img_bg_brain_stack*heatmap_t1.astype(np.uint8, copy=False))

        ## >>>>>>>>>>>>>>>>>>>>>.. END OF MASK EXTRACTION <<<<<<<<<<<<<<<<<<<<<<<<<<<
        
        # Generate binary mask except tumor ...
        #binary_img_brain_except_tumor= cv2.bitwise_and(binary_img_bg,binary_img_bg_brain)


        HFPxls_t1 = input_slice_t1_4ipt_mean*binary_img_fg
        HFPxls_t1_total = HFPxls_t1.sum()
        
        HBPxls_t1 = input_slice_t1_4ipt_mean*binary_img_brain_except_tumor
        HBPxls_t1_total = HBPxls_t1.sum()

        
        t1_fg_normalized = 1-HFPxls_total/HFPxls_t1_total
        t1_bg_normalized = 1-HBPxls_total/HBPxls_t1_total
        
        #t1_fg_normalized = HFPxls_t1_total/HFPxls_total
        #t1_bg_normalized = HBPxls_t1_total/HFPxls_total
        
        t1TR.append(t1_fg_normalized)
        t1BR.append(t1_bg_normalized)
        
        t1_combined = t1_fg_normalized*binary_img_fg+t1_bg_normalized*binary_img_brain_except_tumor
        #t1_combined = t1_fg_normalized*binary_img_fg+t1_bg_normalized*binary_img_bg*0

        t1_expl_final_image = cv2.applyColorMap(np.uint8(255 * t1_combined), cv2.COLORMAP_JET)
        final_dst_image_t1_exp = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_t1_pxlimp.png')
        cv2.imwrite(final_dst_image_t1_exp, t1_expl_final_image.astype(np.uint8, copy=False))
        
        # Generating the importantancy for >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>T1gd modality ...... 
        input_slice_t1gd_4ipt = np.squeeze(input_slice_4modalities[:,:,14:21])
        ####>>>>>>>>>>>>>>>>>>>>> APPLY THE SKULL SEGMENTATION MODEL HERE <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<
        b0_mask_t1gd, mask_t1gd = median_otsu(input_slice_t1gd_4ipt, median_radius=2, numpass=1)
        t1gd_combined_mask =((mask_t1gd.sum(axis=2))>0)*1
        #t1gd_combined_mask = t1gd_combined_mask.T
        #binary_img_bg = t1gd_combined_mask
        input_slice_t1gd_4ipt_mean = np.mean(b0_mask_t1gd, axis=2)
        input_slice_t1gd_4ipt_mean = (input_slice_t1gd_4ipt_mean-input_slice_t1gd_4ipt_mean.min())/(input_slice_t1gd_4ipt_mean.max()-input_slice_t1gd_4ipt_mean.min())

        cv2.imwrite(final_dst_heatmap_t1gd_brain, binary_img_bg_brain_stack*heatmap_t1gd.astype(np.uint8, copy=False))

        ### >>>>>>>>>>>>>>>>>>> Process END <<<<<<<<<<<<<<<<<<<<<
        HFPxls_t1gd = input_slice_t1gd_4ipt_mean*binary_img_fg
        HFPxls_t1gd_total = HFPxls_t1gd.sum()
        
        HBPxls_t1gd = input_slice_t1gd_4ipt_mean*binary_img_brain_except_tumor
        HBPxls_t1gd_total = HBPxls_t1gd.sum()

        
        t1gd_fg_normalized = 1-HFPxls_total/HFPxls_t1gd_total
        t1gd_bg_normalized = 1-HBPxls_total/HBPxls_t1gd_total
        
        #t1gd_fg_normalized = HFPxls_t1gd_total/HBPxls_total
        #t1gd_bg_normalized = HBPxls_t1gd_total/HBPxls_total
        
        t1gdTR.append(t1gd_fg_normalized)
        t1gdBR.append(t1gd_bg_normalized)
        
        t1gd_combined = t1gd_fg_normalized*binary_img_fg+t1gd_bg_normalized*binary_img_brain_except_tumor
        #t1gd_combined = t1gd_fg_normalized*binary_img_fg+t1gd_bg_normalized*binary_img_bg*0
        
        t1gd_expl_final_image = cv2.applyColorMap(np.uint8(255 * t1gd_combined), cv2.COLORMAP_JET)
        final_dst_image_t1gd_exp = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_t1gd_pxlimp.png')
        cv2.imwrite(final_dst_image_t1gd_exp, t1gd_expl_final_image.astype(np.uint8, copy=False))
        
        
        # Generating the importantancy for T2 modality ...... 
        input_slice_t2_4ipt = np.squeeze(input_slice_4modalities[:,:,21:28])
        
         ####>>>>>>>>>>>>>>>>>>>>> APPLY THE SKULL SEGMENTATION MODEL HERE <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<
        b0_mask_t2, mask_t2 = median_otsu(input_slice_t2_4ipt, median_radius=2, numpass=1)
        t2_combined_mask =((mask_t2.sum(axis=2))>0)*1
        #t2_combined_mask = t2_combined_mask.T
        #binary_img_bg = t2_combined_mask
        
        input_slice_t2_4ipt_mean = np.mean(b0_mask_t2, axis=2)
        input_slice_t2_4ipt_mean = (input_slice_t2_4ipt_mean-input_slice_t2_4ipt_mean.min())/(input_slice_t2_4ipt_mean.max()-input_slice_t2_4ipt_mean.min())
        
        cv2.imwrite(final_dst_heatmap_t2_brain, binary_img_bg_brain_stack*heatmap_t2.astype(np.uint8, copy=False))

        ### End process..............
        
        HFPxls_t2 = input_slice_t2_4ipt_mean*binary_img_fg
        HFPxls_t2_total = HFPxls_t2.sum()
        
        HBPxls_t2 = input_slice_t2_4ipt_mean*binary_img_brain_except_tumor
        HBPxls_t2_total = HBPxls_t2.sum()

        
        t2_fg_normalized = 1-HFPxls_total/HFPxls_t2_total
        t2_bg_normalized = 1-HBPxls_total/HBPxls_t2_total
        
        #t2_fg_normalized = HFPxls_t2_total/HFPxls_total
        #t2_bg_normalized = HBPxls_t2_total/HFPxls_total
        
        t2TR.append(t2_fg_normalized)
        t2BR.append(t2_bg_normalized)
        
        t2_combined = t2_fg_normalized*binary_img_fg+t2_bg_normalized*binary_img_brain_except_tumor
        #t2_combined = t2_fg_normalized*binary_img_fg+t2_bg_normalized*binary_img_bg*0
        
        ft2_expl_final_image = cv2.applyColorMap(np.uint8(255 * t2_combined), cv2.COLORMAP_JET)
        final_dst_image_t2_exp = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_t2_pxlimp.png')
        cv2.imwrite(final_dst_image_t2_exp, ft2_expl_final_image.astype(np.uint8, copy=False))
        
        
    
    fBR = np.expand_dims(np.array(fBR),axis = -1)
    fTR = np.expand_dims(np.array(fTR),axis = -1)
    t1BR = np.expand_dims(np.array(t1BR),axis = -1)
    t1TR = np.expand_dims(np.array(t1TR),axis = -1)
    t1gdBR = np.expand_dims(np.array(t1gdBR),axis = -1)
    t1gdTR = np.expand_dims(np.array(t1gdTR),axis = -1)
    t2BR = np.expand_dims(np.array(t2BR),axis = -1)
    t2TR = np.expand_dims(np.array(t2TR),axis = -1)

         
    y_pred_ac = np.array(y_pred_ac)
    
    ## Expand the dimension to save the file....
    case_ids = np.expand_dims(case_ids,axis=-1)
    labels_ac = np.expand_dims(labels_ac,axis=-1)
    y_pred_ac = np.expand_dims(y_pred_ac,axis=-1)
    y_pred_conf = np.expand_dims(y_pred_conf, axis=-1)
    
    name_row = ['Case_IDs','GT','PRED_CLASS','CONT_value','FLAIR_BR','FLAIR_TR','T1_BR','T1_TR','T1GD_BR','T1GD_TR','T2_BR','T2_TR',]
    name_row_exp = np.expand_dims(name_row, axis = 0)
    mat_to_save = np.concatenate((case_ids,labels_ac,y_pred_ac,y_pred_conf,fBR,fTR,t1BR,t1TR,t1gdBR,t1gdTR,t2BR,t2TR),axis = 1)
    mat_to_save = np.array(mat_to_save)
    
    #pdb.set_trace()  
    mat_to_save_final = np.concatenate((name_row_exp,mat_to_save),axis = 0)

    #csv_saving_path = join_path(dst_dir_final, unique_ac_label[0]+'_vs_'+unique_ac_label[1]+'_outputs.csv')
    csv_saving_path = join_path(dst_dir_final, 'model_predictions.csv')
    pd.DataFrame(mat_to_save_final).to_csv(csv_saving_path)    
    

def generate_heatmaps_for_single_modality_from_DFL(case_ids, labels_ac, y_test, y_hat, original_slices, dl_features, dst_dir_final):
    
    _,img_h,img_w,_ = original_slices.shape
    num_cases,H_in,W_in,NFmaps = dl_features.shape
    
       
    if len(y_test.shape)>1:
        y_test = np.argmax(y_test, axis=1)
       
    y_pred_conf = np.max(y_hat,axis=1)         
    if len(y_hat.shape)>1:
        y_pred = np.argmax(y_hat, axis=1)
    
    unique_encode = np.unique(y_test)
    unique_ac_label = np.unique(labels_ac)
    
    #idx_zero = np.where(y_test == 0)
    #label_zero_ac = y_ac_test[idx_zero]
    #skip_by = 6
    y_pred_ac = []

    
    for kk in range(num_cases):
        
        idv_label = y_pred[kk]
        
        if (idv_label == unique_encode[0]):
            y_pred_ac.append(unique_ac_label[0])
        else: 
            y_pred_ac.append(unique_ac_label[1])
    
        idv_case_id = case_ids[kk]
        idv_case_label = labels_ac[kk]
        input_slice_4modalities = np.squeeze(original_slices[kk])
        
        # input_slice_flair = np.squeeze(input_slice_4modalities[:,:,2:5])
        # input_slice_flair = input_slice_flair.astype(np.float64) / input_slice_flair.max() # normalize the data to 0 - 1
        # input_slice_flair = 255 * input_slice_flair # Now scale by 255
        # input_slice_flair = input_slice_flair.astype(np.uint8)
        
        # input_slice_t1 = np.squeeze(input_slice_4modalities[:,:,8:11])
        # input_slice_t1 = input_slice_t1.astype(np.float64) / input_slice_t1.max() # normalize the data to 0 - 1
        # input_slice_t1 = 255 * input_slice_t1 # Now scale by 255
        # input_slice_t1 = input_slice_t1.astype(np.uint8)
        
        # input_slice_t1gd = np.squeeze(input_slice_4modalities[:,:,14:17])
        # input_slice_t1gd = input_slice_t1gd.astype(np.float64) / input_slice_t1gd.max() # normalize the data to 0 - 1
        # input_slice_t1gd = 255 * input_slice_t1gd # Now scale by 255
        # input_slice_t1gd = input_slice_t1gd.astype(np.uint8)
        
        input_slice_t2 = np.squeeze(input_slice_4modalities[:,:,2:5])
        input_slice_t2 = input_slice_t2.astype(np.float64) / input_slice_t2.max() # normalize the data to 0 - 1
        input_slice_t2 = 255 * input_slice_t2 # Now scale by 255
        input_slice_t2 = input_slice_t2.astype(np.uint8)

        conv_output = np.squeeze(dl_features[kk])
        
        #H_idv, W_idv, NFmaps_idv = conv_output.shape 
        #average_fm = np.mean(array, axis=0)).
        #rand_samples = random.sample(range(0,NFmaps_idv),how_many_samples)
            # generate heatmap
        #cam = conv_output[:, :, feature_number - 1] 
        
        cam = np.mean(conv_output, axis=2)
        #cam = conv_output
        cam /= np.max(cam)
        cam = cv2.resize(cam, (img_h,img_w))
        heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
        # overlay heatmap on original image

        #pdb.set_trace()
        
       # heatmap_flair = cv2.addWeighted(input_slice_flair, alpha, heatmap, 1 - alpha, 0)
       # heatmap_t1 = cv2.addWeighted(input_slice_t1, alpha, heatmap, 1 - alpha, 0)
        #heatmap_t1gd = cv2.addWeighted(input_slice_t1gd, alpha, heatmap, 1 - alpha, 0)
        heatmap_t2 = cv2.addWeighted(input_slice_t2, alpha, heatmap, 1 - alpha, 0)
                      
       #  #fam, conv_output_fm, class_probs = self._heatmap_of_feature_helper(image_path, feature_number)
       #  final_dst_image_flair = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_flair.png')
       #  final_dst_heatmap_flair = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_flair_hp.png')
       #  #cv2.imwrite(final_dst_image_flair, input_slice_flair[:,:,1])
       #  #pdb.set_trace()
        
       #  cv2.imwrite(final_dst_image_flair, cv2.normalize(src=input_slice_4modalities[:,:,3], dst=None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U))

       # # cv2.imwrite(final_dst_heatmap_flair, heatmap_flair.astype(np.uint8, copy=False))
        
       #  final_dst_image_t1 = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_t1.png')
       #  final_dst_heatmap_t1 = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_t1_hp.png')
       #  cv2.imwrite(final_dst_image_t1, cv2.normalize(src=input_slice_4modalities[:,:,9], dst=None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U))
       #  #cv2.imwrite(final_dst_heatmap_t1, heatmap_t1.astype(np.uint8, copy=False))
        
       #  final_dst_image_t1gd = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_t1gd.png')
       #  final_dst_heatmap_t1gd = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_t1gd_hp.png')
       #  cv2.imwrite(final_dst_image_t1gd, cv2.normalize(src=input_slice_4modalities[:,:,15], dst=None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U))
       #  #cv2.imwrite(final_dst_heatmap_t1gd, heatmap_t1gd.astype(np.uint8, copy=False))
        
        final_dst_image_t2 = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_t2.png')
        final_dst_heatmap_t2 = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_t2_hp.png')
        cv2.imwrite(final_dst_image_t2, cv2.normalize(src=input_slice_4modalities[:,:,3], dst=None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U))
        cv2.imwrite(final_dst_heatmap_t2, heatmap_t2.astype(np.uint8, copy=False))
        
                            
             
    y_pred_ac = np.array(y_pred_ac)
    
    ## Expand the dimension to save the file....
    case_ids = np.expand_dims(case_ids,axis=-1)
    labels_ac = np.expand_dims(labels_ac,axis=-1)
    y_pred_ac = np.expand_dims(y_pred_ac,axis=-1)
    y_pred_conf = np.expand_dims(y_pred_conf, axis=-1)
    
    name_row = ['Case_IDs','GT','PRED_CLASS','CONT_value']
    name_row_exp = np.expand_dims(name_row, axis = 0)
    mat_to_save = np.concatenate((case_ids,labels_ac,y_pred_ac,y_pred_conf),axis = 1)
    mat_to_save = np.array(mat_to_save)
    
    #pdb.set_trace()  
    mat_to_save_final = np.concatenate((name_row_exp,mat_to_save),axis = 0)

    #csv_saving_path = join_path(dst_dir_final, unique_ac_label[0]+'_vs_'+unique_ac_label[1]+'_outputs.csv')
    csv_saving_path = join_path(dst_dir_final, 'model_predictions.csv')

    pd.DataFrame(mat_to_save_final).to_csv(csv_saving_path)
    
    
def generate_heatmaps_and_identify_most_important_T2_modality_with_skull_stripping_return_conf_mat(case_ids, labels_ac, y_test, y_hat, original_slices, dl_features, file_name, dst_dir_final):
    
    ## Load the skull stripping model.... first....
    # model_loading_path = model_path+'model.h5'
    # model = keras.models.load_model(model_loading_path)
    # model.summary() 
    
    ## Take input shape and others....
    _,img_h,img_w,_ = original_slices.shape
    num_cases,H_in,W_in,NFmaps = dl_features.shape
    
       
    if len(y_test.shape)>1:
        y_test = np.argmax(y_test, axis=1)
       
    y_pred_conf = np.max(y_hat,axis=1)         
    if len(y_hat.shape)>1:
        y_pred = np.argmax(y_hat, axis=1)
    
    unique_encode = np.unique(y_test)
    unique_ac_label = np.unique(labels_ac)
    
    #idx_zero = np.where(y_test == 0)
    #label_zero_ac = y_ac_test[idx_zero]
    #skip_by = 6
    y_pred_ac = []

    # fBR = []
    # fTR = []
    # t1BR = []
    # t1TR = []
    # t1gdBR = []
    # t1gdTR = []
    t2BR = []
    t2TR = []
    
    for kk in range(num_cases):
        
        idv_label = y_pred[kk]
        
        if (idv_label == unique_encode[0]):
            y_pred_ac.append(unique_ac_label[0])
        else: 
            y_pred_ac.append(unique_ac_label[1])
    
        idv_case_id = case_ids[kk]
        idv_case_label = labels_ac[kk]
        input_slice_T2modality = np.squeeze(original_slices[kk])
        

        
        input_slice_t2 = np.squeeze(input_slice_T2modality[:,:,2:5])
        input_slice_t2 = input_slice_t2.astype(np.float64) / input_slice_t2.max() # normalize the data to 0 - 1
        input_slice_t2 = 255 * input_slice_t2 # Now scale by 255
        input_slice_t2 = input_slice_t2.astype(np.uint8)

        conv_output = np.squeeze(dl_features[kk])
        
        #H_idv, W_idv, NFmaps_idv = conv_output.shape 
        #average_fm = np.mean(array, axis=0)).
        #rand_samples = random.sample(range(0,NFmaps_idv),how_many_samples)
            # generate heatmap
        #cam = conv_output[:, :, feature_number - 1] 
        
        cam = np.mean(conv_output, axis=2)
        #cam = conv_output
        cam /= np.max(cam)
        cam = cv2.resize(cam, (img_h,img_w))
        heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
        # overlay heatmap on original image

        #pdb.set_trace()
        
        ## Generate the heatmaps and saving the images......
        
        # heatmap_flair = cv2.addWeighted(input_slice_flair, alpha, heatmap, 1 - alpha, 0)
        # heatmap_t1 = cv2.addWeighted(input_slice_t1, alpha, heatmap, 1 - alpha, 0)
        # heatmap_t1gd = cv2.addWeighted(input_slice_t1gd, alpha, heatmap, 1 - alpha, 0)
        heatmap_t2 = cv2.addWeighted(input_slice_t2, alpha, heatmap, 1 - alpha, 0)
                      
        #fam, conv_output_fm, class_probs = self._heatmap_of_feature_helper(image_path, feature_number)
        # final_dst_image_flair = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_flair.png')
        # final_dst_heatmap_flair = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_flair_hp.png')
        # final_dst_heatmap_flair_brain = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_flair_hp_brain.png')

        #cv2.imwrite(final_dst_image_flair, input_slice_flair[:,:,1])
        #pdb.set_trace()
        
        # cv2.imwrite(final_dst_image_flair, cv2.normalize(src=input_slice_4modalities[:,:,3], dst=None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U))
        # cv2.imwrite(final_dst_heatmap_flair, heatmap_flair.astype(np.uint8, copy=False))
        
        # final_dst_image_t1 = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_t1.png')
        # final_dst_heatmap_t1 = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_t1_hp.png')
        # final_dst_heatmap_t1_brain = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_t1_hp_brain.png')

        # cv2.imwrite(final_dst_image_t1, cv2.normalize(src=input_slice_4modalities[:,:,9], dst=None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U))
        # cv2.imwrite(final_dst_heatmap_t1, heatmap_t1.astype(np.uint8, copy=False))
        
        # final_dst_image_t1gd = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_t1gd.png')
        # final_dst_heatmap_t1gd = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_t1gd_hp.png')
        # final_dst_heatmap_t1gd_brain = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_t1gd_hp_brain.png')

        # cv2.imwrite(final_dst_image_t1gd, cv2.normalize(src=input_slice_4modalities[:,:,15], dst=None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U))
        # cv2.imwrite(final_dst_heatmap_t1gd, heatmap_t1gd.astype(np.uint8, copy=False))
        
        final_dst_image_t2 = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_t2.png')
        final_dst_heatmap_t2 = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_t2_hp.png')
        final_dst_heatmap_t2_brain = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_t2_hp_brain.png')

        cv2.imwrite(final_dst_image_t2, cv2.normalize(src=input_slice_T2modality[:,:,3], dst=None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U))
        cv2.imwrite(final_dst_heatmap_t2, heatmap_t2.astype(np.uint8, copy=False))
        
        ## Find the best modality from the heatmaps......   

        # Create the binary image from the HEATMAPS images....
        predicted_conf_images = np.uint8(255 * cam)
        predicted_conf_images_norm = predicted_conf_images/predicted_conf_images.max()
        
        threshold_value = 190
        ret,binary_img = cv2.threshold(predicted_conf_images,threshold_value,255,cv2.THRESH_BINARY)    # Mask for the forground region....(expected the tumor regions)
        binary_img_fg = (binary_img>125)*1
        invert_binary_img = cv2.bitwise_not(binary_img)     ## Mask for backgournd ....   
        binary_img_bg = (invert_binary_img>125)*1
        
        # masking the heatmaps coefficent with binray mask
        HFPxls = predicted_conf_images_norm*binary_img_fg
        HFPxls_total = HFPxls.sum()        
     
        #pdb.set_trace()        
        # Generating the importantancy for flair modality ...... 
        input_slice_t2_all_4ipt = np.squeeze(input_slice_T2modality[:,:,0:7])
        
        ####>>>>>>>>>>>>>>>>>>>>> APPLY THE SKULL SEGMENTATION MODEL HERE <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<  
        b0_mask_flair, mask_flair = median_otsu(input_slice_t2_all_4ipt, median_radius=2, numpass=1)
        flair_combined_mask =((mask_flair.sum(axis=2))>0)*1
        #flair_combined_mask = flair_combined_mask.T
        binary_img_bg_brain = fillhole(flair_combined_mask)
        binary_img_bg_brain_stack = np.stack([binary_img_bg_brain,binary_img_bg_brain,binary_img_bg_brain],axis=2)
        binary_img_bg_brain_stack = (binary_img_bg_brain_stack>0)
        
        input_slice_flair_4ipt_mean = np.mean(b0_mask_flair, axis=2)
        input_slice_flair_4ipt_mean = (input_slice_flair_4ipt_mean-input_slice_flair_4ipt_mean.min())/(input_slice_flair_4ipt_mean.max()-input_slice_flair_4ipt_mean.min())
        
        ## Save heatmaps only for the brain region.... 
        
        #pdb.set_trace()
        #cv2.imwrite(final_dst_heatmap_flair_brain, binary_img_bg_brain_stack*heatmap_flair.astype(np.uint8, copy=False))

        ## >>>>>>>>>>>>>>>>>>>>>.. END OF BRAIN MASK EXTRACTION <<<<<<<<<<<<<<<<<<<<<<<<<<<
        
        # Generate binary mask except tumor ...
        binary_img_brain_except_tumor= cv2.bitwise_and(binary_img_bg,binary_img_bg_brain)

        # calculate the values for background pixels .......
        HBPxls = predicted_conf_images_norm*binary_img_brain_except_tumor
        HBPxls_total = HBPxls.sum() 
        
        HFPxls_flair = input_slice_flair_4ipt_mean*binary_img_fg
        HFPxls_flair_total = HFPxls_flair.sum()
        HBPxls_flair = input_slice_flair_4ipt_mean*binary_img_brain_except_tumor
        HBPxls_flair_total = HBPxls_flair.sum()

        #flair_fg_normalized = HFPxls_total/HFPxls_flair_total
        #flair_bg_normalized = HBPxls_total/HBPxls_flair_total
        
        # flair_fg_normalized = HFPxls_flair_total/HFPxls_total
        # flair_bg_normalized = HBPxls_flair_total/HFPxls_total
        
        # fTR.append(flair_fg_normalized)
        # fBR.append(flair_bg_normalized)

    
        # cv2.imwrite(join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_mask_bg.png'), binary_img_bg * 255)
        # cv2.imwrite(join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'mask_fg.png'), binary_img_fg * 255)
        # cv2.imwrite(join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_mask_bg_brain_except_tumor.png'), binary_img_brain_except_tumor * 255)
        # cv2.imwrite(join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_mask_bg_brain.png'), binary_img_bg_brain * 255)
        
        #pdb.set_trace()

        non_tissue_mask = cv2.bitwise_not(binary_img_bg_brain)+256
        cv2.imwrite(join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_mask_non_tissue.png'), non_tissue_mask * 255)

        #flair_combined = flair_fg_normalized*binary_img_fg+flair_bg_normalized*binary_img_brain_except_tumor
        #flair_combined = cv2.bitwise_and(flair_combined, binary_img_bg_brain)
        #flair_combined = flair_fg_normalized*binary_img_fg+flair_bg_normalized*binary_img_bg*0

        #flair_expl_final_image = cv2.applyColorMap(np.uint8(255 * flair_combined), cv2.COLORMAP_JET)
        #final_dst_image_flair_exp = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_flair_pxlimp.png')
        #cv2.imwrite(final_dst_image_flair_exp, flair_expl_final_image.astype(np.uint8, copy=False))

        # # Generating the importantancy for >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>> T1 modality ...... 
        # input_slice_t1_4ipt = np.squeeze(input_slice_4modalities[:,:,7:14])

        # ####>>>>>>>>>>>>>>>>>>>>> APPLY THE SKULL SEGMENTATION MODEL HERE <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<  
        # b0_mask_t1, mask_t1 = median_otsu(input_slice_t1_4ipt, median_radius=2, numpass=1)
        # t1_combined_mask =((mask_t1.sum(axis=2))>0)*1
        # #t1_combined_mask = t1_combined_mask.T
        # binary_img_bg_brain = fillhole(t1_combined_mask)

        # input_slice_t1_4ipt_mean = np.mean(b0_mask_t1, axis=2)
        # input_slice_t1_4ipt_mean = (input_slice_t1_4ipt_mean-input_slice_t1_4ipt_mean.min())/(input_slice_t1_4ipt_mean.max()-input_slice_t1_4ipt_mean.min())

        # cv2.imwrite(final_dst_heatmap_t1_brain, binary_img_bg_brain_stack*heatmap_t1.astype(np.uint8, copy=False))

        # ## >>>>>>>>>>>>>>>>>>>>>.. END OF MASK EXTRACTION <<<<<<<<<<<<<<<<<<<<<<<<<<<
        
        # # Generate binary mask except tumor ...
        # #binary_img_brain_except_tumor= cv2.bitwise_and(binary_img_bg,binary_img_bg_brain)


        # HFPxls_t1 = input_slice_t1_4ipt_mean*binary_img_fg
        # HFPxls_t1_total = HFPxls_t1.sum()
        
        # HBPxls_t1 = input_slice_t1_4ipt_mean*binary_img_brain_except_tumor
        # HBPxls_t1_total = HBPxls_t1.sum()

        
        # #t1_fg_normalized = HFPxls_total/HFPxls_t1_total
        # #t1_bg_normalized = HBPxls_total/HBPxls_t1_total
        
        # t1_fg_normalized = HFPxls_t1_total/HFPxls_total
        # t1_bg_normalized = HBPxls_t1_total/HFPxls_total
        
        # t1TR.append(t1_fg_normalized)
        # t1BR.append(t1_bg_normalized)
        
        # t1_combined = t1_fg_normalized*binary_img_fg+t1_bg_normalized*binary_img_brain_except_tumor
        # #t1_combined = t1_fg_normalized*binary_img_fg+t1_bg_normalized*binary_img_bg*0

        # t1_expl_final_image = cv2.applyColorMap(np.uint8(255 * t1_combined), cv2.COLORMAP_JET)
        # final_dst_image_t1_exp = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_t1_pxlimp.png')
        # cv2.imwrite(final_dst_image_t1_exp, t1_expl_final_image.astype(np.uint8, copy=False))
        
        # # Generating the importantancy for >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>T1gd modality ...... 
        # input_slice_t1gd_4ipt = np.squeeze(input_slice_4modalities[:,:,14:21])
        # ####>>>>>>>>>>>>>>>>>>>>> APPLY THE SKULL SEGMENTATION MODEL HERE <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<
        # b0_mask_t1gd, mask_t1gd = median_otsu(input_slice_t1gd_4ipt, median_radius=2, numpass=1)
        # t1gd_combined_mask =((mask_t1gd.sum(axis=2))>0)*1
        # #t1gd_combined_mask = t1gd_combined_mask.T
        # #binary_img_bg = t1gd_combined_mask
        # input_slice_t1gd_4ipt_mean = np.mean(b0_mask_t1gd, axis=2)
        # input_slice_t1gd_4ipt_mean = (input_slice_t1gd_4ipt_mean-input_slice_t1gd_4ipt_mean.min())/(input_slice_t1gd_4ipt_mean.max()-input_slice_t1gd_4ipt_mean.min())

        # cv2.imwrite(final_dst_heatmap_t1gd_brain, binary_img_bg_brain_stack*heatmap_t1gd.astype(np.uint8, copy=False))

        # ### >>>>>>>>>>>>>>>>>>> Process END <<<<<<<<<<<<<<<<<<<<<
        # HFPxls_t1gd = input_slice_t1gd_4ipt_mean*binary_img_fg
        # HFPxls_t1gd_total = HFPxls_t1gd.sum()
        
        # HBPxls_t1gd = input_slice_t1gd_4ipt_mean*binary_img_brain_except_tumor
        # HBPxls_t1gd_total = HBPxls_t1gd.sum()

        
        # #t1gd_fg_normalized = HFPxls_total/HFPxls_t1gd_total
        # #t1gd_bg_normalized = HBPxls_total/HBPxls_t1gd_total
        
        # t1gd_fg_normalized = HFPxls_t1gd_total/HBPxls_total
        # t1gd_bg_normalized = HBPxls_t1gd_total/HBPxls_total
        
        # t1gdTR.append(t1gd_fg_normalized)
        # t1gdBR.append(t1gd_bg_normalized)
        
        # t1gd_combined = t1gd_fg_normalized*binary_img_fg+t1gd_bg_normalized*binary_img_brain_except_tumor
        # #t1gd_combined = t1gd_fg_normalized*binary_img_fg+t1gd_bg_normalized*binary_img_bg*0
        
        # t1gd_expl_final_image = cv2.applyColorMap(np.uint8(255 * t1gd_combined), cv2.COLORMAP_JET)
        # final_dst_image_t1gd_exp = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_t1gd_pxlimp.png')
        # cv2.imwrite(final_dst_image_t1gd_exp, t1gd_expl_final_image.astype(np.uint8, copy=False))
        
        
        # Generating the importantancy for T2 modality ...... 
        input_slice_t2_4ipt = np.squeeze(input_slice_T2modality[:,:,2:5])
        
         ####>>>>>>>>>>>>>>>>>>>>> APPLY THE SKULL SEGMENTATION MODEL HERE <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<
        b0_mask_t2, mask_t2 = median_otsu(input_slice_t2_4ipt, median_radius=2, numpass=1)
        t2_combined_mask =((mask_t2.sum(axis=2))>0)*1
        #t2_combined_mask = t2_combined_mask.T
        #binary_img_bg = t2_combined_mask
        
        input_slice_t2_4ipt_mean = np.mean(b0_mask_t2, axis=2)
        input_slice_t2_4ipt_mean = (input_slice_t2_4ipt_mean-input_slice_t2_4ipt_mean.min())/(input_slice_t2_4ipt_mean.max()-input_slice_t2_4ipt_mean.min())
        
        cv2.imwrite(final_dst_heatmap_t2_brain, binary_img_bg_brain_stack*heatmap_t2.astype(np.uint8, copy=False))

        ### End process..............
        
        HFPxls_t2 = input_slice_t2_4ipt_mean*binary_img_fg
        HFPxls_t2_total = HFPxls_t2.sum()
        
        HBPxls_t2 = input_slice_t2_4ipt_mean*binary_img_brain_except_tumor
        HBPxls_t2_total = HBPxls_t2.sum()

        
        #t2_fg_normalized = HFPxls_total/HFPxls_t2_total
        #t2_bg_normalized = HBPxls_total/HBPxls_t2_total
        
        t2_fg_normalized = HFPxls_t2_total/HFPxls_total
        t2_bg_normalized = HBPxls_t2_total/HFPxls_total
        
        t2TR.append(t2_fg_normalized)
        t2BR.append(t2_bg_normalized)
        
        t2_combined = t2_fg_normalized*binary_img_fg+t2_bg_normalized*binary_img_brain_except_tumor
        #t2_combined = t2_fg_normalized*binary_img_fg+t2_bg_normalized*binary_img_bg*0
        
        ft2_expl_final_image = cv2.applyColorMap(np.uint8(255 * t2_combined), cv2.COLORMAP_JET)
        final_dst_image_t2_exp = join_path(dst_dir_final, idv_case_id+'_'+idv_case_label+'_t2_pxlimp.png')
        cv2.imwrite(final_dst_image_t2_exp, ft2_expl_final_image.astype(np.uint8, copy=False))
        
        
    
    #fBR = np.expand_dims(np.array(fBR),axis = -1)
    #fTR = np.expand_dims(np.array(fTR),axis = -1)
    #t1BR = np.expand_dims(np.array(t1BR),axis = -1)
    #t1TR = np.expand_dims(np.array(t1TR),axis = -1)
    #t1gdBR = np.expand_dims(np.array(t1gdBR),axis = -1)
    #t1gdTR = np.expand_dims(np.array(t1gdTR),axis = -1)
    t2BR = np.expand_dims(np.array(t2BR),axis = -1)
    t2TR = np.expand_dims(np.array(t2TR),axis = -1)

         
    y_pred_ac = np.array(y_pred_ac)
    
    ## Expand the dimension to save the file....
    case_ids = np.expand_dims(case_ids,axis=-1)
    labels_ac = np.expand_dims(labels_ac,axis=-1)
    y_pred_ac = np.expand_dims(y_pred_ac,axis=-1)
    y_pred_conf = np.expand_dims(y_pred_conf, axis=-1)
    
    name_row = ['Case_IDs','GT','PRED_CLASS','CONT_value','T2_BR','T2_TR',]
    name_row_exp = np.expand_dims(name_row, axis = 0)
    mat_to_save = np.concatenate((case_ids,labels_ac,y_pred_ac,y_pred_conf,t2BR,t2TR),axis = 1)
    mat_to_save = np.array(mat_to_save)
    
    #pdb.set_trace()  
    mat_to_save_final = np.concatenate((name_row_exp,mat_to_save),axis = 0)

    #csv_saving_path = join_path(dst_dir_final, unique_ac_label[0]+'_vs_'+unique_ac_label[1]+'_outputs.csv')
    csv_saving_path = join_path(dst_dir_final, file_name+'_model_pred.csv')
    pd.DataFrame(mat_to_save_final).to_csv(csv_saving_path)    
    
    return mat_to_save    


def feature_extraction_with_pretrained_models_IND(model,x_train,x_val,x_test,testing_log_saving_path_IND):
    
    ################################               EXACT FEATURES FOR 20K <<<<<<<<<<<<<<<<<<<<<<<<<<<<
    features_saving_path = testing_log_saving_path_IND

    prediction_dNN_out_train = model.predict(x_train)
    tr_saving_path = join_path(testing_log_saving_path_IND,'y_pred_train.npy')
    np.save(tr_saving_path,prediction_dNN_out_train)
    
    prediction_dNN_out_val = model.predict(x_val)
    ts_saving_path_val = join_path(testing_log_saving_path_IND,'y_pred_val.npy')
    np.save(ts_saving_path_val,prediction_dNN_out_val)
    
    prediction_dNN_out_test = model.predict(x_test)
    ts_saving_path = join_path(testing_log_saving_path_IND,'y_pred_test.npy')
    np.save(ts_saving_path,prediction_dNN_out_test)


    #pdb.set_trace()
    
    # layer_dict = dict([(layer.name,layer) for layer in model.layers])
    # layer_name = '20K_layer'
    # feature_extractor = Model(inputs=model.inputs,outputs=layer_dict[layer_name].output)
    
    # X_train_features = feature_extractor.predict(x_train) #This is out X input to RF
    # X_val_feature = feature_extractor.predict(x_val)
    # X_test_feature = feature_extractor.predict(x_test)
    
    # X_train_features = np.array(X_train_features)
    # X_val_features = np.array(X_val_feature)
    # X_test_features = np.array(X_test_feature)
    # #pdb.set_trace()
    # tr_ftrs_saving_path = join_path(features_saving_path,'EF_train_'+layer_name.split('_')[0]+'.npy')
    # val_ftrs_saving_path = join_path(features_saving_path,'EF_val_'+layer_name.split('_')[0]+'.npy')
    # ts_ftrs_saving_path = join_path(features_saving_path,'EF_test_'+layer_name.split('_')[0]+'.npy')
    
    # np.save(tr_ftrs_saving_path,X_train_features)
    # np.save(val_ftrs_saving_path,X_val_features)
    # np.save(ts_ftrs_saving_path,X_test_features)
    
    
    # ################################               EXACT FEATURES FOR 10K <<<<<<<<<<<<<<<<<<<<<<<<<<<<
    # layer_dict = dict([(layer.name,layer) for layer in model.layers])
    # layer_name = '10K_layer'
    # feature_extractor = Model(inputs=model.inputs,outputs=layer_dict[layer_name].output)
    
    # X_train_features = feature_extractor.predict(x_train) #This is out X input to RF
    # X_val_feature = feature_extractor.predict(x_val)
    # X_test_feature = feature_extractor.predict(x_test)
    
    # X_train_features = np.array(X_train_features)
    # X_val_features = np.array(X_val_feature)
    # X_test_features = np.array(X_test_feature)
    # #pdb.set_trace()
    # tr_ftrs_saving_path = join_path(features_saving_path,'EF_train_'+layer_name.split('_')[0]+'.npy')
    # val_ftrs_saving_path = join_path(features_saving_path,'EF_val_'+layer_name.split('_')[0]+'.npy')
    # ts_ftrs_saving_path = join_path(features_saving_path,'EF_test_'+layer_name.split('_')[0]+'.npy')
    
    # np.save(tr_ftrs_saving_path,X_train_features)
    # np.save(val_ftrs_saving_path,X_val_features)
    # np.save(ts_ftrs_saving_path,X_test_features)
    
    
    ################################               EXACT FEATURES FOR 5K <<<<<<<<<<<<<<<<<<<<<<<<<<<<
    layer_dict = dict([(layer.name,layer) for layer in model.layers])
    layer_name = '5K_layer'
    feature_extractor = Model(inputs=model.inputs,outputs=layer_dict[layer_name].output)
    
    X_train_features = feature_extractor.predict(x_train) #This is out X input to RF
    X_val_feature = feature_extractor.predict(x_val)
    X_test_feature = feature_extractor.predict(x_test)
    
    X_train_features = np.array(X_train_features)
    X_val_features = np.array(X_val_feature)
    X_test_features = np.array(X_test_feature)
    #pdb.set_trace()
    tr_ftrs_saving_path = join_path(features_saving_path,'EF_train_'+layer_name.split('_')[0]+'.npy')
    val_ftrs_saving_path = join_path(features_saving_path,'EF_val_'+layer_name.split('_')[0]+'.npy')
    ts_ftrs_saving_path = join_path(features_saving_path,'EF_test_'+layer_name.split('_')[0]+'.npy')
    
    np.save(tr_ftrs_saving_path,X_train_features)
    np.save(val_ftrs_saving_path,X_val_features)
    np.save(ts_ftrs_saving_path,X_test_features)
    
    
    ################################               EXACT FEATURES FOR 1K <<<<<<<<<<<<<<<<<<<<<<<<<<<<
    layer_dict = dict([(layer.name,layer) for layer in model.layers])
    layer_name = '1K_layer'
    feature_extractor = Model(inputs=model.inputs,outputs=layer_dict[layer_name].output)
    
    X_train_features = feature_extractor.predict(x_train) #This is out X input to RF
    X_val_feature = feature_extractor.predict(x_val)
    X_test_feature = feature_extractor.predict(x_test)
    
    X_train_features = np.array(X_train_features)
    X_val_features = np.array(X_val_feature)
    X_test_features = np.array(X_test_feature)
    #pdb.set_trace()
    tr_ftrs_saving_path = join_path(features_saving_path,'EF_train_'+layer_name.split('_')[0]+'.npy')
    val_ftrs_saving_path = join_path(features_saving_path,'EF_val_'+layer_name.split('_')[0]+'.npy')
    ts_ftrs_saving_path = join_path(features_saving_path,'EF_test_'+layer_name.split('_')[0]+'.npy')
    
    np.save(tr_ftrs_saving_path,X_train_features)
    np.save(val_ftrs_saving_path,X_val_features)
    np.save(ts_ftrs_saving_path,X_test_features)
    
    
    ################################               EXACT FEATURES FOR 500 <<<<<<<<<<<<<<<<<<<<<<<<<<<<
    layer_dict = dict([(layer.name,layer) for layer in model.layers])
    layer_name = '500_layer'
    feature_extractor = Model(inputs=model.inputs,outputs=layer_dict[layer_name].output)
    
    X_train_features = feature_extractor.predict(x_train) #This is out X input to RF
    X_val_feature = feature_extractor.predict(x_val)
    X_test_feature = feature_extractor.predict(x_test)
    
    X_train_features = np.array(X_train_features)
    X_val_features = np.array(X_val_feature)
    X_test_features = np.array(X_test_feature)
    #pdb.set_trace()
    tr_ftrs_saving_path = join_path(features_saving_path,'EF_train_'+layer_name.split('_')[0]+'.npy')
    val_ftrs_saving_path = join_path(features_saving_path,'EF_val_'+layer_name.split('_')[0]+'.npy')
    ts_ftrs_saving_path = join_path(features_saving_path,'EF_test_'+layer_name.split('_')[0]+'.npy')
    
    np.save(tr_ftrs_saving_path,X_train_features)
    np.save(val_ftrs_saving_path,X_val_features)
    np.save(ts_ftrs_saving_path,X_test_features)
    
    
    ################################               EXACT FEATURES FOR 200 <<<<<<<<<<<<<<<<<<<<<<<<<<<<
    layer_dict = dict([(layer.name,layer) for layer in model.layers])
    layer_name = '200_layer'
    feature_extractor = Model(inputs=model.inputs,outputs=layer_dict[layer_name].output)
    
    X_train_features = feature_extractor.predict(x_train) #This is out X input to RF
    X_val_feature = feature_extractor.predict(x_val)
    X_test_feature = feature_extractor.predict(x_test)
    
    X_train_features = np.array(X_train_features)
    X_val_features = np.array(X_val_feature)
    X_test_features = np.array(X_test_feature)
    #pdb.set_trace()
    tr_ftrs_saving_path = join_path(features_saving_path,'EF_train_'+layer_name.split('_')[0]+'.npy')
    val_ftrs_saving_path = join_path(features_saving_path,'EF_val_'+layer_name.split('_')[0]+'.npy')
    ts_ftrs_saving_path = join_path(features_saving_path,'EF_test_'+layer_name.split('_')[0]+'.npy')
    
    np.save(tr_ftrs_saving_path,X_train_features)
    np.save(val_ftrs_saving_path,X_val_features)
    np.save(ts_ftrs_saving_path,X_test_features)



def feature_extraction_with_pretrained_models_OUTD(model,x_test,test_sample_from, features_saving_sarcoma_path):

    ################################               EXACT FEATURES FOR 20K <<<<<<<<<<<<<<<<<<<<<<<<<<<<
    #test_sample_from = 'SARCOMA_'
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
    
    #np.save(ts_ftrs_saving_path,X_test_features)
    
    
    ################################               EXACT FEATURES FOR 10K <<<<<<<<<<<<<<<<<<<<<<<<<<<<
    layer_dict = dict([(layer.name,layer) for layer in model.layers])
    layer_name = '5K_layer'
    feature_extractor = Model(inputs=model.inputs,outputs=layer_dict[layer_name].output)
    X_test_feature = feature_extractor.predict(x_test)
    X_test_features = np.array(X_test_feature)
    ts_ftrs_saving_path = join_path(features_saving_sarcoma_path,'EF_test_'+test_sample_from+layer_name.split('_')[0]+'.npy')
    np.save(ts_ftrs_saving_path,X_test_features)
    
    
    ################################               EXACT FEATURES FOR 10K <<<<<<<<<<<<<<<<<<<<<<<<<<<<
    layer_dict = dict([(layer.name,layer) for layer in model.layers])
    layer_name = '1K_layer'
    feature_extractor = Model(inputs=model.inputs,outputs=layer_dict[layer_name].output)
    X_test_feature = feature_extractor.predict(x_test)
    X_test_features = np.array(X_test_feature)
    #pdb.set_trace()
    
    ts_ftrs_saving_path = join_path(features_saving_sarcoma_path,'EF_test_'+test_sample_from+layer_name.split('_')[0]+'.npy')
    np.save(ts_ftrs_saving_path,X_test_features)
    
    
    ################################               EXACT FEATURES FOR 500 <<<<<<<<<<<<<<<<<<<<<<<<<<<<
    layer_dict = dict([(layer.name,layer) for layer in model.layers])
    layer_name = '500_layer'
    feature_extractor = Model(inputs=model.inputs,outputs=layer_dict[layer_name].output)
    X_test_feature = feature_extractor.predict(x_test)
    X_test_features = np.array(X_test_feature)
    ts_ftrs_saving_path = join_path(features_saving_sarcoma_path,'EF_test_'+test_sample_from+layer_name.split('_')[0]+'.npy')
    
    np.save(ts_ftrs_saving_path,X_test_features)
    
    
    ################################               EXACT FEATURES FOR 500 <<<<<<<<<<<<<<<<<<<<<<<<<<<<
    layer_dict = dict([(layer.name,layer) for layer in model.layers])
    layer_name = '200_layer'
    feature_extractor = Model(inputs=model.inputs,outputs=layer_dict[layer_name].output)
    
    X_test_feature = feature_extractor.predict(x_test)
    X_test_features = np.array(X_test_feature)
    ts_ftrs_saving_path = join_path(features_saving_sarcoma_path,'EF_test_'+test_sample_from+layer_name.split('_')[0]+'.npy')
    
    np.save(ts_ftrs_saving_path,X_test_features)

def feature_extraction_with_pretrained_models_IND_408K(model,x_train,x_val,x_test,testing_log_saving_path_IND):
    
    ################################               EXACT FEATURES FOR 20K <<<<<<<<<<<<<<<<<<<<<<<<<<<<
    features_saving_path = testing_log_saving_path_IND

    prediction_dNN_out_train = model.predict(x_train)
    tr_saving_path = join_path(testing_log_saving_path_IND,'y_pred_train.npy')
    np.save(tr_saving_path,prediction_dNN_out_train)
    
    prediction_dNN_out_val = model.predict(x_val)
    ts_saving_path_val = join_path(testing_log_saving_path_IND,'y_pred_val.npy')
    np.save(ts_saving_path_val,prediction_dNN_out_val)
    
    prediction_dNN_out_test = model.predict(x_test)
    ts_saving_path = join_path(testing_log_saving_path_IND,'y_pred_test.npy')
    np.save(ts_saving_path,prediction_dNN_out_test)


    #pdb.set_trace()
    
    # layer_dict = dict([(layer.name,layer) for layer in model.layers])
    # layer_name = '20K_layer'
    # feature_extractor = Model(inputs=model.inputs,outputs=layer_dict[layer_name].output)
    
    # X_train_features = feature_extractor.predict(x_train) #This is out X input to RF
    # X_val_feature = feature_extractor.predict(x_val)
    # X_test_feature = feature_extractor.predict(x_test)
    
    # X_train_features = np.array(X_train_features)
    # X_val_features = np.array(X_val_feature)
    # X_test_features = np.array(X_test_feature)
    # #pdb.set_trace()
    # tr_ftrs_saving_path = join_path(features_saving_path,'EF_train_'+layer_name.split('_')[0]+'.npy')
    # val_ftrs_saving_path = join_path(features_saving_path,'EF_val_'+layer_name.split('_')[0]+'.npy')
    # ts_ftrs_saving_path = join_path(features_saving_path,'EF_test_'+layer_name.split('_')[0]+'.npy')
    
    # np.save(tr_ftrs_saving_path,X_train_features)
    # np.save(val_ftrs_saving_path,X_val_features)
    # np.save(ts_ftrs_saving_path,X_test_features)
    
    
    # ################################               EXACT FEATURES FOR 10K <<<<<<<<<<<<<<<<<<<<<<<<<<<<
    # layer_dict = dict([(layer.name,layer) for layer in model.layers])
    # layer_name = '10K_layer'
    # feature_extractor = Model(inputs=model.inputs,outputs=layer_dict[layer_name].output)
    
    # X_train_features = feature_extractor.predict(x_train) #This is out X input to RF
    # X_val_feature = feature_extractor.predict(x_val)
    # X_test_feature = feature_extractor.predict(x_test)
    
    # X_train_features = np.array(X_train_features)
    # X_val_features = np.array(X_val_feature)
    # X_test_features = np.array(X_test_feature)
    # #pdb.set_trace()
    # tr_ftrs_saving_path = join_path(features_saving_path,'EF_train_'+layer_name.split('_')[0]+'.npy')
    # val_ftrs_saving_path = join_path(features_saving_path,'EF_val_'+layer_name.split('_')[0]+'.npy')
    # ts_ftrs_saving_path = join_path(features_saving_path,'EF_test_'+layer_name.split('_')[0]+'.npy')
    
    # np.save(tr_ftrs_saving_path,X_train_features)
    # np.save(val_ftrs_saving_path,X_val_features)
    # np.save(ts_ftrs_saving_path,X_test_features)
    
    
    ################################               EXACT FEATURES FOR 5K <<<<<<<<<<<<<<<<<<<<<<<<<<<<
    # layer_dict = dict([(layer.name,layer) for layer in model.layers])
    # layer_name = '5K_layer'
    # feature_extractor = Model(inputs=model.inputs,outputs=layer_dict[layer_name].output)
    
    # X_train_features = feature_extractor.predict(x_train) #This is out X input to RF
    # X_val_feature = feature_extractor.predict(x_val)
    # X_test_feature = feature_extractor.predict(x_test)
    
    # X_train_features = np.array(X_train_features)
    # X_val_features = np.array(X_val_feature)
    # X_test_features = np.array(X_test_feature)
    # #pdb.set_trace()
    # tr_ftrs_saving_path = join_path(features_saving_path,'EF_train_'+layer_name.split('_')[0]+'.npy')
    # val_ftrs_saving_path = join_path(features_saving_path,'EF_val_'+layer_name.split('_')[0]+'.npy')
    # ts_ftrs_saving_path = join_path(features_saving_path,'EF_test_'+layer_name.split('_')[0]+'.npy')
    
    # np.save(tr_ftrs_saving_path,X_train_features)
    # np.save(val_ftrs_saving_path,X_val_features)
    # np.save(ts_ftrs_saving_path,X_test_features)
    
    
    ################################               EXACT FEATURES FOR 1K <<<<<<<<<<<<<<<<<<<<<<<<<<<<
    layer_dict = dict([(layer.name,layer) for layer in model.layers])
    layer_name = '1K_layer'
    feature_extractor = Model(inputs=model.inputs,outputs=layer_dict[layer_name].output)
    
    X_train_features = feature_extractor.predict(x_train) #This is out X input to RF
    X_val_feature = feature_extractor.predict(x_val)
    X_test_feature = feature_extractor.predict(x_test)
    
    X_train_features = np.array(X_train_features)
    X_val_features = np.array(X_val_feature)
    X_test_features = np.array(X_test_feature)
    #pdb.set_trace()
    tr_ftrs_saving_path = join_path(features_saving_path,'EF_train_'+layer_name.split('_')[0]+'.npy')
    val_ftrs_saving_path = join_path(features_saving_path,'EF_val_'+layer_name.split('_')[0]+'.npy')
    ts_ftrs_saving_path = join_path(features_saving_path,'EF_test_'+layer_name.split('_')[0]+'.npy')
    
    np.save(tr_ftrs_saving_path,X_train_features)
    np.save(val_ftrs_saving_path,X_val_features)
    np.save(ts_ftrs_saving_path,X_test_features)
    
    
    ################################               EXACT FEATURES FOR 500 <<<<<<<<<<<<<<<<<<<<<<<<<<<<
    layer_dict = dict([(layer.name,layer) for layer in model.layers])
    layer_name = '500_layer'
    feature_extractor = Model(inputs=model.inputs,outputs=layer_dict[layer_name].output)
    
    X_train_features = feature_extractor.predict(x_train) #This is out X input to RF
    X_val_feature = feature_extractor.predict(x_val)
    X_test_feature = feature_extractor.predict(x_test)
    
    X_train_features = np.array(X_train_features)
    X_val_features = np.array(X_val_feature)
    X_test_features = np.array(X_test_feature)
    #pdb.set_trace()
    tr_ftrs_saving_path = join_path(features_saving_path,'EF_train_'+layer_name.split('_')[0]+'.npy')
    val_ftrs_saving_path = join_path(features_saving_path,'EF_val_'+layer_name.split('_')[0]+'.npy')
    ts_ftrs_saving_path = join_path(features_saving_path,'EF_test_'+layer_name.split('_')[0]+'.npy')
    
    np.save(tr_ftrs_saving_path,X_train_features)
    np.save(val_ftrs_saving_path,X_val_features)
    np.save(ts_ftrs_saving_path,X_test_features)
    
    
    ################################               EXACT FEATURES FOR 200 <<<<<<<<<<<<<<<<<<<<<<<<<<<<
    layer_dict = dict([(layer.name,layer) for layer in model.layers])
    layer_name = '200_layer'
    feature_extractor = Model(inputs=model.inputs,outputs=layer_dict[layer_name].output)
    
    X_train_features = feature_extractor.predict(x_train) #This is out X input to RF
    X_val_feature = feature_extractor.predict(x_val)
    X_test_feature = feature_extractor.predict(x_test)
    
    X_train_features = np.array(X_train_features)
    X_val_features = np.array(X_val_feature)
    X_test_features = np.array(X_test_feature)
    #pdb.set_trace()
    tr_ftrs_saving_path = join_path(features_saving_path,'EF_train_'+layer_name.split('_')[0]+'.npy')
    val_ftrs_saving_path = join_path(features_saving_path,'EF_val_'+layer_name.split('_')[0]+'.npy')
    ts_ftrs_saving_path = join_path(features_saving_path,'EF_test_'+layer_name.split('_')[0]+'.npy')
    
    np.save(tr_ftrs_saving_path,X_train_features)
    np.save(val_ftrs_saving_path,X_val_features)
    np.save(ts_ftrs_saving_path,X_test_features)

def feature_extraction_with_pretrained_models_IND_408K_CL(model,x_train,x_val,x_test,testing_log_saving_path_IND):
    
    ################################               EXACT FEATURES FOR 20K <<<<<<<<<<<<<<<<<<<<<<<<<<<<
    features_saving_path = testing_log_saving_path_IND

    prediction_dNN_out_train = model.predict(x_train)
    tr_saving_path = join_path(testing_log_saving_path_IND,'y_pred_train.npy')
    np.save(tr_saving_path,prediction_dNN_out_train)
    
    prediction_dNN_out_val = model.predict(x_val)
    ts_saving_path_val = join_path(testing_log_saving_path_IND,'y_pred_val.npy')
    np.save(ts_saving_path_val,prediction_dNN_out_val)
    
    prediction_dNN_out_test = model.predict(x_test)
    ts_saving_path = join_path(testing_log_saving_path_IND,'y_pred_test.npy')
    np.save(ts_saving_path,prediction_dNN_out_test)


    #pdb.set_trace()
    
    # layer_dict = dict([(layer.name,layer) for layer in model.layers])
    # layer_name = '20K_layer'
    # feature_extractor = Model(inputs=model.inputs,outputs=layer_dict[layer_name].output)
    
    # X_train_features = feature_extractor.predict(x_train) #This is out X input to RF
    # X_val_feature = feature_extractor.predict(x_val)
    # X_test_feature = feature_extractor.predict(x_test)
    
    # X_train_features = np.array(X_train_features)
    # X_val_features = np.array(X_val_feature)
    # X_test_features = np.array(X_test_feature)
    # #pdb.set_trace()
    # tr_ftrs_saving_path = join_path(features_saving_path,'EF_train_'+layer_name.split('_')[0]+'.npy')
    # val_ftrs_saving_path = join_path(features_saving_path,'EF_val_'+layer_name.split('_')[0]+'.npy')
    # ts_ftrs_saving_path = join_path(features_saving_path,'EF_test_'+layer_name.split('_')[0]+'.npy')
    
    # np.save(tr_ftrs_saving_path,X_train_features)
    # np.save(val_ftrs_saving_path,X_val_features)
    # np.save(ts_ftrs_saving_path,X_test_features)
    
    
    # ################################               EXACT FEATURES FOR 10K <<<<<<<<<<<<<<<<<<<<<<<<<<<<
    # layer_dict = dict([(layer.name,layer) for layer in model.layers])
    # layer_name = '10K_layer'
    # feature_extractor = Model(inputs=model.inputs,outputs=layer_dict[layer_name].output)
    
    # X_train_features = feature_extractor.predict(x_train) #This is out X input to RF
    # X_val_feature = feature_extractor.predict(x_val)
    # X_test_feature = feature_extractor.predict(x_test)
    
    # X_train_features = np.array(X_train_features)
    # X_val_features = np.array(X_val_feature)
    # X_test_features = np.array(X_test_feature)
    # #pdb.set_trace()
    # tr_ftrs_saving_path = join_path(features_saving_path,'EF_train_'+layer_name.split('_')[0]+'.npy')
    # val_ftrs_saving_path = join_path(features_saving_path,'EF_val_'+layer_name.split('_')[0]+'.npy')
    # ts_ftrs_saving_path = join_path(features_saving_path,'EF_test_'+layer_name.split('_')[0]+'.npy')
    
    # np.save(tr_ftrs_saving_path,X_train_features)
    # np.save(val_ftrs_saving_path,X_val_features)
    # np.save(ts_ftrs_saving_path,X_test_features)
    
    
    ################################               EXACT FEATURES FOR 5K <<<<<<<<<<<<<<<<<<<<<<<<<<<<
    # layer_dict = dict([(layer.name,layer) for layer in model.layers])
    # layer_name = '5K_layer'
    # feature_extractor = Model(inputs=model.inputs,outputs=layer_dict[layer_name].output)
    
    # X_train_features = feature_extractor.predict(x_train) #This is out X input to RF
    # X_val_feature = feature_extractor.predict(x_val)
    # X_test_feature = feature_extractor.predict(x_test)
    
    # X_train_features = np.array(X_train_features)
    # X_val_features = np.array(X_val_feature)
    # X_test_features = np.array(X_test_feature)
    # #pdb.set_trace()
    # tr_ftrs_saving_path = join_path(features_saving_path,'EF_train_'+layer_name.split('_')[0]+'.npy')
    # val_ftrs_saving_path = join_path(features_saving_path,'EF_val_'+layer_name.split('_')[0]+'.npy')
    # ts_ftrs_saving_path = join_path(features_saving_path,'EF_test_'+layer_name.split('_')[0]+'.npy')
    
    # np.save(tr_ftrs_saving_path,X_train_features)
    # np.save(val_ftrs_saving_path,X_val_features)
    # np.save(ts_ftrs_saving_path,X_test_features)
    
    
    ################################               EXACT FEATURES FOR 1K <<<<<<<<<<<<<<<<<<<<<<<<<<<<
    layer_dict = dict([(layer.name,layer) for layer in model.layers])
    layer_name = '1K_layer'
    feature_extractor = Model(inputs=model.inputs,outputs=layer_dict[layer_name].output)
    
    X_train_features = feature_extractor.predict(x_train) #This is out X input to RF
    X_val_feature = feature_extractor.predict(x_val)
    X_test_feature = feature_extractor.predict(x_test)
    
    X_train_features = np.array(X_train_features)
    X_val_features = np.array(X_val_feature)
    X_test_features = np.array(X_test_feature)
    #pdb.set_trace()
    tr_ftrs_saving_path = join_path(features_saving_path,'EF_train_'+layer_name.split('_')[0]+'.npy')
    val_ftrs_saving_path = join_path(features_saving_path,'EF_val_'+layer_name.split('_')[0]+'.npy')
    ts_ftrs_saving_path = join_path(features_saving_path,'EF_test_'+layer_name.split('_')[0]+'.npy')
    
    np.save(tr_ftrs_saving_path,X_train_features)
    np.save(val_ftrs_saving_path,X_val_features)
    np.save(ts_ftrs_saving_path,X_test_features)
    
    
    ################################               EXACT FEATURES FOR 500 <<<<<<<<<<<<<<<<<<<<<<<<<<<<
    layer_dict = dict([(layer.name,layer) for layer in model.layers])
    layer_name = '500_layer'
    feature_extractor = Model(inputs=model.inputs,outputs=layer_dict[layer_name].output)
    
    X_train_features = feature_extractor.predict(x_train) #This is out X input to RF
    X_val_feature = feature_extractor.predict(x_val)
    X_test_feature = feature_extractor.predict(x_test)
    
    X_train_features = np.array(X_train_features)
    X_val_features = np.array(X_val_feature)
    X_test_features = np.array(X_test_feature)
    #pdb.set_trace()
    tr_ftrs_saving_path = join_path(features_saving_path,'EF_train_'+layer_name.split('_')[0]+'.npy')
    val_ftrs_saving_path = join_path(features_saving_path,'EF_val_'+layer_name.split('_')[0]+'.npy')
    ts_ftrs_saving_path = join_path(features_saving_path,'EF_test_'+layer_name.split('_')[0]+'.npy')
    
    np.save(tr_ftrs_saving_path,X_train_features)
    np.save(val_ftrs_saving_path,X_val_features)
    np.save(ts_ftrs_saving_path,X_test_features)
    
    
    ################################               EXACT FEATURES FOR 200 <<<<<<<<<<<<<<<<<<<<<<<<<<<<
    layer_dict = dict([(layer.name,layer) for layer in model.layers])
    layer_name = '200_layer'
    feature_extractor = Model(inputs=model.inputs,outputs=layer_dict[layer_name].output)
    
    X_train_features = feature_extractor.predict(x_train) #This is out X input to RF
    X_val_feature = feature_extractor.predict(x_val)
    X_test_feature = feature_extractor.predict(x_test)
    
    X_train_features = np.array(X_train_features)
    X_val_features = np.array(X_val_feature)
    X_test_features = np.array(X_test_feature)
    #pdb.set_trace()
    tr_ftrs_saving_path = join_path(features_saving_path,'EF_train_'+layer_name.split('_')[0]+'.npy')
    val_ftrs_saving_path = join_path(features_saving_path,'EF_val_'+layer_name.split('_')[0]+'.npy')
    ts_ftrs_saving_path = join_path(features_saving_path,'EF_test_'+layer_name.split('_')[0]+'.npy')
    
    np.save(tr_ftrs_saving_path,X_train_features)
    np.save(val_ftrs_saving_path,X_val_features)
    np.save(ts_ftrs_saving_path,X_test_features)
    

def feature_extraction_with_pretrained_models_OUTD_408K(model,x_test,test_sample_from, features_saving_sarcoma_path):

    ################################               EXACT FEATURES FOR 20K <<<<<<<<<<<<<<<<<<<<<<<<<<<<
    #test_sample_from = 'SARCOMA_'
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
    
    #np.save(ts_ftrs_saving_path,X_test_features)
    
    
    ################################               EXACT FEATURES FOR 10K <<<<<<<<<<<<<<<<<<<<<<<<<<<<
    # layer_dict = dict([(layer.name,layer) for layer in model.layers])
    # layer_name = '5K_layer'
    # feature_extractor = Model(inputs=model.inputs,outputs=layer_dict[layer_name].output)
    # X_test_feature = feature_extractor.predict(x_test)
    # X_test_features = np.array(X_test_feature)
    # ts_ftrs_saving_path = join_path(features_saving_sarcoma_path,'EF_test_'+test_sample_from+layer_name.split('_')[0]+'.npy')
    # np.save(ts_ftrs_saving_path,X_test_features)
    
    
    ################################               EXACT FEATURES FOR 10K <<<<<<<<<<<<<<<<<<<<<<<<<<<<
    layer_dict = dict([(layer.name,layer) for layer in model.layers])
    layer_name = '1K_layer'
    feature_extractor = Model(inputs=model.inputs,outputs=layer_dict[layer_name].output)
    X_test_feature = feature_extractor.predict(x_test)
    X_test_features = np.array(X_test_feature)
    #pdb.set_trace()
    
    ts_ftrs_saving_path = join_path(features_saving_sarcoma_path,'EF_test_'+test_sample_from+layer_name.split('_')[0]+'.npy')
    np.save(ts_ftrs_saving_path,X_test_features)
    
    
    ################################               EXACT FEATURES FOR 500 <<<<<<<<<<<<<<<<<<<<<<<<<<<<
    layer_dict = dict([(layer.name,layer) for layer in model.layers])
    layer_name = '500_layer'
    feature_extractor = Model(inputs=model.inputs,outputs=layer_dict[layer_name].output)
    X_test_feature = feature_extractor.predict(x_test)
    X_test_features = np.array(X_test_feature)
    ts_ftrs_saving_path = join_path(features_saving_sarcoma_path,'EF_test_'+test_sample_from+layer_name.split('_')[0]+'.npy')
    
    np.save(ts_ftrs_saving_path,X_test_features)
    
    
    ################################               EXACT FEATURES FOR 500 <<<<<<<<<<<<<<<<<<<<<<<<<<<<
    layer_dict = dict([(layer.name,layer) for layer in model.layers])
    layer_name = '200_layer'
    feature_extractor = Model(inputs=model.inputs,outputs=layer_dict[layer_name].output)
    
    X_test_feature = feature_extractor.predict(x_test)
    X_test_features = np.array(X_test_feature)
    ts_ftrs_saving_path = join_path(features_saving_sarcoma_path,'EF_test_'+test_sample_from+layer_name.split('_')[0]+'.npy')
    
    np.save(ts_ftrs_saving_path,X_test_features)
    

    