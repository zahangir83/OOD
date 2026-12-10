#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Oct  2 16:37:17 2020

@author: malom
"""

from __future__ import print_function

import numpy as np
import os
import scipy
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense
#import matplotlib.pyplot as plt

import keras
from keras.models import Model, Sequential
from keras.layers import Input, Dense, Dropout
#from keras.models import Model
from keras.callbacks import TensorBoard
from random import shuffle
#from keras.utils import multi_gpu_model
from keras.optimizers import SGD
from keras import regularizers

from keras.callbacks import EarlyStopping
from keras.callbacks import ModelCheckpoint


def OOD_DNN_model(input_dim,num_classes):
    
    my_reg = regularizers.l1(10e-8)
    num_classes = num_classes
    activation = 'relu'
    
    model = Sequential()
    model.add(Dense(20000, activation = activation,input_dim = input_dim, name='20K_layer'))
    #feature_extractor.add(BatchNormalization())
    
    model.add(Dense(10000, activation = activation,name='10K_layer'))
    #feature_extractor.add(BatchNormalization())
    #feature_extractor.add(Dropout(0.3))
    
    model.add(Dense(5000, activation = activation,name='5K_layer'))
    #feature_extractor.add(BatchNormalization())
    #feature_extractor.add(Dropout(0.3))
    
    model.add(Dense(1000, activation = activation,name='1K_layer'))
    #feature_extractor.add(BatchNormalization())
    
    model.add(Dense(500, activation = activation,name='500_layer'))
    #feature_extractor.add(BatchNormalization())
    
    model.add(Dense(200, activation = activation,name='200_layer'))
    #feature_extractor.add(BatchNormalization())
    
    model.add(Dense(num_classes, activation = 'softmax',name='91_cls'))
    
    #model = Model(inputs=feature_extractor.input, outputs=prediction_layer)
    #pdb.set_trace()
    
    return model




def OOD_DNN_408K_model(input_dim,num_classes):
    
    my_reg = regularizers.l1(10e-8)
    num_classes = num_classes
    activation = 'relu'
    
    model = Sequential()
    model.add(Dense(1400, activation = activation,input_dim = input_dim, name='1400_layer'))
    #feature_extractor.add(BatchNormalization())
    
    # model.add(Dense(10000, activation = activation,name='10K_layer'))
    # #feature_extractor.add(BatchNormalization())
    # #feature_extractor.add(Dropout(0.3))
    
    # model.add(Dense(5000, activation = activation,name='5K_layer'))
    # #feature_extractor.add(BatchNormalization())
    # #feature_extractor.add(Dropout(0.3))
    
    model.add(Dense(1000, activation = activation,name='1K_layer'))
    #feature_extractor.add(BatchNormalization())
    
    model.add(Dense(500, activation = activation,name='500_layer'))
    #feature_extractor.add(BatchNormalization())
    
    model.add(Dense(200, activation = activation,name='200_layer'))
    #feature_extractor.add(BatchNormalization())
    
    model.add(Dense(num_classes, activation = 'softmax',name='91_cls'))
    
    #model = Model(inputs=feature_extractor.input, outputs=prediction_layer)
    #pdb.set_trace()
    
    return model


def TINY_VERTICAL_OOD_DNN_model(input_dim,num_classes):
    
    my_reg = regularizers.l1(10e-8)
    num_classes = 2
    activation = 'relu'
    
    model = Sequential()
    model.add(Dense(200, activation = activation,input_dim = input_dim, name='200_layer'))
    #feature_extractor.add(BatchNormalization())
    
    model.add(Dense(150, activation = activation,name='150_layer'))
    #feature_extractor.add(BatchNormalization())
    #feature_extractor.add(Dropout(0.3))
    
    model.add(Dense(100, activation = activation,name='100_layer'))
    #feature_extractor.add(BatchNormalization())
    #feature_extractor.add(Dropout(0.3))
    
    model.add(Dense(50, activation = activation,name='50_layer'))
    #feature_extractor.add(BatchNormalization())
    
    model.add(Dense(25, activation = activation,name='25_layer'))
    #feature_extractor.add(BatchNormalization())
    
    model.add(Dense(10, activation = activation,name='10_layer'))
    #feature_extractor.add(BatchNormalization())
    
    model.add(Dense(num_classes, activation = 'softmax',name='91_cls'))
    
    #model = Model(inputs=feature_extractor.input, outputs=prediction_layer)
    #pdb.set_trace()
    
    return model


def dnn_feature_ext_class_model(input_dim,num_classes):
    
    feature_extractor = Sequential()
    feature_extractor.add(Dense(1400, activation='relu',input_shape=(input_dim,)))
    #feature_extractor.add(BatchNormalization())
    
    #feature_extractor.add(Dense(1200, activation = tf.keras.layers.activation('relu')))
    #feature_extractor.add(BatchNormalization())
    #feature_extractor.add(Dropout(0.3))
    
    feature_extractor.add(Dense(800, activation='relu'))
    #feature_extractor.add(BatchNormalization())
    
    feature_extractor.add(Dense(500, activation='relu'))
    #feature_extractor.add(BatchNormalization())
    
    #Add layers for deep learning prediction
    x = feature_extractor.output 
    
    x = Dense(200, activation='relu')(x)
    prediction_layer = Dense(num_classes, activation='softmax')(x)
    
    model = tf.keras.Model(inputs=feature_extractor.input, outputs=prediction_layer)
    
    return model, feature_extractor, prediction_layer


def feature_extraction_model_stjude13(input_dim,num_classes):
    
    activation = 'relu'

    feature_extractor = Sequential()
    
    feature_extractor.add(Dense(1400, activation = activation,input_dim = input_dim))
    #feature_extractor.add(BatchNormalization())
    
    feature_extractor.add(Dense(800, activation = activation))
    #feature_extractor.add(BatchNormalization())
    #feature_extractor.add(Dropout(0.3))
    
    feature_extractor.add(Dense(500, activation = activation))
    #feature_extractor.add(BatchNormalization())
    
    feature_extractor.add(Dense(100, activation = activation))
    #feature_extractor.add(BatchNormalization())
    
    #Add layers for deep learning prediction
    x = feature_extractor.output 
    
    x = Dense(50, activation = activation)(x)
    prediction_layer = Dense(num_classes, activation = 'softmax')(x)
    
    model = Model(inputs=feature_extractor.input, outputs=prediction_layer)
    
    return model, feature_extractor, prediction_layer
