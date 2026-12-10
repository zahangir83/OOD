#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Oct  5 12:17:21 2020

@author: malom
"""

from __future__ import print_function

import numpy as np
import tensorflow as tf


def CNN_Model_1D(n_timesteps,n_features):
    
    model = tf.keras.Sequential()        
    model.add(tf.keras.layers.Conv1D(filters=64, kernel_size=3, tf.keras.layers.activation('relu'), input_shape=(n_timesteps,n_features)))
    model.add(tf.keras.layers.Conv1D(filters=64, kernel_size=3, tf.keras.layers.activation('relu')))
    model.add(tf.keras.layers.Dropout(0.5))
    model.add(tf.keras.layers.MaxPooling1D(pool_size=2))
    model.add(tf.keras.layers.Flatten())
    model.add(tf.keras.layers.Dense(100, tf.keras.layers.activation('relu')))
    model.add(tf.keras.layers.Dense(n_outputs, tf.keras.layers.activation('softmax')))
    model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])


