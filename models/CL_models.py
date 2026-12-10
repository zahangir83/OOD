#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Jan 15 12:58:55 2023

@author: malom
"""

import tensorflow as tf
import tensorflow_addons as tfa
import numpy as np
from tensorflow import keras
from tensorflow.keras import layers

from tensorflow.keras.models import Model, Sequential
from tensorflow.keras.layers import Input, Dense, Dropout, BatchNormalization
#from keras.models import Model
from tensorflow.keras.callbacks import TensorBoard
from random import shuffle
#from keras.utils import multi_gpu_model
from tensorflow.keras.optimizers import SGD
from tensorflow.keras import regularizers

num_classes = 10
input_shape = 50000
learning_rate = 0.001
batch_size = 265
hidden_units = 512
projection_units = 128
num_epochs = 5
dropout_rate = 0.5
temperature = 0.05
#encoder = create_encoder_DNN()

data_augmentation = keras.Sequential(
    [
        layers.Normalization(),
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.02),
        layers.RandomWidth(0.2),
        layers.RandomHeight(0.2),
    ]
)

# Build the encoder model

def create_encoder_CNN(input_shape):
    resnet = keras.applications.ResNet50V2(
        include_top=False, weights=None, input_shape=input_shape, pooling="avg"
    )

    inputs = keras.Input(shape=input_shape)
    augmented = data_augmentation(inputs)
    outputs = resnet(augmented)
    model = keras.Model(inputs=inputs, outputs=outputs, name="cifar10-encoder")
    return model


#encoder = create_encoder_CNN()
#encoder.summary()

# Build a classifier....
def create_classifier_CNN(input_shape, encoder, hidden_units, num_classes, dropout_rate, learning_rate, trainable=True):

    for layer in encoder.layers:
        layer.trainable = trainable

    inputs = keras.Input(shape=input_shape)
    features = encoder(inputs)
    features = layers.Dropout(dropout_rate)(features)
    features = layers.Dense(hidden_units, activation="relu")(features)
    features = layers.Dropout(dropout_rate)(features)
    outputs = layers.Dense(num_classes, activation="softmax")(features)

    model = keras.Model(inputs=inputs, outputs=outputs, name="cifar10-classifier")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate),
        loss=keras.losses.SparseCategoricalCrossentropy(),
        metrics=[keras.metrics.SparseCategoricalAccuracy()],
    )
    return model

def encoder_model(input_dims, num_classes = 3):
    
    #my_reg = regularizers.l1(10e-8)
    # number of genes : 19962 
    
    activation = 'relu'
    feature_extractor = Sequential()
    feature_extractor.add(Dense(10000, activation = activation,input_dim = input_dims))
    feature_extractor.add(BatchNormalization())
    feature_extractor.add(Dense(5000, activation = activation))
    feature_extractor.add(BatchNormalization())
    feature_extractor.add(Dropout(0.3))
    feature_extractor.add(Dense(2500, activation = activation))
    feature_extractor.add(BatchNormalization())
    feature_extractor.add(Dropout(0.3))
    feature_extractor.add(Dense(1500, activation = activation))
    feature_extractor.add(BatchNormalization())
    feature_extractor.add(Dense(750, activation = activation,name='750_layer'))
    feature_extractor.add(BatchNormalization())
    feature_extractor.add(Dense(500, activation = activation,name='500_layer'))
    
    #feature_extractor.add(BatchNormalization())
    #Add layers for deep learning prediction
    x = feature_extractor.output 
    x = Dense(250, activation = activation)(x)
    prediction_layer = Dense(num_classes, activation = 'softmax')(x)
    model = Model(inputs=feature_extractor.input, outputs=prediction_layer)
    print('Summary of the model :')
    model.summary()
    
    return feature_extractor, model

### >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>. DEMO <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<        DCNN
# def CNN_demo():
    
#     num_classes = 10
#     input_shape = (32, 32, 3)
#     learning_rate = 0.001
#     batch_size = 265
#     hidden_units = 512
#     projection_units = 128
#     num_epochs = 5
#     dropout_rate = 0.5
#     temperature = 0.05
    
#     encoder_CNN = create_encoder_CNN(input_shape)
#     classifier_CNN = create_classifier_CNN(input_shape, encoder_CNN, hidden_units, num_classes, dropout_rate, learning_rate)
#     classifier_CNN.summary()
    
#     history = classifier_CNN.fit(x=x_train, y=y_train, batch_size=batch_size, epochs=num_epochs)
#     accuracy = classifier_CNN.evaluate(x_test, y_test)[1]
#     print(f"Test accuracy: {round(accuracy * 100, 2)}%")



class SupervisedContrastiveLoss(keras.losses.Loss):
    def __init__(self, temperature=1, name=None):
        super().__init__(name=name)
        self.temperature = temperature

    def __call__(self, labels, feature_vectors, sample_weight=None):
        # Normalize feature vectors
        feature_vectors_normalized = tf.math.l2_normalize(feature_vectors, axis=1)
        # Compute logits
        logits = tf.divide(
            tf.matmul(
                feature_vectors_normalized, tf.transpose(feature_vectors_normalized)
            ),
            self.temperature,
        )
        return tfa.losses.npairs_loss(tf.squeeze(labels), logits)


def add_projection_head(input_shape,encoder,projection_units):
    inputs = keras.Input(shape=input_shape)
    features = create_encoder_CNN(inputs)
    outputs = layers.Dense(projection_units, activation="relu")(features)
    model = keras.Model(
        inputs=inputs, outputs=outputs, name="cifar-encoder_with_projection-head"
    )
    return model

### >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>. DEMO CL <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<        DCNN
# def training_model_with_CL(learning_rate,temperature):
# #     num_classes = 10
# #     input_shape = (32, 32, 3)
# #     learning_rate = 0.001
# #     batch_size = 265
# #     hidden_units = 512
# #     projection_units = 128
# #     num_epochs = 5
# #     dropout_rate = 0.5
# #     temperature = 0.05
#     encoder = create_encoder_CNN()
    
#     encoder_with_projection_head = add_projection_head(encoder)
#     encoder_with_projection_head.compile(
#         optimizer=keras.optimizers.Adam(learning_rate),
#         loss=SupervisedContrastiveLoss(temperature),
#     )
    
#     encoder_with_projection_head.summary()
    
#     history = encoder_with_projection_head.fit(
#         x=x_train, y=y_train, batch_size=batch_size, epochs=num_epochs
#     )
    
    
#     # Train the classifier with the frozen encoder
#     classifier = create_classifier_CNN(encoder, trainable=False)
#     history = classifier.fit(x=x_train, y=y_train, batch_size=batch_size, epochs=num_epochs)
#     accuracy = classifier.evaluate(x_test, y_test)[1]
#     print(f"Test accuracy: {round(accuracy * 100, 2)}%")



def create_encoder_DNN(input_shape):
    my_reg = regularizers.l1(10e-8)
    dropout_rate = 0.5
    #num_classes = num_classes
    activation = 'relu'
    
    #model = Sequential()
    
    #input_layer = tf.keras.Input(shape=input_shape)
    
    x = tf.keras.layers.Dense(20000,activation = activation, name='20K_layer')(input_shape)
    x = tf.keras.layers.Dense(10000,activation = activation, name='10K_layer')(x)
    x = tf.keras.layers.Dense(5000,activation = activation,name='5K_layer')(x)
    x = tf.keras.layers.Dense(1000,activation = activation, name='1K_layer')(x)
    x = tf.keras.layers.Dense(500,activation = activation, name='500_layer')(x)

    # model.add(Dense(20000, activation = activation,input_dim = input_shape, name='20K_layer'))
    # #feature_extractor.add(BatchNormalization())
    
    # model.add(Dense(10000, activation = activation,name='10K_layer'))
    # #feature_extractor.add(BatchNormalization())
    # #feature_extractor.add(Dropout(dropout_rate))
    
    # model.add(Dense(5000, activation = activation,name='5K_layer'))
    # #feature_extractor.add(BatchNormalization())
    # #feature_extractor.add(Dropout(dropout_rate))
    
    # model.add(Dense(1000, activation = activation,name='1K_layer'))
    # #feature_extractor.add(BatchNormalization())
    # #feature_extractor.add(Dropout(dropout_rate))
    
    # model.add(Dense(500, activation = activation,name='500_layer'))
    #feature_extractor.add(BatchNormalization())
    model = tf.keras.Model(inputs=[input_shape], outputs=[x])
    
    return model

def create_classifier_DNN(encoder, hidden_units, num_classes, dropout_rate, learning_rate, trainable=True):

    for layer in encoder.layers:
        layer.trainable = trainable

    #inputs = keras.Input(shape=input_shape)
    features = encoder.outputs
    features = layers.Dropout(dropout_rate)(features)
    features = layers.Dense(hidden_units, activation="relu",name='200_layer')(features)
    features = layers.Dropout(dropout_rate)(features)
    outputs = layers.Dense(num_classes, activation="softmax")(features)

    model = keras.Model(inputs=encoder.inputs, outputs=outputs, name="DNN-classifier")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate),
        loss=keras.losses.SparseCategoricalCrossentropy(),
        metrics=[keras.metrics.SparseCategoricalAccuracy()],
    )
    return model

def add_projection_head_DNN(encoder,projection_units):
    #inputs = keras.Input(shape=input_shape)
    features = encoder.outputs
    outputs = layers.Dense(projection_units, activation="relu", name='projection_units')(features)
    # model = keras.Model(
    #     inputs=inputs, outputs=outputs, name="DNAM-encoder_with_projection-head"
    # )
    model =  keras.Model(inputs=encoder.input, outputs=outputs,name="DNAM-encoder_with_projection-head")
    
    return model

### >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>. DEMO CL <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<        DNN


# def training_model_with_CL(learning_rate,temperature):
#     num_classes = 10
#     input_shape = 50000
#     learning_rate = 0.001
#     batch_size = 265
#     hidden_units = 512
#     projection_units = 128
#     num_epochs = 5
#     dropout_rate = 0.5
#     temperature = 0.05
#     encoder = create_encoder_DNN()
    
#     encoder_with_projection_head_DNN = add_projection_head_DNN(input_shape,encoder,projection_units)
#     encoder_with_projection_head_DNN.compile(
#         optimizer=keras.optimizers.Adam(learning_rate),
#         loss=SupervisedContrastiveLoss(temperature),
#     )
    
#     encoder_with_projection_head_DNN.summary()
    
#     history = encoder_with_projection_head.fit(
#         x=x_train, y=y_train, batch_size=batch_size, epochs=num_epochs
#     )
    
    
#     # Train the classifier with the frozen encoder
#     #classifier = create_classifier_CNN(encoder, trainable=False)
#     classifier = create_classifier_DNN(input_shape, encoder, hidden_units, num_classes, dropout_rate, learning_rate, trainable=True)
#     history = classifier.fit(x=x_train, y=y_train, batch_size=batch_size, epochs=num_epochs)
#     accuracy = classifier.evaluate(x_test, y_test)[1]
#     print(f"Test accuracy: {round(accuracy * 100, 2)}%")



def main():
    print("Hello World!")
    
    input_dims = 19962
    num_classes = 3
    
    num_classes = 10
    input_shape = 250
    learning_rate = 0.001
    batch_size = 265
    hidden_units = 128
    projection_units = 64
    num_epochs = 5
    dropout_rate = 0.5
    temperature = 0.05

    encoder, classifier_initial_DNN = encoder_model(input_dims, num_classes)
    classifier_DNN = create_classifier_DNN(input_shape, encoder, hidden_units, num_classes, dropout_rate, learning_rate, trainable=True)

    encoder_with_projection_head_DNN = add_projection_head_DNN(encoder,projection_units)
    encoder_with_projection_head_DNN.compile(
         optimizer=keras.optimizers.Adam(learning_rate),
         loss=SupervisedContrastiveLoss(temperature),
     )
    
    encoder_with_projection_head_DNN.summary()
    
    history = encoder_with_projection_head_DNN.fit(
         x=x_train, y=y_train, batch_size=batch_size, epochs=num_epochs
     )
    
    
#     # Train the classifier with the frozen encoder
#     #classifier = create_classifier_CNN(encoder, trainable=False)
#     classifier = create_classifier_DNN(input_shape, encoder, hidden_units, num_classes, dropout_rate, learning_rate, trainable=True)
#     history = classifier.fit(x=x_train, y=y_train, batch_size=batch_size, epochs=num_epochs)
#     accuracy = classifier.evaluate(x_test, y_test)[1]
#     print(f"Test accuracy: {round(accuracy * 100, 2)}%")


if __name__ == "__main__":
    main()
    
    
    