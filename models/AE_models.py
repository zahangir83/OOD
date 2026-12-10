#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Oct  2 11:34:30 2020

@author: malom
"""

from __future__ import print_function
import os
import numpy as np
import tensorflow as tf
from tf.keras import backend as K
import matplotlib.pyplot as plt

def plot_latent_space_decoded_results(models,
                 data,
                 batch_size=128,
                 model_name="vae_mnist"):
    """Plots labels and MNIST digits as function of 2-dim latent vector

    # Arguments
        models (tuple): encoder and decoder models
        data (tuple): test data and label
        batch_size (int): prediction batch size
        model_name (string): which model is using this function
    """

    encoder, decoder = models
    x_test, y_test = data
    os.makedirs(model_name, exist_ok=True)

    filename = os.path.join(model_name, "vae_mean.png")
    # display a 2D plot of the digit classes in the latent space
    z_mean, _, _ = encoder.predict(x_test,
                                   batch_size=batch_size)
    plt.figure(figsize=(12, 10))
    plt.scatter(z_mean[:, 0], z_mean[:, 1], c=y_test)
    plt.colorbar()
    plt.xlabel("z[0]")
    plt.ylabel("z[1]")
    plt.savefig(filename)
    plt.show()

    filename = os.path.join(model_name, "digits_over_latent.png")
    # display a 30x30 2D manifold of digits
    n = 30
    digit_size = 28
    figure = np.zeros((digit_size * n, digit_size * n))
    # linearly spaced coordinates corresponding to the 2D plot
    # of digit classes in the latent space
    grid_x = np.linspace(-4, 4, n)
    grid_y = np.linspace(-4, 4, n)[::-1]

    for i, yi in enumerate(grid_y):
        for j, xi in enumerate(grid_x):
            z_sample = np.array([[xi, yi]])
            x_decoded = decoder.predict(z_sample)
            digit = x_decoded[0].reshape(digit_size, digit_size)
            figure[i * digit_size: (i + 1) * digit_size,
                   j * digit_size: (j + 1) * digit_size] = digit

    plt.figure(figsize=(10, 10))
    start_range = digit_size // 2
    end_range = n * digit_size + start_range + 1
    pixel_range = np.arange(start_range, end_range, digit_size)
    sample_range_x = np.round(grid_x, 1)
    sample_range_y = np.round(grid_y, 1)
    plt.xticks(pixel_range, sample_range_x)
    plt.yticks(pixel_range, sample_range_y)
    plt.xlabel("z[0]")
    plt.ylabel("z[1]")
    plt.imshow(figure, cmap='Greys_r')
    plt.savefig(filename)
    plt.show()



def plot_latent_space_result(models, data, batch_size, image_saving_dir):
    """Plots labels and MNIST digits as a function of the 2D latent vector
    # Arguments
        models (tuple): encoder and decoder models
        data (tuple): test data and label
        batch_size (int): prediction batch size
        model_name (string): which model is using this function
    """
    encoder, decoder = models
    x_test, y_test = data
    #os.makedirs(image_saving_dir, exist_ok=True)

    filename = os.path.join(image_saving_dir, "vae_mean.png")
    # display a 2D plot of the digit classes in the latent space
    z_mean, _, _ = encoder.predict(x_test,
                                   batch_size=batch_size)
    plt.figure(figsize=(12, 10))
    plt.scatter(z_mean[:, 0], z_mean[:, 1], c=y_test)
    plt.colorbar()
    plt.xlabel("z[0]")
    plt.ylabel("z[1]")
    plt.savefig(filename)
    plt.show()


def platent_space_representation(models, data, batch_size):
    """Plots labels and MNIST digits as a function of the 2D latent vector
    # Arguments
        models (tuple): encoder and decoder models
        data (tuple): test data and label
        batch_size (int): prediction batch size
        model_name (string): which model is using this function
    """
    encoder, decoder = models
    x_test, y_test = data
    #os.makedirs(image_saving_dir, exist_ok=True)

    #filename = os.path.join(image_saving_dir, "vae_mean.png")
    # display a 2D plot of the digit classes in the latent space
    z_mean, z_var, z = encoder.predict(x_test,batch_size=batch_size)
    #plt.figure(figsize=(12, 10))
    #plt.scatter(z_mean[:, 0], z_mean[:, 1], c=y_test)
    #plt.colorbar()
    #plt.xlabel("z[0]")
    #plt.ylabel("z[1]")
    #plt.savefig(filename)
    #plt.show()
    
    return z_mean, z_var, z 
    

def sampling(args):
    """Reparameterization trick by sampling from an isotropic unit Gaussian.

    # Arguments
        args (tensor): mean and log of variance of Q(z|X)

    # Returns
        z (tensor): sampled latent vector
    """

    z_mean, z_log_var = args
    batch = K.shape(z_mean)[0]
    dim = K.int_shape(z_mean)[1]
    # by default, random_normal has mean = 0 and std = 1.0
    epsilon = K.random_normal(shape=(batch, dim))
    return z_mean + K.exp(0.5 * z_log_var) * epsilon


def vanila_AE_model(input_dim,encoded_dims):
    
    input_shape = (input_dim, )
    encoded_dim_1 = encoded_dims[0]
    encoded_dim_2 = encoded_dims[1]
    latent_dim = encoded_dims[3]
     
    inputs = tf.keras.Input(shape=input_shape, name='encoder_input')
    
    encoding_layer_1 = tf.keras.layers.Dense(encoded_dim_1, activation='relu', kernel_initializer='he_normal')(inputs)
    encoding_layer_2 = tf.keras.layers.Dense(encoded_dim_2, activation='relu', kernel_initializer='he_normal')(encoding_layer_1)
    encoding_layer_3 = tf.keras.layers.Dense(latent_dim, activation='relu', kernel_initializer='he_normal')(encoding_layer_2)
    
    decoding_layer_1 = tf.keras.layers.Dense(encoded_dim_2, activation='relu')(encoding_layer_3)
    decoding_layer_2 = tf.keras.layers.Dense(encoded_dim_1, activation='relu')(decoding_layer_1)
    decoding_layer_3 = tf.keras.layers.Dense(input_dim, activation='sigmoid')(decoding_layer_2)
    
    
    # Instantiate the encoder
    encoder = tf.keras.Model(inputs, encoding_layer_3, name='encoder')
    # Instantiate the autoencoder
    autoencoder = tf.keras.Model(inputs, decoding_layer_3, name='full_autoencoder')
    # Instantiate the autoencoder
    
    # Instantiate the decoder
    #encoded_input = Input(shape=(latent_dim, ))
    #final_ae_layer = autoencoder.layers[-1]
    #decoder = Model(encoded_input, final_ae_layer(encoded_input), name='decoder')
    # Compile the autoencoder
    
    # Give us some insights
    autoencoder.summary()
    encoder.summary()
    #decoder.summary()
    
    return encoder, autoencoder


def variational_AE_model (input_dim,encoded_dims):
    
    input_shape = (input_dim, )
    intermediate_dim_1 = encoded_dims[0]
    intermediate_dim_2 = encoded_dims[1]
    latent_dim = encoded_dims[2]

    
    # VAE model = encoder + decoder
    # build encoder model
    inputs = tf.keras.Input(shape=input_shape, name='encoder_input')
    x = tf.keras.layers.Dense(intermediate_dim_1, activation='relu')(inputs)
    x = tf.keras.layers.Dense(intermediate_dim_2, activation='relu')(x)
    z_mean = tf.keras.layers.Dense(latent_dim, name='z_mean')(x)
    z_log_var = tf.keras.layers.Dense(latent_dim, name='z_log_var')(x)
    
    # use reparameterization trick to push the sampling out as input
    # note that "output_shape" isn't necessary with the TensorFlow backend
    z = tf.keras.layers.Lambda(sampling, output_shape=(latent_dim,), name='z')([z_mean, z_log_var])
    
    # instantiate encoder model
    encoder = tf.keras.Model(inputs, [z_mean, z_log_var, z], name='encoder')
    encoder.summary()
    tf.keras.utils.plot_model(encoder, to_file='vae_mlp_encoder.png', show_shapes=True)
    
    # build decoder model
    latent_inputs = tf.keras.Input(shape=(latent_dim,), name='z_sampling')
    x = tf.keras.layers.Dense(intermediate_dim_2, activation='relu')(latent_inputs)
    x = tf.keras.layers.Dense(intermediate_dim_1, activation='relu')(x)
    outputs = tf.keras.layers.Dense(input_dim, activation='sigmoid')(x)
    
    # instantiate decoder model
    decoder = tf.keras.Model(latent_inputs, outputs, name='decoder')
    decoder.summary()
    tf.keras.utils.plot_model(decoder, to_file='vae_mlp_decoder.png', show_shapes=True)
    
    # instantiate VAE model
    outputs = decoder(encoder(inputs)[2])
    vae = tf.keras.Model(inputs, outputs, name='vae_mlp')
    
    return vae

    