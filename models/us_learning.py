#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Oct  2 15:02:00 2020

@author: malom
"""
import numpy as np
from numpy import unique
from numpy import where

import matplotlib.pyplot as plt
from matplotlib import pyplot
import tensorflow as tf
import time
import os
import json
import pdb
import seaborn as sns
# creat model here ...
# performance matricses..

#Confusion Matrix - verify accuracy of each class
from sklearn import metrics
from sklearn.metrics import confusion_matrix
from sklearn.ensemble import RandomForestClassifier
import umap
import pandas as pd
import sklearn.cluster as cluster
from sklearn.metrics import adjusted_rand_score, adjusted_mutual_info_score
from sklearn.mixture import GaussianMixture

from sklearn.metrics import silhouette_score
from sklearn.datasets import fetch_mldata
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE


# function returns WSS score for k values from 1 to kmax
def calculate_WSS(data, kmax):
  sse = []
  for k in range(1, kmax+1):
    kmeans = cluster.KMeans(n_clusters = k).fit(data)
    centroids = kmeans.cluster_centers_
    pred_clusters = kmeans.predict(data)
    curr_sse = 0
    
    # calculate square of Euclidean distance of each point from its cluster center and add to current WSS
    for i in range(len(data)):
      curr_center = centroids[pred_clusters[i]]
      curr_sse += (data[i, 0] - curr_center[0]) ** 2 + (data[i, 1] - curr_center[1]) ** 2
      
    sse.append(curr_sse)
  return sse


def UMAP_embedding(data,num_components):

    time_start = time.time()
    
    clusterable_embedding = umap.UMAP(
        n_neighbors=30,
        min_dist=0.0,
        n_components=num_components,
        random_state=42,
    ).fit_transform(data)
    
    time_end = time.time()
    total_time = time_start - time_end
    print('t-SNE done! Time elapsed: {} seconds'.format(total_time))
    return clusterable_embedding,total_time


#T-Distributed Stochastic Neighbouring Entities (t-SNE)
def tSNE_embedding(data,num_components):
    
    time_start = time.time()
    tsne = TSNE(n_components=num_components, verbose=1, perplexity=40, n_iter=300)
    tsne_results = tsne.fit_transform(data)   
    time_end = time.time()
    total_time = time_start - time_end
    print('t-SNE done! Time elapsed: {} seconds'.format(total_time))
    
    return tsne_results,total_time

def PCA_feature_embedding(data,num_pca_omponents):
    
    pca = PCA(n_components=num_pca_omponents)
    pca_result = pca.fit_transform(data)
    #df['pca-one'] = pca_result[:,0]
    #df['pca-two'] = pca_result[:,1] 
    #df['pca-three'] = pca_result[:,2]
    print('Explained variation per principal component: {}'.format(pca.explained_variance_ratio_))   
    #pca_result_3compn = pca_result
    
    return pca_result

def plot_embedded_features(clusterable_embedding,test_labels,cluster_nums, plot_saving_path):
    target = np.array(test_labels)
    plt.scatter(clusterable_embedding[:, 0], clusterable_embedding[:, 1],
                c=target, s=0.1, cmap='Spectral');

    plt.gca().set_aspect('equal', 'datalim')
    plt.colorbar(boundaries=(np.arange(cluster_nums+1)+1)-0.5).set_ticks(np.arange(cluster_nums)+1)
    plt.title('UMAP projection of the DNA_Methylation training dataset', fontsize=10)
    plt.savefig(plot_saving_path)    
    return 0


# Calculate the Within-Cluster-Sum of Squared Errors (WSS) for different values of k
def WSS_and_plot(x_test,cluster_nums,plot_saving_path):    
    kmax =cluster_nums
    wss_err = calculate_WSS(x_test, kmax)
    K = range(1,kmax+1)
    plt.figure()
    plt.plot(K, wss_err, 'bx-')
    plt.xlabel('k')
    plt.ylabel('WSS')
    plt.title('The WSS for different values of k for testing')
    #plt.show()  
    plt.savefig(plot_saving_path) #, 380dpi)



def silhouette_score_calclator(x_test, num_clusters):
    sil_score = []
    kmax = num_clusters
    
    #K = range(1,num_clusters+1)
    # dissimilarity would not be defined for a single cluster, thus, minimum number of clusters should be 2
    for k in range(1, kmax+1):
      kmeans = cluster.KMeans(n_clusters = k).fit(x_test)
      labels = kmeans.labels_
      sil_score.append(silhouette_score(x_test, labels, metric = 'euclidean'))
      
    return sil_score



#1X# plot with matplotlib....

# plt.figure(figsize=(16,4))
# ax1 = plt.subplot(1, 3, 1)
# sns.scatterplot(
#     x="pca-one", y="pca-two",
#     hue="y",
#     palette=sns.color_palette("hls", 10),
#     data=df_subset,
#     legend="full",
#     alpha=0.3,
#     ax=ax1
# )
# ax2 = plt.subplot(1, 3, 2)
# sns.scatterplot(
#     x="tsne-2d-one", y="tsne-2d-two",
#     hue="y",
#     palette=sns.color_palette("hls", 10),
#     data=df_subset,
#     legend="full",
#     alpha=0.3,
#     ax=ax2
# )
# ax3 = plt.subplot(1, 3, 3)
# sns.scatterplot(
#     x="tsne-pca50-one", y="tsne-pca50-two",
#     hue="y",
#     palette=sns.color_palette("hls", 10),
#     data=df_subset,
#     legend="full",
#     alpha=0.3,
#     ax=ax3
# )


