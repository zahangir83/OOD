#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Oct  9 12:14:22 2020

@author: malom
"""
import numpy as np
import os

import pandas as pd

from sklearn.metrics import precision_recall_curve
from sklearn.metrics import f1_score
from sklearn.metrics import auc
from matplotlib import pyplot

from sklearn.metrics import roc_curve
from sklearn.metrics import roc_auc_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

import json
from json import JSONEncoder


class NumpyArrayEncoder(JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return JSONEncoder.default(self, obj)
    

def Find_Optimal_Cutoff(target, predicted):
    """ Find the optimal probability cutoff point for a classification model related to event rate
    Parameters
    ----------
    target : Matrix with dependent or target data, where rows are observations
    predicted : Matrix with predicted data, where rows are observations
    Returns
    -------     
    list type, with optimal cutoff value
        
    """
    fpr, tpr, threshold = roc_curve(target, predicted)
    i = np.arange(len(tpr)) 
    roc = pd.DataFrame({'tf' : pd.Series(tpr-(1-fpr), index=i), 'threshold' : pd.Series(threshold, index=i)})
    roc_t = roc.iloc[(roc.tf-0).abs().argsort()[:1]]

    return list(roc_t['threshold']) 



def plot_precision_recall_curve(y_test, y_pred, logs_saving_path, tags):
    
    
    lr_precision, lr_recall, _ = precision_recall_curve(y_test, y_pred)
    lr_f1, lr_auc = f1_score(y_test, y_pred), auc(lr_recall, lr_precision)
    
    # plot the precision-recall curves
    no_skill = len(y_test[y_test==1]) / len(y_test)
    pyplot.plot([0, 1], [no_skill, no_skill], linestyle='--', label='No Skill')
    pyplot.plot(lr_recall, lr_precision, marker='.', label='Logistic')
    # axis labels
    pyplot.xlabel('Recall')
    pyplot.ylabel('Precision')
    # show the legend
    pyplot.legend()
    # show the plot
    pyplot.show()
    
    plt_name = tags+'_precision_recall_curve.png'
    plt_saving_path = os.join_path(logs_saving_path,plt_name)
    
    pyplot.savefig(plt_saving_path, dpi = 400)
    
    
def plot_ROC_curve(y_test, y_pred, logs_saving_path, tags):
    
    
    # generate a no skill prediction (majority class)
    ns_probs = [0 for _ in range(len(y_test))]
    # keep probabilities for the positive outcome only
    lr_probs = y_pred[:, 1]
    # calculate scores
    ns_auc = roc_auc_score(y_test, ns_probs)
    lr_auc = roc_auc_score(y_test, lr_probs)
    # summarize scores
    print('No Skill: ROC AUC=%.3f' % (ns_auc))
    print('Logistic: ROC AUC=%.3f' % (lr_auc))
    # calculate roc curves
    ns_fpr, ns_tpr, _ = roc_curve(y_test, ns_probs)
    lr_fpr, lr_tpr, _ = roc_curve(y_test, lr_probs)
    # plot the roc curve for the model
    pyplot.plot(ns_fpr, ns_tpr, linestyle='--', label='No Skill')
    pyplot.plot(lr_fpr, lr_tpr, marker='.', label='Logistic')
    # axis labels
    pyplot.xlabel('False Positive Rate')
    pyplot.ylabel('True Positive Rate')
    # show the legend
    pyplot.legend()
    # show the plot
    pyplot.show()
    
    plt_name = tags+'_ROC_curve.png'
    plt_saving_path = os.join_path(logs_saving_path,plt_name)
    
    pyplot.savefig(plt_saving_path, dpi = 400)
    
    
def performance_summary(y_test, y_pred,logs_saving_path, tags):
    
    #importing confusion matrix

    confusion = confusion_matrix(y_test, y_pred)
    print('Confusion Matrix\n')
    print(confusion)
    
    #importing accuracy_score, precision_score, recall_score, f1_score

    print('\nAccuracy: {:.2f}\n'.format(accuracy_score(y_test, y_pred)))
    
    print('Micro Precision: {:.2f}'.format(precision_score(y_test, y_pred, average='micro')))
    print('Micro Recall: {:.2f}'.format(recall_score(y_test, y_pred, average='micro')))
    print('Micro F1-score: {:.2f}\n'.format(f1_score(y_test, y_pred, average='micro')))
    
    print('Macro Precision: {:.2f}'.format(precision_score(y_test, y_pred, average='macro')))
    print('Macro Recall: {:.2f}'.format(recall_score(y_test, y_pred, average='macro')))
    print('Macro F1-score: {:.2f}\n'.format(f1_score(y_test, y_pred, average='macro')))
    
    print('Weighted Precision: {:.2f}'.format(precision_score(y_test, y_pred, average='weighted')))
    print('Weighted Recall: {:.2f}'.format(recall_score(y_test, y_pred, average='weighted')))
    print('Weighted F1-score: {:.2f}'.format(f1_score(y_test, y_pred, average='weighted')))
    
    from sklearn.metrics import classification_report
    print('\nClassification Report\n')
    print(classification_report(y_test, y_pred, target_names=['Class 1', 'Class 2', 'Class 3']))
    
    performance_log = {}
    
    performance_log["Accuracy"] = accuracy_score(y_test, y_pred)
    performance_log["Micro Precision: "] = precision_score(y_test, y_pred, average='micro')
    performance_log["Micro Recall:"] = recall_score(y_test, y_pred, average='micro')
    performance_log["Micro F1-score:"] = f1_score(y_test, y_pred, average='micro')
        
    performance_log["Macro Precision: "] = precision_score(y_test, y_pred, average='macro')
    performance_log["Macro Recall:"] = recall_score(y_test, y_pred, average='macro')
    performance_log["Macro F1-score:"] = f1_score(y_test, y_pred, average='macro')  
    
    performance_log["Weighted Precision: "] = precision_score(y_test, y_pred, average='weighted')
    performance_log["Weighted Recall:"] = recall_score(y_test, y_pred, average='weighted')
    performance_log["Weighted F1-score:"] = f1_score(y_test, y_pred, average='weighted')
    
     
    #database_log_list = database_log.tolist()
    # make experimental log saving path...
    #pdb.set_trace()
    pm_saving_path = os.path.join(logs_saving_path,tags+'_performance_logs.json')
    with open(pm_saving_path, 'w') as file_path:
        json.dump(performance_log, file_path, cls=NumpyArrayEncoder)  
        
    

