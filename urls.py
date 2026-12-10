#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Nov 27 09:23:38 2025

@author: malom
"""

# ============================================================================
# File: ml_module/urls.py
# URL Routing for ML Module

from django.urls import path
from .views import (
    DatasetUploadView, DatasetPreprocessView, DatasetListView,
    ModelTrainingView, ModelPredictionView, ModelEvaluationView, ModelListView
)

app_name = 'ml_module'

urlpatterns = [
    # Dataset endpoints
    path('datasets/', DatasetListView.as_view(), name='dataset-list'),
    path('datasets/upload/', DatasetUploadView.as_view(), name='dataset-upload'),
    path('datasets/<int:dataset_id>/preprocess/', DatasetPreprocessView.as_view(), 
         name='dataset-preprocess'),
    
    # Model endpoints
    path('models/', ModelListView.as_view(), name='model-list'),
    path('models/train/', ModelTrainingView.as_view(), name='model-train'),
    path('models/<int:model_id>/predict/', ModelPredictionView.as_view(), 
         name='model-predict'),
    path('models/<int:model_id>/evaluate/', ModelEvaluationView.as_view(), 
         name='model-evaluate'),
]
