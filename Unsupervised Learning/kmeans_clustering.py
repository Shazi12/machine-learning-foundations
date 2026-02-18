"""
K-Means Clustering Algorithm

Unsupervised learning algorithm using Euclidean distance
for cluster assignment and centroid recomputation.

Author: Shanoya Henry
"""

# coding: utf-8

import sys
from matplotlib import pyplot as plt
import numpy as np
import copy
import csv


def loadDataSet(fileName):      #general function to parse tab -delimited floats
    dataMat = []                #assume last column is target value
    fr = open(fileName)
    for line in fr.readlines():
        curLine = line.strip().split(',')
        fltLine = list(map(float,curLine)) #map all elements to float()
        dataMat.append(fltLine)
    return np.array(dataMat)


def loadCenterSet(fileName):      #general function to parse tab -delimited floats
    centerMat = []                #assume last column is target value
    fr = open(fileName)
    for line in fr.readlines():
        curLine = line.strip().split(',')
        fltLine = list(map(float,curLine)) #map all elements to float()
        centerMat.append(fltLine)
    return np.array(centerMat)


def assignCluster(dataSet, k, centroids):
    '''For each data point, assign it to the closest centroid
    Inputs:
        dataSet: each row represents an observation and 
                 each column represents an attribute
        k:  number of clusters
        centroids: initial centroids or centroids of last iteration
    Output:
        clusterAssment: list
            assigned cluster id for each data point
    '''
    #TODO
    m = dataSet.shape[0]  # number of data points
    clusterAssment = [0] * m  # initialize cluster assignment list
    
    for i in range(m):
        min_dist = float('inf')  # initialize minimum distance to infinity
        min_index = -1  # initialize index of closest centroid
        
        # Calculate distance to each centroid
        for j in range(k):
            # Euclidean distance calculation
            distance = np.sqrt(np.sum(np.power(dataSet[i, :] - centroids[j, :], 2)))
            
            # Update minimum distance and corresponding centroid index
            if distance < min_dist:
                min_dist = distance
                min_index = j
        
        # Assign data point to closest cluster 
        clusterAssment[i] = min_index
    
    return clusterAssment


def getCentroid(dataSet, k, clusterAssment):
    '''recalculate centroids
    Input: 
        dataSet: each row represents an observation and 
            each column represents an attribute
        k:  number of clusters
        clusterAssment: list
            assigned cluster id for each data point
    Output:
        centroids: cluster centroids
    '''
    
    #TODO
    n = dataSet.shape[1]  # number of attributes
    centroids = np.zeros((k, n))  # initialize centroids matrix
    
    # For each cluster, calculate the mean of all points in that cluster
    for i in range(k):
        # Get indices of all points in current cluster
        indices = [j for j, cluster in enumerate(clusterAssment) if cluster == i]
        
        # Skip empty clusters
        if len(indices) == 0:
            continue
        
        # Calculate mean of points in current cluster for each feature
        cluster_data = dataSet[indices, :]
        centroids[i, :] = np.mean(cluster_data, axis=0)
    
    return centroids


def kMeans(dataSet, T, k, centroids):
    '''
    Input:
        dataSet: each row represents an observation and 
                each column represents an attribute
        T:  number of iterations
        k:  number of clusters
        centroids: initial centroids
    Output:
        centroids: final cluster centroids
        clusterAssment: list
            assigned cluster id for each data point
    '''
    clusterAssment = [0] * len(dataSet)
    pre_clusters  = [1] * len(dataSet)

    i=1
    while i < T and list(pre_clusters) != list(clusterAssment):
        pre_clusters = copy.deepcopy(clusterAssment) 
        clusterAssment = assignCluster(dataSet, k, centroids )
        centroids      = getCentroid(dataSet, k, clusterAssment)
        i=i+1

    return centroids, clusterAssment


def saveData(save_filename, data, clusterAssment):
    clusterAssment = np.array(clusterAssment, dtype = object)[:,None]
    data_cluster = np.concatenate((data, clusterAssment), 1)
    data_cluster = data_cluster.tolist()

    with open(save_filename, 'w', newline = '') as f:
        writer = csv.writer(f)
        writer.writerows(data_cluster)
    f.close()


if __name__ == '__main__':
    if len(sys.argv) == 4:
        data_filename = sys.argv[1]
        centroid_filename = sys.argv[2]
        k = int(sys.argv[3])
    else:
        data_filename = 'Iris.csv'
        centroid_filename = 'Iris_Initial_Centroids.csv'
        k = 3

    save_filename = data_filename.replace('.csv', '_kmeans_cluster.csv')

    data = loadDataSet(data_filename)
    centroids = loadCenterSet(centroid_filename)
    centroids, clusterAssment = kMeans(data, 7, k, centroids )
    print(centroids)
    saveData(save_filename, data, clusterAssment)


    ### Example: python kmeans_template.py Iris.csv Iris_Initial_Centroids.csv