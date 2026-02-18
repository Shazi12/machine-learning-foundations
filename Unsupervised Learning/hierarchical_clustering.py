"""
Agglomerative Hierarchical Clustering (MIN Linkage)

Implements bottom-up clustering using distance matrix updates
and minimum linkage criteria.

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


def merge_cluster(distance_matrix, cluster_candidate, T):
    ''' Merge two closest clusters according to min distances
    1. Find the smallest entry in the distance matrix—suppose the entry 
        is i-th row and j-th column
    2. Merge the clusters that correspond to the i-th row and j-th column 
        of the distance matrix as a new cluster with index T

    Parameters:
    ------------
    distance_matrix : 2-D array
        distance matrix
    cluster_candidate : dictionary
        key is the cluster id, value is point ids in the cluster
    T: int
        current cluster index

    Returns:
    ------------
    cluster_candidate: dictionary
        upadted cluster dictionary after merging two clusters
        key is the cluster id, value is point ids in the cluster
    merge_list : list of tuples
        records the two old clusters' id and points that have just been merged.
        [(cluster_one_id, point_ids_in_cluster_one), 
         (cluster_two_id, point_ids_in_cluster_two)]
    '''
    merge_list = []
    
    # Find the smallest distance in the distance matrix
    min_distance = float('inf')
    min_i, min_j = -1, -1
    
    # Get all current cluster IDs
    cluster_ids = list(cluster_candidate.keys())
    
    # Find the minimum distance
    for i in range(distance_matrix.shape[0]):
        for j in range(distance_matrix.shape[1]):
            if distance_matrix[i, j] < min_distance:
                min_distance = distance_matrix[i, j]
                min_i, min_j = i, j
    
    # Get the cluster IDs corresponding to the minimum distance
    cluster_one_id = cluster_ids[min_i]
    cluster_two_id = cluster_ids[min_j]
    
    # Get the points in each cluster
    points_one = cluster_candidate[cluster_one_id]
    points_two = cluster_candidate[cluster_two_id]
    
    # Record the merged clusters
    merge_list.append((cluster_one_id, points_one))
    merge_list.append((cluster_two_id, points_two))
    
    # Create a new cluster by merging the two clusters
    cluster_candidate[T] = points_one + points_two
    
    # Remove the old clusters
    del cluster_candidate[cluster_one_id]
    del cluster_candidate[cluster_two_id]
    
    return cluster_candidate, merge_list


def update_distance(distance_matrix, cluster_candidate, merge_list):
    ''' Update the distantce matrix
    
    Parameters:
    ------------
    distance_matrix : 2-D array
        distance matrix
    cluster_candidate : dictionary
        key is the updated cluster id, value is a list of point ids in the cluster
    merge_list : list of tuples
        records the two old clusters' id and points that have just been merged.
        [(cluster_one_id, point_ids_in_cluster_one), 
         (cluster_two_id, point_ids_in_cluster_two)]

    Returns:
    ------------
    distance_matrix: 2-D array
        updated distance matrix       
    '''
    
    # TODO
    # Get all current cluster IDs (after merging)
    current_cluster_ids = list(cluster_candidate.keys())
    
    # Get the IDs of the two merged clusters
    merged_cluster_id1 = merge_list[0][0]
    merged_cluster_id2 = merge_list[1][0]
    
    # Create a list of all cluster IDs before merging
    old_cluster_ids = current_cluster_ids.copy()
    new_cluster_id = max(current_cluster_ids)
    old_cluster_ids.remove(new_cluster_id)
    old_cluster_ids.extend([merged_cluster_id1, merged_cluster_id2])
    
    # Create a mapping from old cluster IDs to indices in the old distance matrix
    old_id_to_idx = {cluster_id: i for i, cluster_id in enumerate(old_cluster_ids)}
    
    # Create a new distance matrix with size = number of current clusters
    n_current = len(current_cluster_ids)
    new_distance_matrix = np.zeros((n_current, n_current))
    
    # Map current cluster IDs to indices in the new distance matrix
    current_id_to_idx = {cluster_id: i for i, cluster_id in enumerate(current_cluster_ids)}
    
    # Fill in the new distance matrix
    for i, cluster_id_i in enumerate(current_cluster_ids):
        for j, cluster_id_j in enumerate(current_cluster_ids):
            # Skip diagonal elements
            if i == j:
                continue
                
            # If both clusters are old clusters
            if cluster_id_i != new_cluster_id and cluster_id_j != new_cluster_id:
                old_i = old_id_to_idx[cluster_id_i]
                old_j = old_id_to_idx[cluster_id_j]
                new_distance_matrix[i, j] = distance_matrix[old_i, old_j]
            
            # If one of the clusters is the newly merged cluster
            elif cluster_id_i == new_cluster_id and cluster_id_j != new_cluster_id:
                # Get the minimum distance between the other cluster and either of the merged clusters
                old_j = old_id_to_idx[cluster_id_j]
                old_i1 = old_id_to_idx[merged_cluster_id1]
                old_i2 = old_id_to_idx[merged_cluster_id2]
                
                # For MIN linkage, use the minimum distance
                min_dist = min(distance_matrix[old_i1, old_j], distance_matrix[old_i2, old_j])
                new_distance_matrix[i, j] = min_dist
                
            elif cluster_id_i != new_cluster_id and cluster_id_j == new_cluster_id:
                # Same as above but with i and j reversed
                old_i = old_id_to_idx[cluster_id_i]
                old_j1 = old_id_to_idx[merged_cluster_id1]
                old_j2 = old_id_to_idx[merged_cluster_id2]
                
                # For MIN linkage, use the minimum distance
                min_dist = min(distance_matrix[old_i, old_j1], distance_matrix[old_i, old_j2])
                new_distance_matrix[i, j] = min_dist
    
    # Set diagonal elements to a large value
    for i in range(n_current):
        new_distance_matrix[i, i] = 100000
    
    return new_distance_matrix

    

def agglomerative_with_min(data, cluster_number):
    """
    agglomerative clustering algorithm with min link

    Parameters:
    ------------
    data : 2-D array
        each row represents an observation and 
        each column represents an attribute

    cluster_number : int
        number of clusters

    Returns:
    ------------
    clusterAssment: list
        assigned cluster id for each data point
    """
    cluster_candidate = {}
    N = len(data)
    # initialize cluster, each sample is a single cluster at the beginning
    for i in range(N):
        cluster_candidate[i+1] = [i]  #key: cluser id; value: point ids in the cluster

    # initialize distance matrix
    distance_matrix = np.zeros((N,N))
    for i in range(N):
        for j in range(N):
            if j == i: 
                distance_matrix[i,j] = 100000
            else:
                distance_matrix[i,j] = np.sqrt(np.sum((data[i]-data[j])**2))
    
    # hiearchical clustering loop
    T = N + 1 #cluster index
    for i in range(N-cluster_number):
        cluster_candidate, merge_list = merge_cluster(distance_matrix, cluster_candidate, T)
        distance_matrix   = update_distance(distance_matrix, cluster_candidate, merge_list )
        print('%d-th merging: %d, %d, %d'% (i, merge_list[0][0], merge_list[1][0], T))
        T += 1


    # assign new cluster id to each data point 
    clusterAssment = [-1] * N
    for cluster_index, cluster in enumerate(cluster_candidate.values()):
        for c in cluster:
            clusterAssment[c] = cluster_index
    return clusterAssment


def saveData(save_filename, data, clusterAssment):
    clusterAssment = np.array(clusterAssment, dtype = object)[:,None]
    data_cluster = np.concatenate((data, clusterAssment), 1)
    data_cluster = data_cluster.tolist()

    with open(save_filename, 'w', newline = '') as f:
        writer = csv.writer(f)
        writer.writerows(data_cluster)
    f.close()



if __name__ == '__main__':
    if len(sys.argv) == 3:
        data_filename = sys.argv[1]
        cluster_number = int(sys.argv[2])
    else:
        data_filename = 'Example.csv'
        cluster_number = 1

    save_filename = data_filename.replace('.csv', '_hc_cluster.csv')

    data = loadDataSet(data_filename)

    clusterAssment = agglomerative_with_min(data, cluster_number)

    saveData(save_filename, data, clusterAssment)
