"""
Decision Tree (Gini Impurity)

Recursive decision tree implementation using Gini index
for feature selection and stopping criteria based on
class purity and feature exhaustion.

Author: Shanoya Henry
"""

import treeplot as treeplot

def loadDataSet(filepath):
    '''
    Returns
    -----------------
    data: 2-D list
        each row is the feature and label of one instance
    featNames: 1-D list
        feature names
    '''
    data=[]
    featNames = None
    fr = open(filepath)
    for (i,line) in enumerate(fr.readlines()):
        array=line.strip().split(',')
        if i == 0:
            featNames = array[:-1]
        else:
            data.append(array)
    return data, featNames


def splitData(dataSet, axis, value):
    '''
    Split the dataset based on the given axis and feature value

    Parameters
    -----------------
    dataSet: 2-D list
        [n_sampels, m_features + 1]
        the last column is class label
    axis: int 
        index of which feature to split on
    value: string
        the feature value to split on

    Returns
    ------------------
    subset: 2-D list 
        the subset of data by selecting the instances that have the given feature value
        and removing the given feature columns
    '''
    subset = []
    for instance in dataSet:
        if instance[axis] == value:    # if contains the given feature value
            reducedVec = instance[:axis] + instance[axis+1:] # remove the given axis
            subset.append(reducedVec)
    return subset



def giniIndex(dataSet):
    '''
    Calculate the Gini index for a dataset
    
    Parameters
    -----------------
    dataSet: 2-D list
        [n_sampels, m_features + 1]
        the last column is class label
        
    Returns
    ------------------
    gini: float
        Gini index value
    '''
    # Total number of instances
    totalInstances = len(dataSet)
    if totalInstances == 0:
        return 0
        
    # Count occurrences of each class label
    labelCounts = {}
    for instance in dataSet:
        label = instance[-1]
        labelCounts[label] = labelCounts.get(label, 0) + 1
    
    # Calculate Gini index
    gini = 1.0
    for label in labelCounts:
        prob = labelCounts[label] / totalInstances
        gini -= prob * prob
        
    return gini

#chooseBestFeature(dataset)
#	 for each feature ￼ in the dataset
#	    calculate gini index on dataset
#       for each ￼ of the feature
#              subset = splitData(dataset, ￼, ￼)
#              calculate gini index on the subset
#       calculate Gain for feature ￼
#   Find the bestGain and the corresponding feature id
def chooseBestFeature(dataSet):
    '''
    choose best feature to split based on Gini index
    
    Parameters
    -----------------
    dataSet: 2-D list
        [n_sampels, m_features + 1]
        the last column is class label

    Returns
    ------------------
    bestFeatId: int
        index of the best feature
    '''
    #TODO
    # Extract labels (last column)
    numFeatures = len(dataSet[0]) - 1  # Number of features (excluding class label)
    baseGini = giniIndex(dataSet)      # Gini index of the current dataset
    bestGain = 0.0                     # Best Gini gain
    bestFeatId = -1                    # ID of the feature with the best Gini gain
    
    # For each feature
    for i in range(numFeatures):
        # Get all unique values of the feature
        featureValues = set([row[i] for row in dataSet])
        
        # Calculate weighted Gini index for the feature
        newGini = 0.0
        for value in featureValues:
            subset = splitData(dataSet, i, value)
            prob = len(subset) / float(len(dataSet))
            newGini += prob * giniIndex(subset)
        
        # Calculate Gini gain
        gain = baseGini - newGini
        
        # Update best feature if this one is better
        if gain > bestGain:
            bestGain = gain
            bestFeatId = i
    
    return bestFeatId


#stopCriteria(dataset)
#	assignedLabel = None
#	if all class labels are the same
#		assignedLabel = label
#	else if no more features to split
#		assignedLabel = majority(labels)

def stopCriteria(dataSet):
    '''
    Criteria to stop splitting: 
    1) if all the classe labels are the same, then return the class label;
    2) if there are no more features to split, then return the majority label of the subset.

    Parameters
    -----------------
    dataSet: 2-D list
        [n_sampels, m_features + 1]
        the last column is class label

    Returns
    ------------------
    assignedLabel: string
        if satisfying stop criteria, assignedLabel is the assigned class label;
        else, assignedLabel is None 
    '''
    assignedLabel = None
    # TODO
    
    # Extract labels (last column)
    labels = [row[-1] for row in dataSet]
    
    # Check if all class labels are the same
    if labels.count(labels[0]) == len(labels):
        assignedLabel = labels[0]
        
    # Check if no more features to split (only the class label column remains)
    elif len(dataSet[0]) == 1:
        assignedLabel = majority(labels)

    return assignedLabel

def majority(labels):
    '''
    Find the majority class label
    
    Parameters
    -----------------
    labels: list
        list of class labels
        
    Returns
    ------------------
    majorityLabel: 
        the majority class label
    '''
    labelCount = {}
    for label in labels:
        labelCount[label] = labelCount.get(label, 0) + 1
    return max(labelCount, key=labelCount.get)


def buildTree(dataSet, featNames):
    '''
    Build the decision tree

    Parameters
    -----------------
    dataSet: 2-D list
        [n'_sampels, m'_features + 1]
        the last column is class label

    Returns
    ------------------
        myTree: nested dictionary
    '''
    assignedLabel = stopCriteria(dataSet)
    if assignedLabel:
        return assignedLabel

    bestFeatId = chooseBestFeature(dataSet)
    bestFeatName = featNames[bestFeatId]

    myTree = {bestFeatName:{}}
    subFeatName = featNames[:]
    del(subFeatName[bestFeatId])
    featValues = [d[bestFeatId] for d in dataSet]
    uniqueVals = list(set(featValues))
    for value in uniqueVals:
        myTree[bestFeatName][value] = buildTree(splitData(dataSet, bestFeatId, value), subFeatName)
    
    return myTree



if __name__ == "__main__":
    data, featNames = loadDataSet('car.csv')
    dtTree = buildTree(data, featNames)
    # print (dtTree) 
    treeplot.createPlot(dtTree)
    