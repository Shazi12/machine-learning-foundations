"""
k-Nearest Neighbors (k-NN) Classifier

Distance-based classification algorithm implemented from scratch.
Includes confusion matrix generation and evaluation metrics
to analyze classification performance across different k values.

Author: Shanoya Henry
"""

import pandas as pd
import numpy as np
import math
import statistics

class kNN:
    def __init__(self):
        self.close_k = None  #list of tuple [distance, class]
        #initalize variables to hold percision  calculation for each class
        self.Setosa_prc = None 
        self.Virginica_prc = None
        self.Versicolor_prc = None
        #initalize variables to hold sensitivty  calculation for each class
        self.Setosa_sen = None 
        self.Virginica_sen = None
        self.Versicolor_sen = None
        #initalize variables to hold the accuracy of of thr prediction
        self.accuracy = None
        
    # randomzied and split the dataset into 80% training and 20% testing data                     
    def parseData(self, filename):
        # reads datafile storing the attributes and their class
        file = pd.read_excel(filename)
        file = file.drop([0])   # remove the second heading row (x1, x2,x3,x4)

        # Normalize all attributes values expect the class column
        x = file.iloc[:,0:4]
        file.iloc[:,0:4] = (x-x.min())/ (x.max() - x.min())

        # shuffle the data row to make them random
        file = file.sample(frac=1).reset_index(drop = True)
        train_size = int(len(file)*.8)
        train = file[0:train_size] # get first 80% of dataset
        test = train = file[train_size:] # gets the remained 20%
        return train, test  #return tuple of trained and test data set


    
    def compute_kNN(self,train_data, X, k):
        close_k = []   #initalized an array to hold the k closest neighbors
        # loop throw the rows and calculated the euldiean distance between the current row and the vector X
        for index, row in train_data.iterrows(): 
            euldiean = math.sqrt(
                (row.iloc[0]-X[0])**2 +
                (row.iloc[1]-X[1])**2 +
                (row.iloc[2]-X[2])**2 + 
                (row.iloc[3]-X[3])**2
            ) 
            close_k.append([euldiean, row.iloc[-1]])  #append the tuple [distance, class] of the current row
            
        close_k.sort(key=lambda x: x[0])     # sort the datapoint distance accumulator the euldiean distance
        close_k = close_k[1:k+1]   # reassign k close_k to the k most neighbor, (index start at 1 because close_k[0] is the datapoint itself)
        majority = [0,0,0]      # initalized the variable majority to track the count of classes the k neighbor belong to
        # loop through close_k to count the class of the datapoint close to X
        for x in close_k:
            if x[1] == 0: majority[0] += 1    #if x[1] or x(class) is 0 increment index 0 of majority 
            elif x[1] == 1: majority[1] += 1  #if x[1] or x(class) is 1 increment index 1 of majority 
            elif x[1] == 2: majority[2] += 1  #if x[1] or x(class) is 2 increment index 2 of majority 

        clas = max(majority)    # find the class of the neighbors that has the highest count
        clas = majority.index(clas)  # reassign the clas to the index of majortiy that has the highest neighbors of that class.
        return clas    # return the predicted class
    
    # Takes a nested list and return all the values of the same index in every list inside the main list (column)
    def get_col(self, nested_list, idx):
        col = [row[idx] for row in nested_list]
        return col
    

    def test(self, testdata, traindata, k):
        confusion_matrix = np.array([[0,0,0],[0,0,0],[0,0,0]])   #initalized the confusion matrix

        #loops through all the rows of the testing data 
        for index, row in testdata.iterrows():   
            x_prediction = self.compute_kNN(traindata, row.iloc[:-1].values, k) #calculate the predicted class of each row using compute_kNN()

            confusion_matrix[row.iloc[-1]][x_prediction] += 1                   #updates the value of the confusion_matrix by using the result 
                                                                                #from compute_kNN() and the actural class as indices
            
        true_prediction = confusion_matrix[0][0] + confusion_matrix[1][1] + confusion_matrix[2][2]  # adds the number of true predction
        self.accuracy = (true_prediction/ len(traindata))             # use the number of true prediction and the size of the testing dataset to calculate accuracy 
        
        # Sensitivity (recall) calculations (assign the kNN() class instance variables to the calculation)
        self.Setosa_sen = confusion_matrix[0][0] / sum(confusion_matrix[0]) if sum(confusion_matrix[0]) != 0 else 0  # use No. of true prediction of Setosa and sum of confusion_matrix row 0 to calculate Setosa sensitivity
        self.Virginica_sen = confusion_matrix[1][1] / sum(confusion_matrix[1]) if sum(confusion_matrix[1]) != 0 else 0   # use No. of true prediction of Virginica and sum of confusion_matrix row 1 to calculate Virginica sensitivity
        self.Versicolor_sen = confusion_matrix[2][2] / sum(confusion_matrix[2]) if sum(confusion_matrix[2]) != 0 else 0  # use No. of true prediction of Versicolor and sum of confusion_matrix row 2 to calculate Versicolor sensitivity

        # Precision calculations (assign the kNN() class instance variables to the calculation)
        self.Setosa_prc = confusion_matrix[0][0] / sum(self.get_col(confusion_matrix, 0)) if sum(self.get_col(confusion_matrix, 0)) != 0 else 0   # use No. of true prediction of Setosa and sum of confusion_matrix column 0 to calculate Setosa sensitivity
        self.Virginica_prc = confusion_matrix[1][1] / sum(self.get_col(confusion_matrix, 1)) if sum(self.get_col(confusion_matrix, 1)) != 0 else 0  # use No. of true prediction of Virginica and sum of confusion_matrix column 1 to calculate Virginica sensitivity
        self.Versicolor_prc = confusion_matrix[2][2] / sum(self.get_col(confusion_matrix, 2)) if sum(self.get_col(confusion_matrix, 2)) != 0 else 0  # use No. of true prediction of Versicolor and sum of confusion_matrix column 2 to calculate Versicolor sensitivity

        return confusion_matrix  # return confusion matrix
    


def main(filename, k):
    knn = kNN() # create and instance of the kNN() class
    Dataset = knn.parseData(filename) # call parseData function using the instance to read and parse data file
    confuison_matrix = knn.test(Dataset[1],Dataset[0],k) # run the test 

    print("K = " + str(k) + ", Confusion matrix is:")  # prints prompt "K = x , Confusion matrix is:" where x is the given k
    for row in confuison_matrix: print("   ".join(map(str, row))) # print the nested array_confusion matrix as a matrix

    print("Accuracy = " + str(knn.accuracy))       # prints the accuracy 

    #prints the Sensitivity and Precision of each class
    print("Sensitivity Setosa = " + str(knn.Setosa_sen)) 
    print("Sensitivity Virginica " + str(knn.Virginica_sen))
    print("Sensitivity Versicolor = " + str(knn.Versicolor_sen))
    print("Precision Setosa = " + str(knn.Setosa_prc))
    print("Precision Virginica = " + str(knn.Virginica_prc))
    print("Precision Versicolor = " + str(knn.Versicolor_prc))


# excuted the compuation for when k is 10, 15, and 50
print("\n\n")
main('DataHW2.xlsx',10)
print("\n\n")
main('DataHW2.xlsx',15)
print("\n\n")
main('DataHW2.xlsx',50)