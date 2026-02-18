"""
Naïve Bayes Classifier (Gaussian)

Binary classification model implemented from scratch using
Gaussian likelihood estimation. Designed to understand
probabilistic modeling, class-conditional independence,
and statistical parameter estimation.

Author: Shanoya Henry
"""

import math
import pandas as pd

class NaiveBayesClassifier:
    #holds the values of trained data for later calculation
    def __init__(self):
        self.mean_class0 = None
        self.variance_class0 = None
        self.mean_class1 = None
        self.variance_class1 = None
        self.prior_class0 = None
        self.prior_class1 = None
        self.num_features = None
    
    # parse data into training and testing set for later use
    def load_and_split_data(self, filename):
        # Load data
        file = pd.read_excel(filename)
        
        # Shuffle and split data
        file = file.sample(frac=1).reset_index(drop=True)
        train_size = int(0.75 * len(file))
        train_data = file[:train_size]
        test_data = file[train_size:]
        
        return train_data, test_data
    
    #trains the data 
    def train(self, train_data):
        self.num_features = train_data.shape[1] - 1
        
        # Split data by class
        class0_data = train_data[train_data.iloc[:, -1] == 0].iloc[:, :-1]
        class1_data = train_data[train_data.iloc[:, -1] == 1].iloc[:, :-1]
        
        # Calculate mean and variance
        self.mean_class0 = class0_data.mean()
        self.variance_class0 = class0_data.var()
        self.mean_class1 = class1_data.mean()
        self.variance_class1 = class1_data.var()
        
        # Calculate priors
        self.prior_class0 = len(class0_data) / len(train_data)
        self.prior_class1 = len(class1_data) / len(train_data)
    
    def gaussian_likelihood(self, x, mean, var):
        coeff = 1.0 / math.sqrt(2.0 * math.pi * var)
        exponent = math.exp(- ((x - mean) ** 2) / (2 * var))
        return coeff * exponent
    
    def predict(self, X):
        P_X_given_class0 = self.prior_class0
        P_X_given_class1 = self.prior_class1
        
        for i in range(self.num_features):
            P_X_given_class0 *= self.gaussian_likelihood(X[i], self.mean_class0[i], self.variance_class0[i])
            P_X_given_class1 *= self.gaussian_likelihood(X[i], self.mean_class1[i], self.variance_class1[i])
        
        if P_X_given_class0 > P_X_given_class1:
            return 0
        else:
            return 1

    def test(self, test_data):
        X_test = test_data.iloc[:, :-1].values
        y_test = test_data.iloc[:, -1].values
        correct_predictions = 0
        
        for i in range(len(test_data)):
            prediction = self.predict(X_test[i])
            if prediction == y_test[i]:
                correct_predictions += 1
        
        accuracy = correct_predictions / len(test_data)
        return accuracy

# Example usage
def main(filename, X_new):
    nbc = NaiveBayesClassifier()
    train_data, test_data = nbc.load_and_split_data(filename)
    nbc.train(train_data)
    accuracy = nbc.test(test_data)
    print(f"Accuracy: {accuracy * 100:.2f}%")
    
    # Predict a new sample
    prediction = nbc.predict(X_new)
    print(f"Predicted class for X_new: {prediction}")

