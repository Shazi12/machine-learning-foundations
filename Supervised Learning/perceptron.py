"""
Perceptron Learning Algorithm

Linear binary classifier implemented from scratch with
iterative weight updates and configurable learning rate.
Built to understand gradient-based optimization and
decision boundary formation.

Author: Shanoya Henry
"""

import numpy as np
import random


#compute the preception leaning model
def compute_PLA(train_data):
    # generates random values for w between [-1,1]
    weights = [ round(random.uniform(-1, 1),1) for i in range(len(train_data[0]))] 
    #weights = [0.1,0.2,0.25]
    l_rate = 0.4
    h = 0

    print("Initial Weights: w_0 = " + str(weights[0])+ "   w_1 = "+ str(weights[1]) + "   w_2 = "+ str(weights[2]))

    for idx, row in enumerate(train_data):
        row.insert(0, 1)                    # add x_0
        sum = 0                             # itnialize the summation
        
        # calculate summation of w_i * x_i
        for i in range(len(row)-1):
            sum += (weights[i] * row[i])    

        #check predicted class 
        if sum > 0: h = 1
        else: h = 0
        print("\nX: x_0 = " + str(row[0]) + "   x_1 = "+ str(row[1]) + "   x_2 = "+ str(row[2]) + "    h(x) = " + str(h)+ "   c(x) = " + str(row[-1]))
        
        #calculate new learning rate of the weight
        for i, w in enumerate(weights): 
            weights[i] = round((w + l_rate * (row[-1] - h) * row[i]),2)
        print("Weights: w_0 = " + str(weights[0])+ "   w_1 = "+ str(weights[1]) + "   w_2 = "+ str(weights[2]))

    return weights

  
compute_PLA([[1,0,0], [1,1,1], [0,0,0]])


