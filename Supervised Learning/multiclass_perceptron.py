"""
Multiclass Perceptron (MNIST Digit Classification)

Single-layer perceptron model for 10-class classification.
Implements weight updates based on misclassification and
analyzes generalization across different training sizes.

Author: Shanoya Henry
"""

import numpy as np
import gzip
import matplotlib.pyplot as plt

class MulticategoryImageClassifier:
    def __init__(self, learn_rate, error_threshold, n_samples):
        self.weights = np.matrix(np.random.rand(10, 784))  # Initialize W ∈ ℜ10×784 randomly
        self.learn_rate = learn_rate
        self.error_threshold = error_threshold
        self.n_samples = n_samples
        
        
        

    def train(self, set_epoch=-1):
        # Training data readers with offsets to the first image/label
            
        train_image_file = gzip.open('train-images-idx3-ubyte.gz', 'rb')
        train_label_file = gzip.open('train-labels-idx1-ubyte.gz', 'rb')
        train_image_file.seek(16)
        train_label_file.seek(8)
        images = []
        labels = []
        for _ in range(self.n_samples):
            x_i = np.frombuffer(train_image_file.read(784), dtype=np.uint8)
            current_label = int.from_bytes(train_label_file.read(1), 'big')
            images.append(x_i)
            labels.append(current_label)

        epoch = 0
        error_counts = []  # List to store misclassification errors per epoch

        while True:

            error_epoch = 0
            for cur in range(self.n_samples):
                # Read image and label
                x_i = images[cur]
                current_label = labels[cur]

                
                #x_i = (x_i - x_i.min()) / (x_i.max() - x_i.min())
                #print(x_i)
                
                x_i = np.matrix(x_i).T  # Reshapes to (784, 1)
                
                # Calculate induced local fields: v = W * x_i
                v = np.matmul(self.weights, x_i)
                j_pred = np.argmax(v)


                # Check if classification is incorrect
                if j_pred != current_label:
                    error_epoch += 1

                    # Update weights: W = W + η(d(x_i) − u(W*x_i)) * x_i^T
                d_output = np.zeros(10)
                d_output[current_label] = 1  # Desired output vector
                d_output = np.matrix(d_output)
                
                step_fun = np.array([(1 if (x >= 0) else 0 ) for x in v ])  # v = [W*x_i] from 0-9  
                xi_T = np.transpose(x_i) 
                diff = np.transpose(d_output - step_fun)
                update = (self.learn_rate * np.matmul(diff, xi_T)) 
                #print(update.shape)
                self.weights = self.weights + update
                    

            epoch += 1
            misclass = error_epoch / self.n_samples * 100
            print(f"Epoch {epoch} - Misclassification Error: {misclass}")
            error_counts.append(misclass)

            # Stop if error is below threshold
            if error_epoch / self.n_samples <= self.error_threshold:
                break

            if set_epoch != -1:
                set_epoch -= 1
                if set_epoch == 0:
                    break
            

            # Plotting the number of misclassification errors vs. epoch
        x = np.array([x for x in range(len(error_counts))])
        y = np.array([x for x in error_counts])
        plt.plot(x, y)
        plt.xlabel('Epoch')
        plt.ylabel('Number of Misclassification Errors')
        plt.title(f'Epoch vs. Misclassification Errors with {self.n_samples}')
        plt.show()

    def test(self):
        test_image_file = gzip.open('t10k-images-idx3-ubyte.gz', 'rb')
        test_label_file = gzip.open('t10k-labels-idx1-ubyte.gz', 'rb')
        test_image_file.seek(16)
        test_label_file.seek(8)

        error_count = 0

        for i in range(10000):  # Testing on 10,000 samples
            x_i = np.frombuffer(test_image_file.read(784), dtype=np.uint8)
            current_label = int.from_bytes(test_label_file.read(1), 'big')

            v = np.matmul(self.weights, x_i)
            j_pred = np.argmax(v)

            if j_pred != current_label:
                error_count += 1

        accuracy = (1 - error_count / 10000) * 100
        print(f"Test Accuracy: {accuracy}%")

        
            
samples_50 = MulticategoryImageClassifier(1, 0.001, 50)
samples_50.train()
samples_50.test()

samples_1000 = MulticategoryImageClassifier(1, 0.001, 1000)
samples_1000.train()
samples_1000.test()

samples_60000 = MulticategoryImageClassifier(1, 0.001, 60000)
samples_60000.train(4)  # Takes optional parameter for a defined number of epochs
samples_60000.test()

