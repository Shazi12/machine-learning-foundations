"""
Convolutional Neural Network (CNN) – MNIST

CNN implemented using TensorFlow to classify handwritten digits.
Includes experimentation with batch size and learning rate to
analyze generalization and training stability.

Author: Shanoya Henry
"""

import tensorflow as tf
import matplotlib.pyplot as plt

#load mnist dataset from tensorflow
(train_image, train_label), (test_image, test_label) =  tf.keras.datasets.mnist.load_data()

#precprocess data by normalizing dataset
train_image, test_image = train_image.astype('float32')/255.0, test_image.astype('float32')/255.0

# Convert labels to One-hot encode labels
train_label = tf.keras.utils.to_categorical(train_label, 10)
test_label = tf.keras.utils.to_categorical(test_label, 10)


# Compile and train the model with different batch sizes
def compile_and_train_model(batch_size, learning_rate):

    model = tf.keras.models.Sequential([
    tf.keras.layers.Conv2D(32, (3, 3), activation='relu', padding='valid', input_shape=(28, 28, 1)), # First layer: Convolutional layer
    tf.keras.layers.MaxPooling2D((2, 2), strides=2),                                                 # Second layer: Max pooling
    tf.keras.layers.Conv2D(32, (3, 3), activation='relu', padding='valid'),                          # Third layer: Convolutional layer
    tf.keras.layers.MaxPooling2D((2, 2), strides=2),                                                 # Fourth layer: Max pooling
    tf.keras.layers.Flatten(),                                                                       # Flatten and fully connected layers
    tf.keras.layers.Dense(100, activation='sigmoid'),                                                # connect first layer
    tf.keras.layers.Dense(100, activation='sigmoid'),                                                # connect second layer
    tf.keras.layers.Dense(10, activation='sigmoid')                                                  # Output layer with 10 classes
    ])

    optimizer = tf.keras.optimizers.SGD(learning_rate= learning_rate)
    model.compile(optimizer=optimizer, loss='mean_squared_error', metrics=['accuracy'])

    # Train the model and store the training history
    history = model.fit(train_image, train_label, epochs=10, batch_size=batch_size, verbose=1)
    
    # Store accuracy for each epoch
    accuracy = [acc for acc in history.history['accuracy']]
    
    # Plot error rate
    plt.figure(figsize=(8, 6))
    plt.plot(range(1, 11), accuracy, marker='o', linestyle='-', color='b', label='Accuracy')
    # Annotate each point with its value
    for epoch, acc in enumerate(accuracy, start=1):
        plt.text(epoch, acc, f'{acc:.4f}', fontsize=9, ha='center', va='bottom')
    plt.title(f'Accuracy Rate per Epoch (Batch Size {batch_size})')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.show()
    
    # Evaluate on training data
    train_loss, train_accuracy = model.evaluate(train_image, train_label, verbose=0)
    print(f"Training accuracy (batch size {batch_size}): {train_accuracy:.4f}")
    
    # Evaluate on test data
    test_loss, test_accuracy = model.evaluate(test_image, test_label, verbose=0)
    print(f"Test accuracy (batch size {batch_size}): {test_accuracy:.4f}")

# Train and evaluate with batch size of 128
compile_and_train_model(batch_size=128, learning_rate=10.0)

# Train and evaluate with batch size of 32
compile_and_train_model(batch_size=32, learning_rate=10.0)
