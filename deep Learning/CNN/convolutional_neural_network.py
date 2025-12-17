# Convolutional Neural Network
# Importing the libraries
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
# Part 1 - Data Preprocessing
# Preprocessing the Training set

train_datagen = ImageDataGenerator(rescale = 1./255,
                                   shear_range = 0.2,
                                   zoom_range = 0.2,
                                   horizontal_flip = True)#We can change this transformatons as per our requirement  for data data and for better results Current one from keras api code snippet
training_set = train_datagen.flow_from_directory('dataset/training_set',
                                                 target_size = (64, 64),
                                                 batch_size = 32,
                                                 class_mode = 'binary')#resize according to your dataset images size and separate it into batches to save memory Class mode is binary because we have two classes cat and dog it can be categorical also for more than two classes
# Preprocessing the Test set

test_datagen = ImageDataGenerator(rescale = 1./255)#We don't need to augment test data we only need to rescale it for testing purpose
test_set = test_datagen.flow_from_directory('dataset/test_set',
                                            target_size = (64, 64),
                                            batch_size = 32,
                                            class_mode = 'binary')#resize according to your dataset images size and separate it into batches to save memory Class mode is binary because we have two classes cat and dog it can be categorical also for more than two classes
# Part 2 - Building the CNN
# Initialising the CNN

cnn = tf.keras.models.Sequential()

# Step 1 - Convolution

cnn.add(tf.keras.layers.Conv2D(filters=32, kernel_size=3, activation= 'relu', input_shape=[64, 64, 3]))# Add convolutional layer filt ers is for number of feature detectors kernal size is for size of feature detector 
#input shape is for input image size 64x64 because we resized it and 3 is for rgb channels 1 for black and white
# Step 2 - Pooling

cnn.add(tf.keras.layers.MaxPool2D(pool_size=2,strides=2))#pool size is for size of pooling window usually 2x2 is used
#strides is for the step size of the pooling window usually 2 is used

# Adding a second convolutional layer

cnn.add(tf.keras.layers.Conv2D(filters=32, kernel_size=3, activation= 'relu'))# Add second convolutional layer 
cnn.add(tf.keras.layers.MaxPool2D(pool_size=2,strides=2))
#copying the same layers again to make the model deeper for better results and removing input shape because its only needed for first layer

# Step 3 - Flattening

cnn.add(tf.keras.layers.Flatten())

# Step 4 - Full Connection

cnn.add(tf.keras.layers.Dense(units=128, activation='relu'))#units is for number of neurons in the layer activation function can be relu or others

# Step 5 - Output Layer

cnn.add(tf.keras.layers.Dense(units=1, activation='sigmoid'))#output layer with one neuron because we have two classes cat and dog
#activation function is sigmoid for binary classification or softmax for more than two classes

# Part 3 - Training the CNN
# Compiling the CNN

cnn.compile(optimizer='adam',loss='binary_crossentropy',metrics=['accuracy'])#optimizer can be adam sgd rmsprop etc loss function is binary_crossentropy for two classes and categorical_crossentropy for more than two classes

# Training the CNN on the Training set and evaluating it on the Test set

cnn.fit(x = training_set, validation_data = test_set, epochs = 25)#fitting the model with training data and testing with test data for 25 epochs you can change it as per your requirement
# Part 4 - Making a single prediction

import numpy as np
from keras.preprocessing import image
test_image = image.load_img('dataset/single_prediction/cat_or_dog_1.jpg', target_size = (64, 64))#load the image you want to test and resize it according to your training images size
test_image = image.img_to_array(test_image)
test_image = np.expand_dims(test_image, axis = 0)
result = cnn.predict(test_image)
training_set.class_indices
if result[0][0] == 1:
    prediction = 'dog'
else:
    prediction = 'cat'


print(prediction)

