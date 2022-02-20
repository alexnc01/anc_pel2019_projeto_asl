#!/usr/bin/env python
# coding: utf-8

# Required libraries and stuff...
import os
from time import sleep
import numpy as np
import pandas as pd
import tensorflow as tf
from keras.models import Sequential, load_model
from keras.layers import Dense, Flatten
from keras.backend import clear_session
from keras.layers import Conv2D, MaxPooling2D
from keras.callbacks import EarlyStopping
from keras.callbacks import ModelCheckpoint
from keras.callbacks import LearningRateScheduler
from keras.preprocessing.image import ImageDataGenerator



# Parameters
parent_directory = './ardamavi_asl_digits/Dataset'
training_set_folder = parent_directory + '/training'
validation_set_folder = parent_directory + '/validation'
test_set_folder = parent_directory + '/test'

flatten_expected_parameters = 73728
minimum_number_of_perceptrons_per_layer = 8
maximum_number_of_perceptrons_per_layer = 256

optimizer = 'adam'
class_mode = 'categorical'
batch_size = 38
epochs = 1000
max_number_of_dense_layers = 6

# Setting an environment variable for being able to use a GPU.
os.environ['TF_XLA_FLAGS'] = '--tf_xla_enable_xla_devices'  # enabling the use of a GPU

# allocating memory on device
physical_devices = tf.config.experimental.list_physical_devices('GPU')
assert len(physical_devices) > 0, "Not enough GPU hardware devices available"
config = tf.config.experimental.set_memory_growth(physical_devices[0], True)
os.system("nvidia-smi")  # for checking GPU state
sleep(10)  # just for giving some time to read the nvidia-smi output

# Seeding the random number generators.
np.random.seed(42)
tf.random.set_seed(42)

# Data generators
datagen = ImageDataGenerator(rescale=1. / 255, )

generator_dataset_training = datagen.flow_from_directory(directory=training_set_folder, class_mode=class_mode,
                                                         target_size=(100, 100), color_mode='grayscale',
                                                         batch_size=batch_size, )
generator_dataset_validation = datagen.flow_from_directory(directory=validation_set_folder, class_mode=class_mode,
                                                           target_size=(100, 100), color_mode='grayscale',
                                                           batch_size=batch_size, )
generator_dataset_test = datagen.flow_from_directory(directory=test_set_folder, class_mode=class_mode,
                                                     target_size=(100, 100), color_mode='grayscale',
                                                     batch_size=batch_size, )

num_perceptrons_by_layers = [0 for i in range(max_number_of_dense_layers)]  # the number of percpetrons for each tested layer
range_of_exploration = [i for i in range(minimum_number_of_perceptrons_per_layer, maximum_number_of_perceptrons_per_layer + 1)]  # the range of Perceptrons number to be experimented, per layer
results_acc = pd.DataFrame(index=range_of_exploration, columns=[f'Layer {i+1}' for i in range(max_number_of_dense_layers)])  # creating the DataFrame that will receive the Accuracy values
results_loss = pd.DataFrame(index=range_of_exploration, columns=[f'Layer {i+1}' for i in range(max_number_of_dense_layers)])  # creating the DataFrame that will receive the Loss values

number_of_dense_layers = 0


# Callbacks
es = EarlyStopping(monitor='val_loss', mode='min', verbose=1, patience=10)
annealer = LearningRateScheduler(lambda x: 1e-3 * 0.95 ** x)

while number_of_dense_layers < max_number_of_dense_layers:

    print(f'\n\n*****\nTESTE PARA A LAYER {number_of_dense_layers} PARA A MLP\n*****')

    best_accuracy = 0.
    best_accuracy_with_num_perceptrons = 0  # the number of Perceptrons associated with best accuracy value

    for num_perceptrons in range_of_exploration:  # will determine the range of perceptrons in layer to test with.

        clear_session()  # for avoiding clutter from previous models

        # Modelo
        model = Sequential()
        model.add(Conv2D(8, kernel_size=(3, 3), input_shape=(100, 100, 1), activation='relu', padding='valid',
                         strides=(1, 1)))
        model.add(MaxPooling2D(pool_size=(3, 3), strides=(1, 1), padding='same'))
        model.add(Conv2D(8, kernel_size=(3, 3), input_shape=(98, 98, 1), activation='relu', strides=(1, 1)))
        model.add(MaxPooling2D(pool_size=(3, 3), strides=(1, 1), padding='same'))
        model.add(Flatten())

        # Adding the MLP layers...
        for l in range(number_of_dense_layers + 1):
            if num_perceptrons_by_layers[l] == 0:
                model.add(Dense(num_perceptrons, activation='relu'))
                break
            else:
                model.add(Dense(num_perceptrons_by_layers[l], activation='relu'))

        # Adding the final layer...
        model.add(Dense(10, activation='softmax'))

        # compiling the model...
        model.compile(loss='categorical_crossentropy',
                      optimizer=optimizer,
                      metrics=['accuracy', 'acc'])
        model.summary()

        mc = ModelCheckpoint(f'bestModel_{number_of_dense_layers + 1}_hiddenLayers.h5', monitor='acc', mode='max', verbose=0, save_best_only=True)

        # training...
        model.fit(
            generator_dataset_training,
            epochs=epochs,
            validation_data=generator_dataset_validation,
            callbacks=[mc, annealer, es],
            verbose=1)

        # evaluate and print test accuracy
        saved_model = load_model(f'bestModel_{number_of_dense_layers + 1}_hiddenLayers.h5')

        # # serialize model to JSON
        # saved_model_json = saved_model.to_json()
        # with open(f'bestModel_{number_of_dense_layers + 1}_hiddenLayers.json', 'w') as json_file:
        #     json_file.write(saved_model_json)
        #
        # # save the weights in text mode
        # saved_model_weights = saved_model.get_weights()
        # np.savetxt(f'bestModel_{number_of_dense_layers + 1}_hiddenLayers_weights.csv', saved_model_weights, fmt='%s', delimiter=',')
        #
        # # serialize weights to JSON
        # saved_model_weights_json = json.dumps(saved_model.get_weights())
        # with open(f'bestModel_{number_of_dense_layers + 1}_hiddenLayers_weights.json', 'w') as json_file:
        #     json_file.write(saved_model_weights_json)

        score = saved_model.evaluate(generator_dataset_test, verbose=0)
        results_acc.loc[num_perceptrons][f'Layer {number_of_dense_layers + 1}'] = score[1]
        results_loss.loc[num_perceptrons][f'Layer {number_of_dense_layers + 1}'] = score[0]
        print(f'\nPerceptrons on layer #{number_of_dense_layers + 1}: {num_perceptrons}\nLoss: {score[0]}\nAccuracy: {score[1]}')

        if best_accuracy < score[1]:
            best_accuracy = score[1]
            best_accuracy_with_num_perceptrons = num_perceptrons

    num_perceptrons_by_layers[l] = best_accuracy_with_num_perceptrons
    print(
        f'\nBEST: Accuracy with {best_accuracy_with_num_perceptrons} on Layer {number_of_dense_layers}: {best_accuracy}\n')
    number_of_dense_layers += 1

print(f'\n=====\nFinished. Numbers of suggested neurons by layer:')
for i in range(len(num_perceptrons_by_layers)):
    print(num_perceptrons_by_layers[i])
print(f'\n=====')

# Saving the numeric results
results_acc.to_csv('results_acc.csv')
results_loss.to_csv('results_loss.csv')

