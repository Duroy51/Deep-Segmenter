

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras import backend as K
import numpy as np
import mlflow
import mlflow.keras

print(f"TensorFlow Version: {tf.__version__}")


######## Partie 2 EXERCICE 2

def dice_coeff(y_true, y_pred, smooth=1.):

    y_true_f = K.flatten(y_true)
    y_pred_f = K.flatten(y_pred)
    intersection = K.sum(y_true_f * y_pred_f)
    # TODO: Complete the Dice formula calculation
    # Completed:
    return (2. * intersection + smooth) / (K.sum(y_true_f) + K.sum(y_pred_f) + smooth)


def dice_loss(y_true, y_pred):

    return 1 - dice_coeff(y_true, y_pred)


def iou_metric(y_true, y_pred, smooth=1.):

    y_true_f = K.flatten(y_true)
    y_pred_f = K.flatten(y_pred)
    intersection = K.sum(y_true_f * y_pred_f)
    union = K.sum(y_true_f) + K.sum(y_pred_f) - intersection
    return (intersection + smooth) / (union + smooth)


###### PARTIE 2 EXERCICE 1

def conv_block(input_tensor, num_filters):

    x = layers.Conv2D(num_filters, (3, 3), padding='same')(input_tensor)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)

    x = layers.Conv2D(num_filters, (3, 3), padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    return x


def build_unet(input_shape=(128, 128, 1)):

    inputs = keras.Input(input_shape)


    c1 = conv_block(inputs, 32)
    p1 = layers.MaxPooling2D((2, 2))(c1)

    # TODO: Implement 2 more contracting steps (c2, p2 and c3, p3)
    # Completed:
    c2 = conv_block(p1, 64)
    p2 = layers.MaxPooling2D((2, 2))(c2)

    c3 = conv_block(p2, 128)
    p3 = layers.MaxPooling2D((2, 2))(c3)


    b = conv_block(p3, 256)


    u1_up = layers.Conv2DTranspose(128, (2, 2), strides=(2, 2), padding='same')(b)
    # TODO: Concatenate the corresponding encoder output (c3) with u1
    # Completed:
    u1_concat = layers.Concatenate()([u1_up, c3])
    d1 = conv_block(u1_concat, 128)

    # TODO: Implement 2 more expansive steps (u2, d2 and u3, d3)
    # Completed:
    u2_up = layers.Conv2DTranspose(64, (2, 2), strides=(2, 2), padding='same')(d1)
    u2_concat = layers.Concatenate()([u2_up, c2])
    d2 = conv_block(u2_concat, 64)

    u3_up = layers.Conv2DTranspose(32, (2, 2), strides=(2, 2), padding='same')(d2)
    u3_concat = layers.Concatenate()([u3_up, c1])
    d3 = conv_block(u3_concat, 32)


    outputs = layers.Conv2D(1, (1, 1), activation='sigmoid')(d3)

    model = keras.Model(inputs=[inputs], outputs=[outputs])
    return model


###### PARTIE 3 EXERCICE 3

def simple_conv3d_block(input_shape=(32, 32, 32, 1)):

    inputs = keras.Input(input_shape)


    x = layers.Conv3D(16, (3, 3, 3), activation='relu', padding='same')(inputs)
    x = layers.MaxPool3D((2, 2, 2))(x)

    # TODO: Add a second Conv3D block (32 filters) and another MaxPool3D
    # Completed:
    x = layers.Conv3D(32, (3, 3, 3), activation='relu', padding='same')(x)
    x = layers.MaxPool3D((2, 2, 2))(x)

    x = layers.Flatten()(x)
    outputs = layers.Dense(1, activation='sigmoid')(x)  # Dummy output

    model = keras.Model(inputs, outputs)
    return model



if __name__ == "__main__":


    INPUT_SHAPE_UNET = (128, 128, 1)


    num_samples = 10
    X_train_sim = np.random.rand(num_samples, *INPUT_SHAPE_UNET)
    Y_train_sim = np.random.randint(0, 2, size=(num_samples, *INPUT_SHAPE_UNET))

    unet_model = build_unet(input_shape=INPUT_SHAPE_UNET)
    unet_model.summary()

    # TODO: Compile and train the model using a suitable loss and custom metric
    # Completed:

    unet_model.compile(optimizer='adam', loss=dice_loss, metrics=[dice_coeff, iou_metric])
    unet_model.fit(X_train_sim, Y_train_sim, epochs=3, batch_size=2, verbose=1)
    mlflow.set_experiment("3D_Volumetric_Analysis")

    with mlflow.start_run(run_name="Conv3D_Baseline"):

        mlflow.autolog()

        model_3d = simple_conv3d_block()

        mlflow.log_param("optimizer", "adam")
        mlflow.log_param("filters_start", 16)

        # TODO: Simulate training by logging a final metric value
        # Completed:
        final_val_loss = np.random.rand() * 0.1 + 0.05
        mlflow.log_metric("final_val_loss", final_val_loss)

