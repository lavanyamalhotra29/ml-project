"""
Residual Multi-Scale ZCP U-Net
-------------------------------
Architecture copied 1:1 from notebooks/Residual_MS_ZCP_Net.ipynb.

IMPORTANT: do not change layer order or types here. The deployed weights are
loaded by position, so this file must build exactly the same graph that was
trained in the notebook.
"""
import tensorflow as tf
from tensorflow.keras import backend as K
from tensorflow.keras.layers import (
    Activation, Add, BatchNormalization, Concatenate, Conv2D, Conv2DTranspose,
    Dense, GlobalAveragePooling2D, Input, Lambda, MaxPooling2D, Multiply, Reshape,
)
from tensorflow.keras.models import Model

IMG_SIZE = 128


# ---------------------------------------------------------------- blocks
def residual_block(x, filters):
    shortcut = x
    x = Conv2D(filters, 3, padding="same")(x)
    x = BatchNormalization()(x)
    x = Activation("relu")(x)
    x = Conv2D(filters, 3, padding="same")(x)
    x = BatchNormalization()(x)
    shortcut = Conv2D(filters, 1, padding="same")(shortcut)
    x = Add()([x, shortcut])
    x = Activation("relu")(x)
    return x


def multi_scale_block(x, filters):
    c1 = Conv2D(filters, 3, padding="same", activation="relu")(x)
    c2 = Conv2D(filters, 5, padding="same", activation="relu")(x)
    c3 = Conv2D(filters, 7, padding="same", activation="relu")(x)
    c4 = Conv2D(filters, 3, dilation_rate=2, padding="same", activation="relu")(x)
    x = Concatenate()([c1, c2, c3, c4])
    x = Conv2D(filters, 1, padding="same")(x)
    return x


def z_pool(x):
    max_pool = Lambda(lambda z: tf.reduce_max(z, axis=-1, keepdims=True))(x)
    avg_pool = Lambda(lambda z: tf.reduce_mean(z, axis=-1, keepdims=True))(x)
    return Concatenate()([max_pool, avg_pool])


def spatial_attention(x):
    z = z_pool(x)
    z = Conv2D(1, 7, padding="same")(z)
    z = Activation("sigmoid")(z)
    return Multiply()([x, z])


def channel_attention(x, ratio=8):
    channels = x.shape[-1]
    avg_pool = GlobalAveragePooling2D()(x)
    dense1 = Dense(channels // ratio, activation="relu")(avg_pool)
    dense2 = Dense(channels, activation="sigmoid")(dense1)
    scale = Reshape((1, 1, channels))(dense2)
    return Multiply()([x, scale])


def zcp_block(x):
    x = channel_attention(x)
    x = spatial_attention(x)
    return x


def encoder_block(x, filters):
    x = multi_scale_block(x, filters)
    x = residual_block(x, filters)
    x = zcp_block(x)
    p = MaxPooling2D((2, 2))(x)
    return x, p


def decoder_block(x, skip, filters):
    x = Conv2DTranspose(filters, 2, strides=2, padding="same")(x)
    x = Concatenate()([x, skip])
    x = residual_block(x, filters)
    x = zcp_block(x)
    return x


def Residual_MS_ZCP_UNet(input_shape=(IMG_SIZE, IMG_SIZE, 1)):
    inputs = Input(input_shape)

    s1, p1 = encoder_block(inputs, 32)
    s2, p2 = encoder_block(p1, 64)
    s3, p3 = encoder_block(p2, 128)
    s4, p4 = encoder_block(p3, 256)

    b = residual_block(p4, 512)

    d1 = decoder_block(b, s4, 256)
    d2 = decoder_block(d1, s3, 128)
    d3 = decoder_block(d2, s2, 64)
    d4 = decoder_block(d3, s1, 32)

    final = Conv2D(1, 1, activation="sigmoid")(d4)
    return Model(inputs, final, name="Residual_MS_ZCP_UNet")


# ---------------------------------------------------------------- metrics / loss
def dice_coef(y_true, y_pred):
    y_true = K.flatten(y_true)
    y_pred = K.flatten(y_pred)
    intersection = K.sum(y_true * y_pred)
    return (2 * intersection + 1) / (K.sum(y_true) + K.sum(y_pred) + 1)


def iou(y_true, y_pred):
    y_true = K.flatten(y_true)
    y_pred = K.flatten(y_pred)
    intersection = K.sum(y_true * y_pred)
    union = K.sum(y_true) + K.sum(y_pred) - intersection
    return (intersection + 1) / (union + 1)


def dice_loss(y_true, y_pred):
    return 1 - dice_coef(y_true, y_pred)


def hybrid_loss(y_true, y_pred):
    bce = tf.keras.losses.binary_crossentropy(y_true, y_pred)
    return bce + dice_loss(y_true, y_pred)


CUSTOM_OBJECTS = {
    "dice_coef": dice_coef,
    "iou": iou,
    "dice_loss": dice_loss,
    "hybrid_loss": hybrid_loss,
}
