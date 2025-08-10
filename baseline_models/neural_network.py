import numpy as np
import tensorflow as tf

class NeuralNetwork:
  def __init__(self, x_train, y_train, lr, features_size, hidden_layer_size):
    self.x_train = x_train
    self.y_train = y_train
    self.features_size = features_size
    self.model = tf.keras.Sequential([
      tf.keras.layers.Dense(self.features_size, input_shape=(self.x_train.shape[1],), activation='relu', kernel_regularizer=tf.keras.regularizers.l2(lr)),
      tf.keras.layers.Dense(hidden_layer_size, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(lr)),
      tf.keras.layers.Dense(1)
    ])

  def train(self, lr, loss, metric, epochs):
    self.model.build()
    self.model.compile(
      optimizer=tf.keras.optimizers.Adam(lr),
      loss=loss,
      metrics=[metric]
    )
    self.model.fit(self.x_train, self.y_train, epochs=epochs)

  def predict_individual(self, x):
    predictions = self.model.predict(x)
    return predictions

  def predict_progressive(self, x):
    x_size = x.shape[0]
    last_row = self.y_train[0][-self.features_size:]
    x_row = np.zeros((x_size, self.features_size))
    predictions = np.zeros(x_size)

    for i in range(self.features_size):
      last_n = self.features_size - i
      duplicate = last_row.copy()[-last_n:]
      for j in range(duplicate.shape[0]):
        x_row[i][j] = duplicate[j]

    for i in range(x_size):
      prediction_i = self.predict_individual(x[i].reshape(1, -1))[0][0]
      predictions[i] = prediction_i
      for j in range(self.features_size):
        cur = i + j + 1
        if cur < x_size:
          x_row[cur][self.features_size - j - 1] = prediction_i

    return predictions