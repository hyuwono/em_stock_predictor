import numpy as np
import tensorflow as tf

class SVR:
  def __init__(self, x, y, features_size, optimizer):
    self.W = tf.Variable(np.full([features_size, 1], 0.1, dtype=np.float64))
    self.b = tf.Variable(0.0, dtype=tf.float64)
    self.x_train = tf.convert_to_tensor(x, dtype=np.float64)
    self.y_train = tf.convert_to_tensor(y, dtype=np.float64)
    self.features_size = features_size
    self.optimizer = optimizer

  def svr_loss(self, epsilon):
    y_hat = tf.matmul(self.x_train, self.W) + self.b
    loss = tf.norm(self.W) / 2 + tf.reduce_mean(tf.maximum(0, tf.abs(self.y_train - y_hat) - epsilon))
    return loss

  def train(self, max_iters, epsilon):
    iters = 0
    while iters <= max_iters:
      with tf.GradientTape() as tape:
        loss = self.svr_loss(epsilon)

      parameters = [self.W, self.b]
      gradients = tape.gradient(loss, parameters)
      self.optimizer.apply_gradients(zip(gradients, parameters))

      iters += 1

  def predict_individual(self, x):
    predictions = tf.matmul(self.x_train, self.W) + self.b
    return predictions

  def predict_progressive(self, x):
    W_np = self.W.numpy()
    b_np = self.b.numpy()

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
      prediction_i = np.matmul(x_row[i], W_np) + b_np
      predictions[i] = prediction_i
      for j in range(self.features_size):
        cur = i + j + 1
        if cur < x_size:
          x_row[cur][self.features_size - j - 1] = prediction_i

    return predictions