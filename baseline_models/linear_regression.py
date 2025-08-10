import numpy as np

class LinearRegression:
  def __init__(self, x_train, y_train, dates, features_size):
    default_theta = 0.1
    self.x_train = x_train
    self.y_train = y_train
    self.dates = dates
    self.features_size = features_size
    self.theta = np.full((self.y_train.shape[1], self.features_size), default_theta)
    self.b = np.zeros(self.y_train.shape[1])

  def train(self, max_iters, alpha, reg, num_iters):
    x_train_dim = self.x_train[0]

    for i in range(num_iters):
      iters = 0
      y_train_i = self.y_train[i]
      while iters < max_iters and not np.any(np.isnan(np.matmul(x_train_dim, self.theta[i]) + self.b[i])):
        gradients = np.zeros(self.features_size)
        gradients_reg = np.zeros(self.features_size)
        gradients_part_1 = y_train_i - (np.matmul(x_train_dim, self.theta[i]) + self.b[i])
        for j in range(self.features_size):
          gradients[j] = gradients_part_1.dot(x_train_dim[:, j])
          gradients_reg = gradients[j] + 2 * reg * self.theta[i][j]
        self.theta[i] += alpha * gradients_reg
        self.b[i] += alpha * np.sum(gradients_part_1)
        iters += 1

  def predict_individual(self, x):
    predictions = np.matmul(x[0], self.theta[0]) + self.b[0]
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
      prediction_i = np.matmul(x_row[i], self.theta[0]) + self.b[0]
      predictions[i] = prediction_i
      for j in range(self.features_size):
        cur = i + j + 1
        if cur < x_size:
          x_row[cur][self.features_size - j - 1] = prediction_i

    return predictions