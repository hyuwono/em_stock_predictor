import numpy as np

from em_models.updating_em import UpdatingEM

class LinearRegressionEM(UpdatingEM):
  def __init__(self, num_centroids, w, x, dates, dates_scale, y, features_size):
    super().__init__(num_centroids, w, x, y, features_size)
    predictions = self.predict_centroid(x)
    self.theta_arr = np.full((self.num_centroids, self.features_size + 1), 0.1)
    self.b_arr = np.zeros(self.num_centroids)
    self.indices_list = []
    self.x_train_lr = None
    self.y_train_lr = None

    for i in range(self.num_centroids):
      cur_list = []
      for j in range(predictions.shape[0]):
        if i == predictions[j]:
          cur_list.append(j)
      self.indices_list.append(cur_list)

    dates_scaled = dates.copy()
    dates_scaled *= dates_scale[0]
    dates_scaled += dates_scale[1]

    for i in range(self.y_train.shape[0]):
      self.x_train[i][self.features_size] = dates_scaled[i]

    for i in range(self.num_centroids):
      self.x_train_lr = self.x_train[self.indices_list[i]]
      self.y_train_lr = self.y_train[0][self.indices_list[i]]
      self.theta_arr[i], self.b_arr[i] = self.run_linear_regression(self.x_train_lr, self.y_train_lr, self.theta_arr[i], self.b_arr[i])

  def run_linear_regression(self, x, y, theta, b, alpha=1e-8, reg=1e-4, max_iters=1e4):
    iters = 0
    while iters < max_iters:
      gradients = np.zeros(self.features_size)
      gradients_reg = np.zeros(self.features_size)
      gradients_part_1 = y - (np.matmul(x, theta) + b)
      for j in range(self.features_size):
        gradients[j] = gradients_part_1.dot(x[:, j])
        gradients_reg = gradients[j] + 2 * reg * theta[j]
      theta += alpha * gradients_reg
      b += alpha * np.sum(gradients_part_1)
      iters += 1
    return theta, b

  def predict_singular(self, x, index):
    prediction = np.matmul(np.transpose(x), self.theta_arr[index]) + self.b_arr[index]
    return prediction

  def lr_predict_progressive(self, x, x_new, y, dates, dates_scale, prediction_coefficients):
    prediction_size = y.shape[0]
    predictions_centroids = []
    predictions = np.zeros(prediction_size)
    predictions_centroids_new = []
    predictions_new = []
    last_row = self.y_train[0][-self.features_size:]

    for i in range(self.features_size):
      last_n = self.features_size - i
      duplicate = last_row.copy()[-last_n:]
      for j in range(duplicate.shape[0]):
        x[i][j] = duplicate[j]

    for i in range(x.shape[0]):
      min = np.infty
      min_index = -1

      if i > 0 and i % 20 == 0:
        begin = i - 20
        end = i
        predictions_new_np = np.array(predictions_new)
        predictions_centroids_new_np = np.array(predictions_centroids_new)
        x = np.append(x, x_new[begin:end], axis=0)
        y = np.append(y, predictions_new_np, axis=0)

        self.edit_em_parameters(x, x_new, i)

        w_new = self.run_semi_supervised_em(x, x_new[begin:end], predictions_centroids_new_np.reshape(-1, 1), alpha=3,
                                            epsilon=1e-2, max_iter=100)

        self.centroids_indices = {i: [] for i in range(self.num_centroids)}
        self.centroids_x = [0 for _ in range(self.num_centroids)]
        self.centroids_y = {i: [] for i in range(self.num_centroids)}
        self.centroids_mean = {}
        self.centroids_std = {}

        for i in range(w_new.shape[0]):
          index_max = np.argmax(w_new[i])
          self.centroids_y[index_max].append(y[i])
          self.centroids_indices[index_max].append(i)

        for key in self.centroids_indices:
          self.centroids_x[key] = x[self.centroids_indices[key]].mean(axis=0)

        for key in self.centroids_y:
          self.centroids_y[key] = np.array(self.centroids_y[key])

        for key in self.centroids_y:
          mean_i = np.mean(self.centroids_y[key])
          std_i = np.std(self.centroids_y[key])
          self.centroids_mean[key] = mean_i
          self.centroids_std[key] = std_i

        predictions_centroids_new = []
        predictions_new = []

      for j in range(self.num_centroids):
        dist = np.sum((x[i] - self.centroids_x[j]) ** 2)
        if dist < min:
          min = dist
          min_index = j
      predictions_centroids.append(min_index)
      predictions_centroids_new.append(min_index)
      stock_prediction_i = prediction_coefficients[0] * np.random.normal(self.centroids_mean[min_index], np.sqrt(self.centroids_std[min_index])) + prediction_coefficients[1] * np.matmul(np.transpose(x[i]), self.theta_arr[min_index]) + self.b_arr[min_index]
      predictions[i] = stock_prediction_i
      predictions_new.append(stock_prediction_i)
      for j in range(self.features_size):
        cur = i + j + 1
        if cur < prediction_size:
          x[cur][self.features_size - j - 1] = stock_prediction_i

      return predictions
