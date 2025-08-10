import numpy as np

from semi_supervised_em import SemiSupervisedEM

class UpdatingEM(SemiSupervisedEM):
  def edit_em_parameters(self, x, x_new, index):
    predictions = self.predict_centroid(x)
    self.x_train = self.x_train.copy()
    new_rows = x[:index, :]
    self.x_train = np.append(self.x_train, new_rows, axis=0)
    w_to_add = np.full((10, self.num_centroids), 1 / self.num_centroids)
    self.w = np.append(self.w, w_to_add, axis=0)

    self.centroids_indices = {i: [] for i in range(self.num_centroids)}

    for i in range(predictions.shape[0]):
      self.centroids_indices[predictions[i]].append(i)

    for i in range(self.num_centroids):
      self.mu[i] = x[self.centroids_indices[i]].mean(axis=0)

    for i in range(self.num_centroids):
      self.sigma[i] = np.cov(x[self.centroids_indices[i]], rowvar=False, bias=False)

  def updating_predict_progressive(self, x, x_new, y, dates, dates_scale):
    prediction_size = y.shape[0]
    predictions_centroids = []
    predictions = np.zeros(prediction_size)
    predictions_centroids_new = []
    predictions_new = []
    last_row = self.y_train[0][-self.features_size:]

    dates_cv_scaled = dates.copy()
    dates_cv_scaled *= dates_scale[0]
    dates_cv_scaled += dates_scale[1]

    for i in range(self.features_size):
      last_n = self.features_size - i
      duplicate = last_row.copy()[-last_n:]
      for j in range(duplicate.shape[0]):
        x[i][j] = duplicate[j]

    for i in range(prediction_size):
      x[i][self.features_size] = dates_cv_scaled[i]

    for i in range(x.shape[0]):
      min = np.infty
      min_index = -1

      if i % 10 == 0 and i > 0:
        begin = i - 10
        end = i
        predictions_new_np = np.array(predictions_new)
        predictions_centroids_new_np = np.array(predictions_centroids_new)
        x = np.append(x, x_new[begin:end], axis=0)
        y = np.append(y, predictions_new_np, axis=0)

        self.edit_em_parameters(x, x_new, i)

        w_new = self.run_semi_supervised_em(x, x_new[begin:end], predictions_centroids_new_np.reshape(-1, 1), alpha=3, epsilon=1e-2, max_iter=100)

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
      stock_prediction_i = np.random.normal(self.centroids_mean[min_index], np.sqrt(self.centroids_std[min_index]))
      predictions[i] = stock_prediction_i
      predictions_new.append(stock_prediction_i)
      for j in range(self.features_size):
        cur = i + j + 1
        if cur < prediction_size:
          x[cur][self.features_size - j - 1] = stock_prediction_i

      return predictions