import math
import numpy as np
import random

class SemiSupervisedEM:
  def __init__(self, num_centroids, w, x, y, features_size):
    self.num_centroids = num_centroids
    self.x_train = x
    self.y_train = y
    self.features_size = features_size
    self.centroids_indices = {i: [] for i in range(self.num_centroids)}
    self.centroids_x = [0 for _ in range(self.num_centroids)]
    self.centroids_y = {i: [] for i in range(self.num_centroids)}
    self.centroids_mean = {}
    self.centroids_std = {}
    self.w = None
    self.mu = None
    self.phi = None
    self.sigma = None

    for i in range(w.shape[0]):
      index_max = np.argmax(w[i])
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

    self.centroids_x = np.array(self.centroids_x)

  def predict_centroid(self, x):
    predictions = []
    for i in range(x.shape[0]):
      min = np.infty
      min_index = -1
      for j in range(self.num_centroids):
        dist = np.sum((x[i] - self.centroids_x[j]) ** 2)
        if dist < min:
          min = dist
          min_index = j
      predictions.append(min_index)

    predictions = np.array(predictions)

    return predictions

  def predict_value(self, x):
    predictions = []
    centroid_predictions = self.predict_centroid(x)
    for i in range(centroid_predictions.shape[0]):
      prediction = np.random.normal(self.centroids_mean[centroid_predictions[i]], np.sqrt(self.centroids_std[centroid_predictions[i]]))
      predictions.append(prediction)

    predictions = np.array(predictions)

    return predictions

  def setup_em(self, x):
    split = np.empty(self.num_centroids, dtype=object)

    for i in range(self.num_centroids):
      split[i] = []

    i = 0
    x_copy = np.array(x.copy())
    while i < x.shape[0]:
      cur = i % self.num_centroids
      to_append = random.choice(x_copy)
      split[cur].append(to_append)
      index = np.where(x_copy == to_append)[0][0]
      x_copy = np.delete(x_copy, index, axis=0)
      i += 1

    for i in range(self.num_centroids):
      split[i] = np.array(split[i])

    mu = []
    sigma = []

    for i in range(self.num_centroids):
      count = 0
      arr = np.zeros(x.shape[1])
      for j in range(split[i].shape[0]):
        arr = np.add(arr, split[i][j])
        count += 1
      arr = np.divide(arr, count)
      mu.append(arr)

    for i in range(self.num_centroids):
      arr = np.zeros((x.shape[1], x.shape[1]))
      count = split[i].shape[0]
      if count > 1:
        arr = np.cov(split[i], rowvar=False, bias=False)
      sigma.append(arr)

    phi = np.zeros(self.num_centroids)
    for i in range(self.num_centroids):
      phi[i] = 1 / self.num_centroids

    w = np.zeros((x.shape[0], self.num_centroids))
    for i in range(x.shape[0]):
      for j in range(self.num_centroids):
        w[i][j] = 1 / self.num_centroids

    self.w = w
    self.phi = phi
    self.mu = mu
    self.sigma = sigma

  def run_semi_supervised_em(self, x, x_tilde, z_tilde, alpha=20, epsilon=1e-2, max_iter=1e3):
    self.setup_em(x)
    it = 0
    ll = prev_ll = None
    while it < max_iter and (prev_ll is None or np.abs(ll - prev_ll) >= epsilon):
      prev_ll = ll
      n_examples = x.shape[0]
      k = self.w.shape[1]
      dim = x.shape[1]
      for i in range(n_examples):
        for j in range(k):
          np_sigma = np.array(self.sigma[j], dtype=float)
          scalar = self.phi[j] / (math.sqrt(math.pi ** dim) * math.sqrt(np.linalg.det(np_sigma)))
          pwr = (-1 / 2) * np.matmul(np.matmul(np.transpose(x[i] - self.mu[j]), np.linalg.inv(np_sigma)), x[i] - self.mu[j])
          numerator = scalar * math.exp(pwr)
          denominator = 0
          for l in range(k):
            np_sigma_l = np.array(self.sigma[l], dtype=float)
            scalar_d = self.phi[l] / (math.sqrt(math.pi ** dim) * math.sqrt(np.linalg.det(np_sigma_l)))
            pwr_d = (-1 / 2) * np.matmul(np.matmul(np.transpose(x[i] - self.mu[l]), np.linalg.inv(np_sigma_l)), x[i] - self.mu[l])
            denominator += scalar_d * math.exp(pwr_d)
          self.w[i][j] = numerator / denominator

      for l in range(k):
        self.phi[l] = 0
        for i in range(n_examples):
          self.phi[l] += self.w[i][l]
        for i in range(x_tilde.shape[0]):
          if z_tilde[i] == l:
            self.phi[l] += alpha
        self.phi[l] /= (n_examples + alpha * x_tilde.shape[0])

      for l in range(k):
        mu_numerator = 0
        mu_denominator = 0
        for i in range(n_examples):
          mu_numerator = np.add(mu_numerator, np.multiply(self.w[i][l], x[i]))
          mu_denominator += self.w[i][l]
        for i in range(x_tilde.shape[0]):
          if z_tilde[i] == l:
            mu_numerator = np.add(mu_numerator, alpha * x_tilde[i])
            mu_denominator += alpha
        self.mu[l] = np.divide(mu_numerator, mu_denominator)

      for l in range(k):
        self.sigma[l] = np.zeros((dim, dim))
        sigma_denominator = 0
        for i in range(n_examples):
          self.sigma[l] = np.add(self.sigma[l], self.w[i][l] * np.matmul(x[i].reshape(-1, 1) - self.mu[l].reshape(-1, 1), np.transpose(x[i].reshape(-1, 1) - self.mu[l].reshape(-1, 1))))
          sigma_denominator += self.w[i][l]
        for i in range(x_tilde.shape[0]):
          if z_tilde[i] == l:
            self.sigma[l] = np.add(self.sigma[l], alpha * np.matmul(x_tilde[i].reshape(-1, 1) - self.mu[l].reshape(-1, 1), np.transpose(x_tilde[i].reshape(-1, 1) - self.mu[l].reshape(-1, 1))))
            sigma_denominator += alpha
        self.sigma[l] = np.divide(self.sigma[l], sigma_denominator)

      ll = 0
      for i in range(n_examples):
        sum_z = 0
        for j in range(k):
          np_sigma_new_j = np.array(self.sigma[j], dtype=float)
          scalar_z = self.phi[j] / (math.sqrt(math.pi ** dim) * math.sqrt(np.linalg.det(np_sigma_new_j)))
          pwr_j = (-1 / 2) * np.matmul(np.matmul(np.transpose(x[i] - self.mu[j]), np.linalg.inv(np_sigma_new_j)), x[i] - self.mu[j])
          sum_z += scalar_z * math.exp(pwr_j)
        ll += math.log(sum_z)

      for i in range(x_tilde.shape[0]):
        j = int(z_tilde[i])
        np_sigma_new_j = np.array(self.sigma[j], dtype=float)
        scalar_z = self.phi[j] / (math.sqrt(math.pi ** dim) * math.sqrt(np.linalg.det(np_sigma_new_j)))
        pwr_j = (-1 / 2) * np.matmul(np.matmul(np.transpose(x_tilde[i] - self.mu[j]), np.linalg.inv(np_sigma_new_j)), x_tilde[i] - self.mu[j])
        sum_z_tilde = scalar_z * math.exp(pwr_j)
        ll += alpha * math.log(sum_z_tilde)

      if it % 10 == 0:
        if prev_ll is not None:
          print("Iteration: ", it, "Log Likelihood: ", ll, "Log Likelihood Difference: ", np.abs(ll - prev_ll))
        else:
          print("Iteration: ", it, "Log Likelihood: ", ll)
      it += 1

  def predict_progressive(self, x, y, dates, dates_scale):
    prediction_size = y.shape[0]
    predictions_centroids = []
    predictions = np.zeros(prediction_size)
    last_row = self.y_train[0][-self.features_size:]

    dates_scaled = dates.copy()
    dates_scaled *= dates_scale[0]
    dates_scaled += dates_scale[1]

    for i in range(self.features_size):
      last_n = self.features_size - i
      duplicate = last_row.copy()[-last_n:]
      for j in range(duplicate.shape[0]):
        x[i][j] = duplicate[j]

    for i in range(prediction_size):
      x[i][self.features_size] = dates_scaled[i]

    for i in range(x.shape[0]):
      min = np.infty
      min_index = -1
      for j in range(self.num_centroids):
        dist = np.sum((x[i] - self.centroids_x[j]) ** 2)
        if dist < min:
          min = dist
          min_index = j
      predictions_centroids.append(min_index)
      stock_prediction_i = np.random.normal(self.centroids_mean[min_index], np.sqrt(self.centroids_std[min_index]))
      predictions[i] = stock_prediction_i
      for j in range(self.features_size):
        cur = i + j + 1
        if cur < prediction_size:
          x[cur][self.features_size - j - 1] = stock_prediction_i

      return predictions

  def edit_em_parameters(self, x, x_new, index):
    predictions = self.predict_centroid(x)
    self.x_train = self.x_train.copy()
    new_rows = x_new[:index, :]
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