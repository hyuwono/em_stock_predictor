import pandas as pd
import datetime
import os
import numpy as np

class DatasetProcessor:
  def __init__(self, dataset_path):
    self.stocks_dict = {}
    self.dataset_path = dataset_path

  def fill_dict(self, train_cutoff, cv_cutoff, test_cutoff):
    dataset_folder = os.listdir(self.dataset_path)
    for file in dataset_folder:
      file_names = file.split('.')
      file_name = os.path.join(self.dataset_path, file)
      dataset_pd = pd.read_csv(file_name)
      dataset_np = dataset_pd.to_numpy()
      dataset_np = dataset_np[:, :-2]

      line = 0
      while int(dataset_np[line][0].split('-')[0]) < train_cutoff:
        line += 1
      dataset_np = dataset_np[line:]

      line_cv = 0
      while int(dataset_np[line_cv][0].split('-')[0]) < cv_cutoff:
        line_cv += 1
      train_set = dataset_np[:line_cv]
      dataset_np = dataset_np[line_cv:]

      line_test = 0
      while int(dataset_np[line_test][0].split('-')[0]) < test_cutoff:
        line_test += 1
      cv_set = dataset_np[:line_test]
      test_set = dataset_np[line_test:]

      date_start = datetime.date(train_cutoff, 1, 1)
      for i in range(train_set.shape[0]):
        date_cur = datetime.date(int(train_set[i][0].split('-')[0]), int(train_set[i][0].split('-')[1]), int(train_set[i][0].split('-')[2]))
        date_dif = date_cur - date_start
        train_set[i][0] = date_dif.days

      for i in range(cv_set.shape[0]):
        date_cur = datetime.date(int(cv_set[i][0].split('-')[0]), int(cv_set[i][0].split('-')[1]), int(cv_set[i][0].split('-')[2]))
        date_dif = date_cur - date_start
        cv_set[i][0] = date_dif.days

      for i in range(test_set.shape[0]):
        date_cur = datetime.date(int(test_set[i][0].split('-')[0]), int(test_set[i][0].split('-')[1]), int(test_set[i][0].split('-')[2]))
        date_dif = date_cur - date_start
        test_set[i][0] = date_dif.days

      self.stocks_dict[file_names[0]] = {}
      self.stocks_dict[file_names[0]]['train'] = train_set
      self.stocks_dict[file_names[0]]['cv'] = cv_set
      self.stocks_dict[file_names[0]]['test'] = test_set

  def process_features(self, features_size):
    x_train_dict = {}
    y_train_dict = {}
    dates_dict = {}

    for stock in self.stocks_dict:
      sample_training_set = self.stocks_dict[stock]['train']
      num_samples, dim = sample_training_set.shape
      x_train = np.zeros((dim - 1, num_samples - features_size, features_size))
      y_train = np.zeros((dim - 1, num_samples - features_size))
      dates = np.zeros(num_samples - features_size)

      for i in range(features_size, num_samples):
        dates[i - features_size] = sample_training_set[i][0]
        for j in range(1, dim):
          y_train[j - 1][i - features_size] = sample_training_set[i][j]
          sample_set = sample_training_set[i - features_size:i, j]
          x_train[j - 1][i - features_size] = sample_set

      x_train_dict[stock] = x_train
      y_train_dict[stock] = y_train
      dates_dict[stock] = dates

    return x_train_dict, y_train_dict, dates_dict