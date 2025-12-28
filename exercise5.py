import operator
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_validate
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures

df = pd.read_csv("dataset.csv")
x = df[['x']].values
y = df.y.values

x_train, x_val, y_train, y_val = train_test_split(x, y, train_size=0.75, random_state=1)

maxdeg = 10

training_error, validation_error, cross_validation_error = [],[],[]

for d in range(maxdeg):
    x_poly = PolynomialFeatures(degree=d).fit_transform(x)
    x_poly_train = PolynomialFeatures(degree=d).fit_transform(x_train)
    x_poly_val = PolynomialFeatures(degree=d).fit_transform(x_val)
    lreg = LinearRegression(fit_intercept=False)
    lreg.fit(x_poly_train, y_train)
    y_train_pred = lreg.predict(x_poly_train)
    y_val_pred = lreg.predict(x_poly_val)
    training_error.append(mean_squared_error(y_train, y_train_pred))
    validation_error.append(mean_squared_error(y_val, y_val_pred))
    mse_score = cross_validate(lreg, x_poly, y, scoring='neg_mean_squared_error', cv=10, return_train_score=True)
    cross_validation_error.append(np.mean(-mse_score["test_score"]))

min_mse = min(validation_error)
best_degree = validation_error.index(min_mse)
min_cross_val_mse = min(cross_validation_error)
best_cross_val_degree = cross_validation_error.index(min_cross_val_mse)

fig, ax = plt.subplots(1,2, figsize=(16,8))
ax[0].plot(range(maxdeg), np.log(training_error), label = 'Training error', linewidth=3, color='#FF7E79', alpha=0.4)
ax[0].plot(range(maxdeg), np.log(validation_error), label = 'Validation error', linewidth=3, color="#007D66", alpha=0.4)
ax[1].plot(range(maxdeg), np.log(training_error), label = 'Training error', linewidth=3, color='#FF7E79', alpha=0.4)
ax[1].plot(range(maxdeg), np.log(cross_validation_error), label = 'Cross-Validation error', linewidth=3, color="#007D66", alpha=0.4)
ax[0].set_xlabel('Degree of Polynomial', fontsize=12)
ax[0].set_ylabel('Log Mean Squared Error', fontsize=12)
ax[0].set_title("Log of validation error as a function of degree")
ax[1].set_xlabel('Degree of Polynomial', fontsize=12)
ax[1].set_ylabel('Log Mean Squared Error', fontsize=12)
ax[1].set_title("Log of CV error as a function of degree")
ax[0].legend()
ax[1].legend()
plt.show()

# print(cross_validation_error)
# print(min_mse, " / ", best_degree)
