
import numpy as np
import pandas as pd
from linear_regression import LinearRegression


# Dataset selection

print("LINEAR REGRESSION FROM SCRATCH")

print("\n1. Synthetic Dataset")
print("2. External CSV Dataset")

choice = int(input("Enter your choice: "))

if choice == 1:

    rng = np.random.default_rng(42)

    x = np.linspace(0, 10, 200)
    epsilon = rng.normal(0, 2, 200)

    y = 3 * x + 5 + epsilon

elif choice == 2:

    path = input("Enter CSV file path: ")

    df = pd.read_csv(path)

    print("Available columns:")
    print(df.columns)

    feature = input("Enter feature column: ")
    target = input("Enter target column: ")

    x = df[feature].to_numpy(dtype=float)
    y = df[target].to_numpy(dtype=float)

else:

    print("Invalid choice")
    exit()


# Training method selection

print("\n1. Ordinary Least Squares")
print("2. Batch Gradient Descent")

choice = int(input("Enter your choice: "))

if choice == 1:

    model = LinearRegression()
    model.fit(x, y, method="ols")

elif choice == 2:

    iterations = int(input("Enter number of iterations: "))

    if iterations <= 0:
        print("Iterations must be positive")
        exit()

    model = LinearRegression(iterations=iterations)
    model.fit(x, y, method="gd")

else:

    print("Invalid choice")
    exit()


# Learned parameters

print("\nTRAINING COMPLETED")

print("Weight:", model.weights[0])
print("Bias:", model.bias)


# Model evaluation

y_pred = model.predict(x)

residual = y - y_pred

mse = np.mean(residual ** 2)
rmse = np.sqrt(mse)
mae = np.mean(np.abs(residual))

ss_res = np.sum(residual ** 2)
ss_tot = np.sum((y - np.mean(y)) ** 2)

if ss_tot != 0:
    r2 = 1 - ss_res / ss_tot
else:
    r2 = np.nan

print("\nTRAINING METRICS")

print("MSE:", mse)
print("RMSE:", rmse)
print("MAE:", mae)
print("R²:", r2)


# Prediction

while True:

    value = input("\nEnter a value to predict (or exit): ")

    if value == "exit":
        break

    value = float(value)

    prediction = model.predict([value])

    print("Predicted value:", prediction[0])

print("Program terminated.")
