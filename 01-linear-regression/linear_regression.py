
import numpy as np


class LinearRegression:

    def __init__(self, learning_rate=None, iterations=1000):

        self.learning_rate = learning_rate
        self.iterations = iterations
        self.theta = None
        self.loss_history = []


    def design_matrix(self, x):

        x = np.array(x, dtype=float)

        if x.ndim == 1:
            x = x.reshape(-1, 1)

        ones = np.ones(x.shape[0])

        X = np.column_stack((x, ones))

        return X


    def fit(self, x, y, method="gd"):

        X = self.design_matrix(x)
        y = np.array(y, dtype=float).reshape(-1)

        n = X.shape[0]

        self.loss_history = []

        # Ordinary Least Squares

        if method == "ols":

            G = X.T @ X

            self.theta = np.linalg.solve(G, X.T @ y)


        # Batch Gradient Descent

        elif method == "gd":

            self.theta = np.zeros(X.shape[1])

            # Calculate learning rate

            if self.learning_rate is None:

                H = (2 / n) * (X.T @ X)

                eigenvalues = np.linalg.eigvalsh(H)

                lambda_min = np.min(eigenvalues)
                lambda_max = np.max(eigenvalues)

                eta = 2 / (lambda_min + lambda_max)

            else:

                eta = self.learning_rate


            # Gradient descent iterations

            for k in range(self.iterations):

                y_pred = X @ self.theta

                residual = y - y_pred

                gradient = (-2 / n) * (X.T @ residual)

                self.theta = self.theta - eta * gradient

                loss = np.mean((y - X @ self.theta) ** 2)

                self.loss_history.append(loss)

        else:

            raise ValueError("Invalid training method")


        # Store learned parameters

        self.weights = self.theta[:-1]

        self.bias = self.theta[-1]


    def predict(self, x):

        if self.theta is None:

            raise ValueError("Train the model first")

        X = self.design_matrix(x)

        prediction = X @ self.theta

        return prediction
