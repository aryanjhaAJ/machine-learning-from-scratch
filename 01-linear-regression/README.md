
# Linear Regression from Scratch

**Author:** Aryan Jha  
**Project 01 — Machine Learning from Scratch**

## Overview

This project explores linear regression from its mathematical
foundations to its computational implementation using Python
and NumPy, without relying on machine learning frameworks
such as Scikit-learn.

The project follows a mathematics-first approach, connecting
linear algebra, probability, calculus and numerical
optimization with practical machine learning.

## Mathematical Foundations

- Ordinary Least Squares (OLS)
- Orthogonal projection and column spaces
- Normal equations and parameter estimation
- Residual orthogonality
- Gaussian noise and noise decomposition
- Mean Squared Error loss function
- Gradient and Hessian derivation
- Positive definiteness and strict convexity
- Gradient descent convergence analysis
- Optimal constant learning rate
- Mathematical analysis of loss convergence

## Implemented Features

- Ordinary Least Squares
- Batch Gradient Descent
- Automatic optimal constant learning rate
- User-defined iteration count
- Reusable LinearRegression class
- Synthetic dataset generation
- External CSV dataset support
- Interactive predictions
- Regression evaluation metrics
- Loss and parameter convergence visualization

## Mathematical Formulation

Prediction equation:

$$
\hat{y}=X\theta
$$

Loss function:

$$
J(\theta)=\frac{1}{n}\|y-X\theta\|^2
$$

Ordinary Least Squares solution:

$$
\hat{\theta}=(X^TX)^{-1}X^Ty
$$

Gradient:

$$
\nabla J(\theta)=-\frac{2}{n}X^T(y-X\theta)
$$

Hessian:

$$
H=\frac{2}{n}X^TX
$$

Gradient descent update:

$$
\theta_{k+1}=\theta_k-\eta\nabla J(\theta_k)
$$

Convergence condition:

$$
0<\eta<\frac{2}{\lambda_{\max}}
$$

Optimal constant learning rate:

$$
\eta_{\mathrm{opt}}=
\frac{2}{\lambda_{\min}+\lambda_{\max}}
$$

## Experimental Results

The synthetic training dataset contains 200 observations
generated using the relationship:

$$
y=3x+5+\epsilon
$$

where the noise follows a Gaussian distribution:

$$
\epsilon\sim\mathcal{N}(0,4)
$$

### Parameter Estimation

| Parameter | True Value | OLS | Gradient Descent |
|---|---:|---:|---:|
| Weight | 3 | 3.00375450 | 3.00375286 |
| Bias | 5 | 4.92032605 | 4.92032335 |

### Model Performance

| Metric | Value |
|---|---:|
| Initial Training MSE | 476.606698 |
| Final Training MSE | 3.095548 |
| Test MSE | 4.174150 |
| Test RMSE | 2.043074 |
| Test MAE | 1.635446 |
| Test R² | 0.944245 |
| Training Loss Reduction | 99.35% |

Test metrics were calculated using 100 independently
generated observations.

## Project Structure

    01-linear-regression/
    ├── experiments.ipynb
    ├── linear_regression.py
    ├── main.py
    ├── sample.csv
    └── README.md

- experiments.ipynb: Mathematical derivations, experiments,
  visualizations and numerical verification.
- linear_regression.py: Core reusable model implementation.
- main.py: Interactive command-line program.
- sample.csv: Example external dataset for testing.

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Jupyter Notebook

## Installation

Install the required dependencies:

    pip install numpy pandas matplotlib jupyter

## Usage

Run the interactive program:

    python main.py

The program allows users to:

1. Choose a synthetic or external CSV dataset.
2. Choose OLS or Batch Gradient Descent.
3. Specify the number of gradient descent iterations.
4. View learned parameters and training metrics.
5. Predict values for new inputs.

The interactive program expects clean numeric,
single-feature data with nonconstant feature values.

## Using the Model Directly

    from linear_regression import LinearRegression

    x = [1, 2, 3, 4, 5]
    y = [5, 7, 9, 11, 13]

    model = LinearRegression(iterations=1000)

    model.fit(x, y, method="gd")

    print(model.predict([6, 7, 8]))

## Conclusion

This project demonstrates how linear regression can be
derived from fundamental mathematical principles and
implemented as a reusable machine learning algorithm.

The theoretical convergence results are verified
numerically, and the model is evaluated on independent
test data.

## Author

Aryan Jha  
B.Tech Computer Science and Engineering  
Kalinga Institute of Industrial Technology (KIIT)

Project 01 of the Machine Learning from Scratch series.
