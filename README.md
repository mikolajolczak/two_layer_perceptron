# Two-Layer Perceptron for Regression

## Overview
This project implements a simple two-layer perceptron model for regression tasks. The perceptron is trained to approximate a target function based on the Laplace distribution. The implementation includes forward and backward propagation, training, and evaluation functionalities.

## Features
- **Target Function**: Approximates a function based on the Laplace distribution.
- **Loss Functions**: Supports Mean Absolute Error (MAE) and Mean Squared Error (MSE).
- **Activation Function**: Uses the sigmoid activation function.
- **Training**: Includes gradient descent for weight and bias updates.
- **Visualization**: Plots error metrics and compares actual vs predicted functions.
- **Testing**: Evaluates the model with varying numbers of neurons in the hidden layer.

## Files
- `perceptron.py`: Contains the implementation of the perceptron model and related functions.

## How to Run
1. Install the required libraries:
   ```bash
   pip install numpy matplotlib
   ```
2. Run the `perceptron.py` file:
   ```bash
   python perceptron.py
   ```

## Dependencies
- Python 3.8+
- NumPy
- Matplotlib

## Example Usage
The script trains the perceptron on a dataset generated from the Laplace distribution and evaluates its performance. It also tests the model with varying numbers of neurons in the hidden layer and visualizes the results.

## Results
- The model approximates the target function with low error metrics.
- Error metrics (MAE and MSE) are plotted for different hidden layer sizes.
