import numpy as np
import matplotlib.pyplot as plt

def f(x):
    """
    Defines the target function based on the Laplace distribution.

    Args:
        x (numpy.ndarray): Input values.

    Returns:
        numpy.ndarray: Output values of the function.
    """
    b = 1  # Scale parameter
    u = 0  # Location parameter
    return (1 / (2 * b)) * np.exp(-(np.abs(x - u) / b))

def mae_loss(y_true, y_pred):
    """
    Computes the Mean Absolute Error (MAE) loss.

    Args:
        y_true (numpy.ndarray): True values.
        y_pred (numpy.ndarray): Predicted values.

    Returns:
        numpy.ndarray: MAE loss.
    """
    return np.abs(y_true - y_pred)

def mse_loss(y_true, y_pred):
    """
    Computes the Mean Squared Error (MSE) loss.

    Args:
        y_true (numpy.ndarray): True values.
        y_pred (numpy.ndarray): Predicted values.

    Returns:
        numpy.ndarray: MSE loss.
    """
    return (y_true - y_pred) ** 2

def sigmoid(x):
    """
    Computes the sigmoid activation function.

    Args:
        x (numpy.ndarray): Input values.

    Returns:
        numpy.ndarray: Sigmoid output.
    """
    return 1.0 / (1 + np.exp(-x))

def sigmoid_derivative(x):
    """
    Computes the derivative of the sigmoid function.

    Args:
        x (numpy.ndarray): Input values.

    Returns:
        numpy.ndarray: Derivative of sigmoid output.
    """
    s = sigmoid(x)
    return s * (1 - s)

def mse_loss_derivative(y_true, y_pred):
    """
    Computes the derivative of the MSE loss function.

    Args:
        y_true (numpy.ndarray): True values.
        y_pred (numpy.ndarray): Predicted values.

    Returns:
        numpy.ndarray: Derivative of MSE loss.
    """
    return 2 * (y_pred - y_true)

class TwoLayerPerceptron:
    """
    A simple two-layer perceptron model for regression tasks.
    """
    def __init__(self, input_size, hidden_size, output_size):
        """
        Initializes the perceptron with random weights and biases.

        Args:
            input_size (int): Number of input features.
            hidden_size (int): Number of neurons in the hidden layer.
            output_size (int): Number of output features.
        """
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.weights_input_hidden = np.random.randn(input_size, hidden_size) * 0.1
        self.weights_hidden_output = np.random.randn(hidden_size, output_size) * 0.1
        self.bias_hidden = np.zeros((1, hidden_size))
        self.bias_output = np.zeros((1, output_size))

    def forward(self, inputs):
        """
        Performs a forward pass through the network.

        Args:
            inputs (numpy.ndarray): Input data.

        Returns:
            tuple: Intermediate values (hidden_input, hidden_output, output_input, output).
        """
        hidden_input = np.dot(inputs, self.weights_input_hidden) + self.bias_hidden
        hidden_output = sigmoid(hidden_input)
        output_input = np.dot(hidden_output, self.weights_hidden_output) + self.bias_output
        output = output_input
        return hidden_input, hidden_output, output_input, output

    def predict(self, inputs):
        """
        Predicts output values for given inputs.

        Args:
            inputs (numpy.ndarray): Input data.

        Returns:
            numpy.ndarray: Predicted output values.
        """
        _, hidden_output, _, output = self.forward(inputs)
        return output

    def backward(self, x, y_true, hidden_input, hidden_output, output, learning_rate):
        """
        Performs a backward pass to update weights and biases.

        Args:
            x (numpy.ndarray): Input data.
            y_true (numpy.ndarray): True target values.
            hidden_input (numpy.ndarray): Hidden layer input.
            hidden_output (numpy.ndarray): Hidden layer output.
            output (numpy.ndarray): Predicted output.
            learning_rate (float): Learning rate for weight updates.
        """
        delta_output = mse_loss_derivative(y_true, output)
        self.weights_hidden_output -= learning_rate * hidden_output.reshape(-1,1) @ delta_output.reshape(1,-1)
        self.bias_output -= learning_rate * delta_output
        delta_hidden = delta_output @ self.weights_hidden_output.T * sigmoid_derivative(hidden_input)
        self.weights_input_hidden -= learning_rate * x.reshape(-1,1) @ delta_hidden
        self.bias_hidden -= learning_rate * delta_hidden

    def train(self, inputs, targets, learning_rate, epochs, show_errors=False):
        """
        Trains the perceptron using the given data.

        Args:
            inputs (numpy.ndarray): Input data.
            targets (numpy.ndarray): Target values.
            learning_rate (float): Learning rate for weight updates.
            epochs (int): Number of training epochs.
            show_errors (bool): Whether to plot error metrics during training.
        """
        mae_losses = []
        mse_losses = []
        for epoch in range(epochs):
            for i in range(len(inputs)):
                hidden_input, hidden_output, output_input, output = self.forward(inputs[i])
                self.backward(inputs[i], targets[i], hidden_input, hidden_output, output, learning_rate)
            if show_errors:
                predictions = self.predict(inputs)
                mae = np.mean(mae_loss(targets, predictions))
                mse = np.mean(mse_loss(targets, predictions))
                mae_losses.append(mae)
                mse_losses.append(mse)
        if show_errors:
            plt.plot(range(epochs), mae_losses)
            plt.plot(range(epochs), mse_losses)
            plt.legend(['MAE', 'MSE'])
            plt.xlabel('Epochs')
            plt.ylabel('Error')
            plt.show()

def test_number_of_neurons(hidden_neurons):
    """
    Tests the model with varying numbers of neurons in the hidden layer.

    Args:
        hidden_neurons (int): Number of neurons in the hidden layer.

    Returns:
        tuple: MAE and MSE errors for the test set.
    """
    inputs = np.linspace(-8, 8, 500).reshape(-1,1)
    targets = f(inputs)
    model = TwoLayerPerceptron(input_size=1, hidden_size=hidden_neurons, output_size=1)
    model.train(inputs, targets, learning_rate=0.01, epochs=200)
    inputs_test = np.linspace(-8, 8, 200).reshape(-1,1)
    targets_test = f(inputs_test)
    predictions = model.predict(inputs_test)
    mae = np.mean(mae_loss(targets_test, predictions))
    mse = np.mean(mse_loss(targets_test, predictions))
    return mae, mse

if __name__ == "__main__":
    # Generate training data
    inputs_main = np.linspace(-8, 8, 1000).reshape(-1,1)
    targets_main = f(inputs_main)

    # Train the perceptron
    perceptron = TwoLayerPerceptron(input_size=1, hidden_size=16, output_size=1)
    perceptron.train(inputs_main, targets_main, learning_rate=0.05, epochs=2000, show_errors=True)

    # Test the perceptron
    inputs_test_main = np.linspace(-8, 8, 100).reshape(-1,1)
    targets_test_main = f(inputs_test_main)
    predictions_main = perceptron.predict(inputs_test_main)

    # Plot actual vs predicted function
    plt.plot(inputs_test_main, targets_test_main, label="Actual function")
    plt.plot(inputs_test_main, predictions_main, label="Predicted function")
    plt.legend()
    plt.show()

    # Evaluate model with varying hidden layer sizes
    MSEs = []
    MAEs = []
    for neurons in range(1, 101):
        MAE, MSE = test_number_of_neurons(neurons)
        MAEs.append(MAE)
        MSEs.append(MSE)

    # Plot error metrics
    plt.plot(range(1, 101), MAEs, label="MAE")
    plt.plot(range(1, 101), MSEs, label="MSE")
    plt.xlabel("Number of neurons in the hidden layer")
    plt.ylabel("Error")
    plt.show()