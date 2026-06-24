from sklearn.datasets import fetch_openml
import numpy as np
from sklearn.model_selection import train_test_split

def load_mnist_data():
    print("Downloading/Loading MNIST from OpenML...")
    # Fetch MNIST dataset (returns flattened 784-pixel arrays)
    mnist = fetch_openml('mnist_784', version=1, as_frame=False, parser='auto')
    
    X = mnist.data.astype('float32') / 255.0
    y = mnist.target.astype('int64')
    
    # Split into train/test
    x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=10000, random_state=42)
    
    return (x_train, y_train), (x_test, y_test)
