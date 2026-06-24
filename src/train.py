import os
import joblib
from dataset_loader import load_mnist_data
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt

def train():
    os.makedirs('models', exist_ok=True)
    os.makedirs('reports', exist_ok=True)

    (x_train, y_train), (x_test, y_test) = load_mnist_data()
    
    print("Training MLPClassifier on MNIST data...")
    # Using a simple architecture to keep training fast but effective
    model = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=20, alpha=1e-4,
                          solver='adam', verbose=10, random_state=42,
                          learning_rate_init=0.001)
    
    model.fit(x_train, y_train)
    
    # Validation
    val_pred = model.predict(x_test)
    val_acc = accuracy_score(y_test, val_pred)
    print(f"Validation Accuracy: {val_acc:.4f}")
    
    joblib.dump(model, 'models/digit_model.pkl')
    
    # Dummy plot to satisfy the output requirement
    plt.bar(['Validation Accuracy'], [val_acc])
    plt.ylim(0, 1)
    plt.title('Model Accuracy')
    plt.savefig('reports/accuracy.png')
    plt.close()
    
    print("Training complete.")

if __name__ == "__main__":
    train()
