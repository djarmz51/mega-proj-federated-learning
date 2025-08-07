# utils.py
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

NUM_CLIENTS = 4
NUM_FEATURES = 8

def generate_synthetic_data(client_id: int, n_samples: int = 1000):
    """
    Generates a synthetic clinical dataset for a specific client.
    Introduces slight variations in data distribution for each client to simulate
    a realistic non-IID (Not Independent and Identically Distributed) scenario.
    """
    # Create a base dataset with some class separation
    X, y = make_classification(
        n_samples=n_samples,
        n_features=NUM_FEATURES,
        n_informative=5,
        n_redundant=1,
        n_classes=2,
        n_clusters_per_class=2,
        flip_y=0.05,
        class_sep=0.8 + client_id * 0.2, # Vary data quality per client
        random_state=42 + client_id,
    )

    # Scale features
    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    # Assign clinical feature names
    feature_names = [
        "Age", "BMI", "Glucose", "BloodPressure", "Insulin",
        "SkinThickness", "DiabetesPedigreeFunction", "Pregnancies"
    ]
    df = pd.DataFrame(X, columns=feature_names[:NUM_FEATURES])
    df["Outcome"] = y

    print(f"[Client {client_id}] Data generated. Shape: {df.shape}, Diabetes cases: {df['Outcome'].sum()}")
    return df

def create_model():
    """Defines and compiles the Keras model architecture."""
    model = tf.keras.models.Sequential([
        tf.keras.layers.Input(shape=(NUM_FEATURES,)),
        tf.keras.layers.Dense(16, activation='relu'),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(8, activation='relu'),
        tf.keras.layers.Dense(1, activation='sigmoid')
    ])
    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    return model

def weights_to_json(weights: list):
    """Serializes a list of numpy arrays into a list of lists for JSON."""
    return [w.tolist() for w in weights]

def json_to_weights(json_list: list):
    """Deserializes a list of lists into a list of numpy arrays."""
    return [np.array(w) for w in json_list]