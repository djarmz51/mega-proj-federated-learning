# client.py
import argparse
import requests
import time
import logging
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from utils import generate_synthetic_data, create_model, weights_to_json,json_to_weights

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - Client %(client_id)s - %(message)s')

SERVER_URL = "http://127.0.0.1:5000"

class FLClient:
    def __init__(self, client_id, server_url):
        self.client_id = client_id
        self.server_url = server_url
        self.model = create_model()
        self.logger = logging.getLogger(f"Client_{client_id}")
        self.logger.info(f"Initializing client with ID: {self.client_id}")

        # Load and preprocess local data
        self.X_train, self.y_train = self._load_data()

    def _load_data(self):
        """Loads and prepares the client's local dataset."""
        df = generate_synthetic_data(client_id=self.client_id, n_samples=np.random.randint(800, 1200))
        X = df.drop("Outcome", axis=1)
        y = df["Outcome"]
        return X, y

    def get_global_model(self):
        """Fetches the current global model from the server."""
        try:
            response = requests.get(f"{self.server_url}/get_model")
            response.raise_for_status()
            data = response.json()
            self.model.set_weights(json_to_weights(data['model_weights']))
            self.logger.info("Successfully fetched and updated local model with global weights.")
            return True
        except requests.exceptions.RequestException as e:
            self.logger.error(f"Could not fetch model from server: {e}")
            return False

    def train_local_model(self, epochs=3, batch_size=32):
        """Trains the model on the client's local data."""
        self.logger.info("Starting local training...")
        self.model.fit(
            self.X_train,
            self.y_train,
            epochs=epochs,
            batch_size=batch_size,
            verbose=0 # Suppress verbose output for cleaner logs
        )
        self.logger.info("Local training finished.")
        return len(self.X_train) # Return number of samples used for training

    def send_model_update(self, sample_count):
        """Sends the locally trained model weights to the server."""
        try:
            payload = {
                "client_id": self.client_id,
                "model_weights": weights_to_json(self.model.get_weights()),
                "sample_count": sample_count
            }
            response = requests.post(f"{self.server_url}/submit_update", json=payload)
            response.raise_for_status()
            self.logger.info("Successfully sent model update to server.")
            return True
        except requests.exceptions.RequestException as e:
            self.logger.error(f"Could not send model update to server: {e}")
            return False

    def run_training_round(self):
        """Executes one full round of federated learning."""
        self.logger.info("--- Starting New Training Round ---")
        if self.get_global_model():
            sample_count = self.train_local_model()
            self.send_model_update(sample_count)
            self.logger.info("--- Training Round Finished ---")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Federated Learning Client")
    parser.add_argument("client_id", type=int, help="Unique ID for the client")
    args = parser.parse_args()
    
    # Add client_id to the logger's format
    for handler in logging.root.handlers:
        handler.setFormatter(logging.Formatter(f'%(asctime)s - Client {args.client_id} - %(message)s'))
        
    client = FLClient(client_id=args.client_id, server_url=SERVER_URL)
    
    # In a real-world scenario, this would be a long-running process
    # that waits for server commands. Here we simulate one round.
    client.run_training_round()