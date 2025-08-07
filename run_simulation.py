# run_simulation.py
import subprocess
import time
import requests
import logging
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from utils import create_model, generate_synthetic_data, json_to_weights

logging.basicConfig(level=logging.INFO, format='%(asctime)s - SIMULATOR - %(message)s')

# --- Simulation Configuration ---
SERVER_URL = "http://127.0.0.1:5000"
NUM_CLIENTS = 4
NUM_ROUNDS = 10

def start_server():
    """Starts the Flask server in a separate process."""
    logging.info("Starting Flask server...")
    server_process = subprocess.Popen(["python", "server.py"])
    # Wait for the server to be ready
    for _ in range(10):
        try:
            requests.get(SERVER_URL)
            logging.info("Server is up and running.")
            return server_process
        except requests.ConnectionError:
            time.sleep(1)
    raise RuntimeError("Failed to start the server.")

def run_client_process(client_id):
    """Runs a single client script in a separate process."""
    logging.info(f"Starting client process for client {client_id}...")
    return subprocess.Popen(["python", "client.py", str(client_id)])

def evaluate_global_model(x_test, y_test):
    """Evaluates the current global model on the test set."""
    try:
        response = requests.get(f"{SERVER_URL}/get_model")
        response.raise_for_status()
        data = response.json()
        
        model = create_model()
        model.set_weights(json_to_weights(data['model_weights']))
        
        loss, accuracy = model.evaluate(x_test, y_test, verbose=0)
        return loss, accuracy
    except requests.exceptions.RequestException as e:
        logging.error(f"Failed to evaluate global model: {e}")
        return None, None

def run_federated_simulation(x_test, y_test):
    """Orchestrates the entire federated learning simulation."""
    server_process = start_server()
    
    history = {'accuracy': [], 'loss': []}

    try:
        for round_num in range(1, NUM_ROUNDS + 1):
            logging.info(f"\n{'='*20} ROUND {round_num}/{NUM_ROUNDS} {'='*20}")
            
            # In a real system, you might select a subset of clients. Here we use all.
            client_processes = [run_client_process(i) for i in range(NUM_CLIENTS)]
            
            # Wait for all client processes to complete their round
            for p in client_processes:
                p.wait(timeout=120) # Add a timeout to prevent hanging

            logging.info(f"All clients finished Round {round_num}. Waiting for server aggregation...")
            # Server aggregates automatically when enough updates are received.
            # We add a small delay to ensure aggregation completes.
            time.sleep(3) 
            
            # Evaluate the global model after each round
            loss, accuracy = evaluate_global_model(x_test, y_test)
            if accuracy is not None:
                logging.info(f"Global Model Evaluation - Round {round_num}: Loss={loss:.4f}, Accuracy={accuracy:.4f}")
                history['accuracy'].append(accuracy)
                history['loss'].append(loss)
                
    finally:
        logging.info("Simulation finished. Terminating server.")
        server_process.terminate()
        server_process.wait()
        
    return history

def train_centralized_model(all_data):
    """Trains a standard, centralized model for comparison."""
    logging.info("\n--- Training Centralized Model for Comparison ---")
    df_all = pd.concat(all_data, ignore_index=True)
    X = df_all.drop("Outcome", axis=1)
    y = df_all["Outcome"]
    
    # Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
        
    model = create_model()
    history = model.fit(
        X_train, y_train,
        epochs=30, # Train for more epochs as data is larger
        batch_size=32,
        validation_data=(X_test, y_test),
        verbose=1
    )
    
    loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
    logging.info(f"Centralized Model Performance: Loss={loss:.4f}, Accuracy={accuracy:.4f}")
    return accuracy

def plot_history(fl_history, centralized_accuracy):
    """Visualizes the training progress."""
    plt.figure(figsize=(12, 5))

    # Plot accuracy
    plt.subplot(1, 2, 1)
    plt.plot(range(1, len(fl_history['accuracy']) + 1), fl_history['accuracy'], marker='o', label='Federated Model')
    plt.axhline(y=centralized_accuracy, color='r', linestyle='--', label=f'Centralized Model ({centralized_accuracy:.2f})')
    plt.title('Model Accuracy Comparison')
    plt.xlabel('Federated Round')
    plt.ylabel('Accuracy')
    plt.grid(True)
    plt.legend()
    
    # Plot loss
    plt.subplot(1, 2, 2)
    plt.plot(range(1, len(fl_history['loss']) + 1), fl_history['loss'], marker='o', color='orange', label='Federated Model Loss')
    plt.title('Federated Model Loss')
    plt.xlabel('Federated Round')
    plt.ylabel('Loss')
    plt.grid(True)
    plt.legend()
    
    plt.tight_layout()
    plt.savefig("federated_vs_centralized_performance.png")
    logging.info("Performance plot saved to 'federated_vs_centralized_performance.png'")
    plt.show()

if __name__ == "__main__":
    # Generate a hold-out test set from a combined distribution
    all_client_data = [generate_synthetic_data(client_id=i, n_samples=250) for i in range(NUM_CLIENTS)]
    test_df = pd.concat(all_client_data, ignore_index=True)
    X_test_global = test_df.drop("Outcome", axis=1)
    y_test_global = test_df["Outcome"]
    
    # 1. Run Federated Learning Simulation
    fl_history = run_federated_simulation(X_test_global, y_test_global)
    
    # 2. Train and Evaluate Centralized Model
    # We use the same data generation process for a fair comparison
    client_train_data = [generate_synthetic_data(client_id=i) for i in range(NUM_CLIENTS)]
    centralized_accuracy = train_centralized_model(client_train_data)
    
    # 3. Visualize and Compare
    if fl_history['accuracy']:
        plot_history(fl_history, centralized_accuracy)