# server.py
import flask
import logging
import numpy as np
import tensorflow as tf
from threading import Lock
from utils import create_model, weights_to_json, json_to_weights

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# --- Server State ---
app = flask.Flask(__name__)
global_model = create_model()
server_lock = Lock()

# In-memory storage for client updates
client_updates = []
MIN_CLIENTS_FOR_AGGREGATION = 3

@app.route("/")
def index():
    return "<h1>Federated Learning Server is Running</h1>"

@app.route("/get_model", methods=["GET"])
def get_model():
    """Sends the current global model weights to a client."""
    with server_lock:
        logging.info("Server: A client requested the global model.")
        return flask.jsonify({
            "model_weights": weights_to_json(global_model.get_weights())
        })

@app.route("/submit_update", methods=["POST"])
def submit_update():
    """Receives a model update from a client and aggregates it."""
    data = flask.request.get_json()
    client_id = data.get("client_id", "Unknown")
    sample_count = data.get("sample_count", 0)
    
    if "model_weights" not in data or sample_count == 0:
        logging.error(f"Server: Invalid update received from client {client_id}.")
        return flask.jsonify({"status": "error", "message": "Invalid payload"}), 400

    logging.info(f"Server: Received update from Client {client_id} with {sample_count} samples.")
    
    # Convert received weights back to numpy arrays
    received_weights = json_to_weights(data["model_weights"])
    
    with server_lock:
        client_updates.append({
            "weights": received_weights,
            "sample_count": sample_count
        })
        logging.info(f"Server: {len(client_updates)}/{MIN_CLIENTS_FOR_AGGREGATION} updates received for this round.")

        # Check if enough updates have been received to perform aggregation
        if len(client_updates) >= MIN_CLIENTS_FOR_AGGREGATION:
            logging.info("Server: Minimum clients reached. Aggregating model updates...")
            aggregate_models()
            client_updates.clear() # Clear updates for the next round
            logging.info("Server: Aggregation complete. Ready for next round.")
    
    return flask.jsonify({"status": "success"})

def aggregate_models():
    """
    Applies the Federated Averaging (FedAvg) algorithm.
    It computes a weighted average of the client model weights.
    """
    if not client_updates:
        return

    # Extract weights and sample counts from client updates
    all_weights = [update["weights"] for update in client_updates]
    sample_counts = [update["sample_count"] for update in client_updates]
    total_samples = sum(sample_counts)
    
    # Initialize a list to hold the averaged weights
    averaged_weights = []

    # Iterate through each layer's weights
    for i in range(len(all_weights[0])):
        # Calculate the weighted average for the weights of layer 'i'
        layer_weights = np.array([client_w[i] * (client_sc / total_samples) for client_w, client_sc in zip(all_weights, sample_counts)])
        averaged_layer_weights = np.sum(layer_weights, axis=0)
        averaged_weights.append(averaged_layer_weights)

    # Update the global model with the new averaged weights
    global_model.set_weights(averaged_weights)
    logging.info("Server: Global model has been updated with aggregated weights.")


if __name__ == "__main__":
    # Note: In a production environment, use a proper WSGI server like Gunicorn or uWSGI
    app.run(host="0.0.0.0", port=5000, debug=False)