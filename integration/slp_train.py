import argparse
import time
import random
import os

def train(epochs, lr, name):
    print(f"[{name}] Starting training on Process ID: {os.getpid()}")
    print(f"[{name}] Simulated Device: {os.environ.get('CUDA_VISIBLE_DEVICES', 'CPU')}")
    
    # Simulate a tiny dataset
    data = [random.random() for _ in range(100)]
    weights = 0.5
    
    for e in range(epochs):
        # Fake computation delay
        time.sleep(0.5) 
        
        # Tiny "forward pass"
        loss = sum((x * weights - 0.5)**2 for x in data) / len(data)
        
        # Tiny "update"
        weights -= lr * 0.01
        
        print(f"[{name}] Epoch {e+1}/{epochs} | Loss: {loss:.4f}")

    print(f"[{name}] Training Complete.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--name", type=str, default="model")
    args = parser.parse_args()
    
    train(args.epochs, args.lr, args.name)