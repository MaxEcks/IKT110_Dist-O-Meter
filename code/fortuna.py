import os
import json
import random
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(os.path.dirname(BASE_DIR), "data")
CSV_PATH = os.path.join(DATA_DIR, "measurements.csv")
PARAM_PATH = os.path.join(DATA_DIR, "model_params.json")

def load_measurements(p):
    """
    This function loads measurement data from a CSV file, ensuring that
    all numerical values are correctly formatted as floats.
    """
    df = pd.read_csv(p, sep=';')
    for c in df.columns:
        df[c] = df[c].astype(str).str.replace(",", ".").str.replace(" ", "")
        df[c] = df[c].astype(float)
    return df

def model(a, c, m, n, alpha, beta, base):
    """
    This function implements the distance prediction model based on the
    FORTUNA algorithm. It takes the following parameters:
    - alpha: angle alpha in degrees
    - beta: angle beta in degrees
    - base: the base distance
    - a, c, m, n: model parameters where
        a: scaling factor
        c: offset
        m: (alpha) angle adjustment factor (denominator)
        n: (beta) angle adjustment factor (denominator)
    """
    a_r = np.radians(alpha)
    b_r = np.radians(beta)
    denom = np.sin(m * a_r + n * b_r)
    denom = denom if abs(denom) >= 1e-6 else 1e-6   # avoid div by zero
    num = base * np.sin(b_r)
    return a * (num/denom) + c

def train_loop(X, y, n_iters=100000, seed=42):
    """
    This function performs a simple random search to optimize the model
    parameters (a, c, m, n) by minimizing the mean squared error between the
    predicted distances and the actual distances from the dataset.
    """
    random.seed(seed)
    best_loss, best = 0.0, None
    for _ in range(n_iters):
        a = random.uniform(0.5, 2.0)
        c = random.uniform(-50.0, 50.0)
        m = random.uniform(0.9, 1.1)
        n = random.uniform(0.9, 1.1)
        s=0.0
        for i in range(len(X)):
            y_hat = model(a, c, m, n, X[i,0], X[i,1], X[i,2])
            s += (y_hat - y[i])**2
        loss = s / len(X)
        if loss < best_loss or best_loss == 0.0:
            best_loss, best = loss, (a,c,m,n)

    return best[0], best[1], best[2], best[3], best_loss

if __name__ == "__main__":
    """
    To get the best parameters, run this script. It will read the measurement
    data from 'data/measurements.csv', perform the training loop to find the
    optimal parameters, and save them to 'data/model_params.json'.
    "user_interface.py" can then use these parameters for uncertainty estimation.
    """
    df = load_measurements(CSV_PATH)
    X = df[["alpha","beta","base"]].to_numpy()
    y = df["real_distance"].to_numpy()
    a,c,m,n,mse = train_loop(X,y)
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(PARAM_PATH,"w",encoding="utf-8") as f:
        json.dump({"a":a,"c":c,"m":m,"n":n,"mse":mse}, f, indent=2)
    print("saved:", PARAM_PATH, "|", a,c,m,n,mse)