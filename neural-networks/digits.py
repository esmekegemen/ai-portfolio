"""EEE 443/543 - Assignment 3: MNIST digit recognition.
Place the two MNIST CSV files beside this script, or use --data-dir.
Use --smoke-test for a small test or --resume to continue a run.
Run 9 defaults to 5 epochs, matching the recorded early termination.
"""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from contextlib import nullcontext
# Limit BLAS threads for small, frequent matrix operations.
for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[variable] = "1"
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    from threadpoolctl import threadpool_limits
    HAS_THREADPOOLCTL = True
except ImportError:
    HAS_THREADPOOLCTL = False
CLASS_ORDER = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 0])
# Bias b is equivalent to the threshold convention b = -theta.
def encode_labels(labels, case):
    # Convert digit labels to output neuron indices
    indices = (labels.astype(np.int32) - 1) % 10
    # Select the background target value
    negative_value = -1.0 if case == 1 else 0.0
    targets = np.full(
        (len(labels), 10),
        negative_value,
        dtype=np.float32
    )
    targets[np.arange(len(labels)), indices] = 1.0
    return targets
def tanh(z):
    return np.tanh(z)
def relu(z):
    return np.maximum(0.0, z)
def sigmoid(z):
    # Numerically stable sigmoid
    e = np.exp(-np.abs(z))
    return np.where(z >= 0, 1.0 / (1.0 + e), e / (1.0 + e))
def tanh_derivative(a):
    return 1.0 - a ** 2
def relu_derivative(a):
    return (a > 0).astype(np.float32)
def sigmoid_derivative(a):
    return a * (1.0 - a)
def initialize_weights(N, seed=42):
    rng = np.random.default_rng(seed)
    W1 = rng.uniform(
        -0.01, 0.01, size=(784, N)
    ).astype(np.float32)
    b1 = np.zeros(N, dtype=np.float32)
    W2 = rng.uniform(
        -0.01, 0.01, size=(N, 10)
    ).astype(np.float32)
    b2 = np.zeros(10, dtype=np.float32)
    return W1, b1, W2, b2
def forward_dense(x, W1, b1, W2, b2, case):
    z1 = x @ W1 + b1
    if case == 1:
        a1 = tanh(z1)
    else:
        a1 = relu(z1)
    z2 = a1 @ W2 + b2
    if case == 1:
        output = tanh(z2)
    else:
        output = sigmoid(z2)
    return a1, output
def forward_sparse(idx, values, W1, b1, W2, b2, case):
    # Only multiply nonzero input pixels
    z1 = values @ W1[idx] + b1
    if case == 1:
        a1 = tanh(z1)
    else:
        a1 = relu(z1)
    z2 = a1 @ W2 + b2
    if case == 1:
        output = tanh(z2)
    else:
        output = sigmoid(z2)
    return a1, output
def online_step(x, target, params, case, eta, idx=None):
    W1, b1, W2, b2 = params
    if idx is None:
        active_weights = W1
    else:
        active_weights = W1[idx]
    # Forward propagation
    z1 = x @ active_weights + b1
    if case == 1:
        a1 = tanh(z1)
    else:
        a1 = relu(z1)
    z2 = a1 @ W2 + b2
    if case == 1:
        output = tanh(z2)
    else:
        output = sigmoid(z2)
    # Error calculation
    error = output - target
    loss = 0.5 * np.dot(error, error)
    # Backpropagation
    if case == 1:
        delta2 = error * tanh_derivative(output)
        delta1 = (W2 @ delta2) * tanh_derivative(a1)
    else:
        delta2 = error * sigmoid_derivative(output)
        delta1 = (W2 @ delta2) * relu_derivative(a1)
    # Weight and bias updates
    W2 -= eta * np.outer(a1, delta2)
    b2 -= eta * delta2
    if idx is None:
        W1 -= eta * np.outer(x, delta1)
    else:
        # Update only weights connected to nonzero inputs
        active_weights -= eta * np.outer(x, delta1)
        W1[idx] = active_weights
    b1 -= eta * delta1
    return float(loss)
def benchmark_online(N, case, sparse, samples=1000):
    params = initialize_weights(N, seed=42)
    D = D_train_case1 if case == 1 else D_train_case2
    rng = np.random.default_rng(42)
    samples = min(samples, len(X_train))
    order = rng.permutation(len(X_train))[:samples]
    context = (
        threadpool_limits(limits=1, user_api="blas")
        if HAS_THREADPOOLCTL
        else nullcontext()
    )
    with context:
        for i in order[:20]:
            if sparse:
                online_step(
                    nonzero_values[i],
                    D[i],
                    params,
                    case,
                    0.01,
                    nonzero_indices[i]
                )
            else:
                online_step(
                    X_train[i],
                    D[i],
                    params,
                    case,
                    0.01
                )
        # Reset weights after warm-up
        params = initialize_weights(N, seed=42)
        start = time.perf_counter()
        for i in order:
            if sparse:
                online_step(
                    nonzero_values[i],
                    D[i],
                    params,
                    case,
                    0.01,
                    nonzero_indices[i]
                )
            else:
                online_step(
                    X_train[i],
                    D[i],
                    params,
                    case,
                    0.01
                )
        elapsed = time.perf_counter() - start
    estimated_epoch = elapsed * len(X_train) / samples
    return elapsed, estimated_epoch
def evaluate_model(X, y, D, params, case, chunk_size=1000):
    W1, b1, W2, b2 = params
    total_error = 0.0
    predictions = []
    for start in range(0, len(X), chunk_size):
        end = start + chunk_size
        _, output = forward_dense(
            X[start:end], W1, b1, W2, b2, case
        )
        # Assignment-specific squared error
        error = D[start:end] - output
        total_error += 0.5 * np.sum(
            error ** 2, dtype=np.float64
        )
        # Convert output indices to digit labels
        predicted = CLASS_ORDER[np.argmax(output, axis=1)]
        predictions.append(predicted)
    predictions = np.concatenate(predictions)
    correct = predictions == y
    accuracy = 100.0 * np.mean(correct)
    misclassified = np.bincount(
        y[~correct], minlength=10
    )
    return {
        "average_error": float(total_error / len(X)),
        "accuracy": float(accuracy),
        "total_misclassified": int(np.sum(~correct)),
        "misclassified_per_class": misclassified.tolist()
    }
def measure_inference_time(params, case):
    W1, b1, W2, b2 = params
    for x in X_test[:20]:
        forward_dense(x, W1, b1, W2, b2, case)
    start = time.perf_counter()
    for x in X_test:
        _, output = forward_dense(
            x, W1, b1, W2, b2, case
        )
        predicted = CLASS_ORDER[np.argmax(output)]
    elapsed = time.perf_counter() - start
    return elapsed / len(X_test)
def save_json(path, data):
    temp_path = path + ".tmp"
    with open(temp_path, "w") as f:
        json.dump(data, f, indent=4)
    os.replace(temp_path, path)
def save_checkpoint(path, params, epoch,
                    loss_history, cpu_history,
                    wall_history, config):
    W1, b1, W2, b2 = params
    temp_path = path + ".tmp.npz"
    np.savez(
        temp_path,
        W1=W1,
        b1=b1,
        W2=W2,
        b2=b2,
        epoch=epoch,
        loss_history=np.array(loss_history),
        cpu_history=np.array(cpu_history),
        wall_history=np.array(wall_history),
        config=json.dumps(config, sort_keys=True)
    )
    os.replace(temp_path, path)
def run_online_experiment(run_id, N, case, eta,
                          epochs=50, seed=42,
                          decay_every=0):
    config = {
        "run_id": run_id,
        "N": N,
        "case": case,
        "eta": eta,
        "seed": seed,
        "momentum": 0.0,
        "batch_size": 1
    }
    if decay_every > 0:
        config["decay_every"] = decay_every
        config["decay_factor"] = 0.9
        config["minimum_eta"] = 0.01
    checkpoint_path = os.path.join(
        CHECKPOINT_DIR, f"run_{run_id:02d}.npz"
    )
    result_path = os.path.join(
        RESULTS_DIR, f"run_{run_id:02d}.json"
    )
    D_train = D_train_case1 if case == 1 else D_train_case2
    D_test = D_test_case1 if case == 1 else D_test_case2
    if os.path.isfile(result_path):
        with open(result_path, "r") as f:
            result = json.load(f)
        if (result["config"] == config
                and result["epochs"] == epochs):
            print(f"Run {run_id} already completed.")
            return result
    params = initialize_weights(N, seed)
    start_epoch = 0
    loss_history = []
    cpu_history = []
    wall_history = []
    # Resume the same experiment if a checkpoint exists
    if os.path.isfile(checkpoint_path):
        with np.load(checkpoint_path) as checkpoint:
            saved_config = json.loads(
                checkpoint["config"].item()
            )
            if saved_config != config:
                raise ValueError("Checkpoint configuration mismatch")
            params = tuple(
                checkpoint[name].copy()
                for name in ["W1", "b1", "W2", "b2"]
            )
            start_epoch = int(checkpoint["epoch"].item())
            loss_history = checkpoint["loss_history"].tolist()
            cpu_history = checkpoint["cpu_history"].tolist()
            wall_history = checkpoint["wall_history"].tolist()
        if start_epoch > epochs:
            raise ValueError("Checkpoint exceeds epoch limit")
        print(f"Resuming Run {run_id} from epoch {start_epoch}")
    print("\n" + "=" * 65)
    print(f"RUN {run_id} | N={N} | Case={case} | eta={eta}")
    print("=" * 65)
    context = (
        threadpool_limits(limits=1, user_api="blas")
        if HAS_THREADPOOLCTL
        else nullcontext()
    )
    with context:
        # Training loop
        for epoch in range(start_epoch, epochs):
            wall_start = time.perf_counter()
            cpu_start = time.process_time()
            # Reproducible shuffling for each epoch
            rng = np.random.default_rng(seed + epoch)
            order = rng.permutation(len(X_train))
            total_loss = 0.0
            for step, i in enumerate(order):
                # Global update index across all epochs
                global_step = epoch * len(X_train) + step
                if decay_every > 0:
                    current_eta = rate_at_step(
                        eta,
                        global_step,
                        decay_every
                    )
                else:
                    current_eta = eta
                loss = online_step(
                    nonzero_values[i],
                    D_train[i],
                    params,
                    case,
                    current_eta,
                    idx=nonzero_indices[i]
                )
                total_loss += loss
            average_loss = total_loss / len(X_train)
            cpu_elapsed = time.process_time() - cpu_start
            wall_elapsed = time.perf_counter() - wall_start
            if not np.isfinite(average_loss):
                raise FloatingPointError("Non-finite training loss")
            loss_history.append(average_loss)
            cpu_history.append(cpu_elapsed)
            wall_history.append(wall_elapsed)
            # Save progress after every epoch
            save_checkpoint(
                checkpoint_path,
                params,
                epoch + 1,
                loss_history,
                cpu_history,
                wall_history,
                config
            )
            print(
                f"Epoch {epoch + 1:02d}/{epochs} | "
                f"Error: {average_loss:.6f} | "
                f"Time: {wall_elapsed:.2f} s",
                flush=True
            )
        # Final evaluation
        train_metrics = evaluate_model(
            X_train, y_train, D_train, params, case
        )
        test_metrics = evaluate_model(
            X_test, y_test, D_test, params, case
        )
        inference_time = measure_inference_time(
            params, case
        )
    result = {
        "config": config,
        "epochs": len(loss_history),
        "train": train_metrics,
        "test": test_metrics,
        "average_cpu_time_per_epoch": float(np.mean(cpu_history)),
        "average_wall_time_per_epoch": float(np.mean(wall_history)),
        "total_training_time": float(np.sum(wall_history)),
        "total_cpu_time": float(np.sum(cpu_history)),
        "inference_time_per_sample": float(inference_time),
        "loss_history": loss_history,
        "cpu_history": cpu_history,
        "wall_history": wall_history
    }
    save_json(result_path, result)
    print("\nFINAL RESULTS")
    print(f"Training accuracy: {train_metrics['accuracy']:.2f}%")
    print(f"Test accuracy: {test_metrics['accuracy']:.2f}%")
    print(f"Training error: {train_metrics['average_error']:.6f}")
    print(f"Test error: {test_metrics['average_error']:.6f}")
    print(f"Total training time: {result['total_training_time']:.2f} s")
    print(f"Inference time: {inference_time * 1000:.4f} ms")
    print("Results saved successfully.\n")
    return result
def advanced_step(X, D, params, velocities,
                  case, eta, alpha=0.0, idx=None):
    W1, b1, W2, b2 = params
    X = np.atleast_2d(X)
    D = np.atleast_2d(D)
    B = X.shape[0]
    # Forward propagation
    active_weights = W1 if idx is None else W1[idx]
    z1 = X @ active_weights + b1
    if case == 1:
        a1 = tanh(z1)
    else:
        a1 = relu(z1)
    z2 = a1 @ W2 + b2
    if case == 1:
        output = tanh(z2)
    else:
        output = sigmoid(z2)
    # Average squared error
    error = output - D
    loss = 0.5 * np.sum(error ** 2) / B
    # Backpropagation
    if case == 1:
        delta2 = error * tanh_derivative(output)
        delta1 = (delta2 @ W2.T) * tanh_derivative(a1)
    else:
        delta2 = error * sigmoid_derivative(output)
        delta1 = (delta2 @ W2.T) * relu_derivative(a1)
    # Average gradients across the batch
    gW1 = (X.T @ delta1) / B
    gb1 = np.mean(delta1, axis=0)
    gW2 = (a1.T @ delta2) / B
    gb2 = np.mean(delta2, axis=0)
    gradients = (gW1, gb1, gW2, gb2)
    # Weight updates
    for k, (p, g, v) in enumerate(
        zip(params, gradients, velocities)
    ):
        if alpha != 0.0:
            # Preserve momentum for all parameters
            v *= alpha
            if k == 0 and idx is not None:
                v[idx] -= eta * g
            else:
                v -= eta * g
            p += v
        else:
            if k == 0 and idx is not None:
                p[idx] -= eta * g
            else:
                p -= eta * g
    return float(loss)
def run_advanced_experiment(
    run_id, N, case, eta,
    alpha=0.0, batch_size=1,
    epochs=50, seed=42
):
    config = {
        "run_id": run_id,
        "N": N,
        "case": case,
        "eta": eta,
        "seed": seed,
        "momentum": alpha,
        "batch_size": batch_size
    }
    checkpoint_path = os.path.join(
        CHECKPOINT_DIR, f"run_{run_id:02d}.npz"
    )
    result_path = os.path.join(
        RESULTS_DIR, f"run_{run_id:02d}.json"
    )
    D_train = D_train_case1 if case == 1 else D_train_case2
    D_test = D_test_case1 if case == 1 else D_test_case2
    if os.path.isfile(result_path):
        with open(result_path, "r") as f:
            result = json.load(f)
        if (result["config"] == config
                and result["epochs"] == epochs):
            print(f"Run {run_id} already completed.")
            return result
    params = initialize_weights(N, seed)
    velocities = [
        np.zeros_like(p) for p in params
    ]
    start_epoch = 0
    loss_history = []
    cpu_history = []
    wall_history = []
    # Resume interrupted experiments
    if os.path.isfile(checkpoint_path):
        with np.load(checkpoint_path) as checkpoint:
            saved_config = json.loads(
                checkpoint["config"].item()
            )
            if saved_config != config:
                raise ValueError("Checkpoint configuration mismatch")
            params = tuple(
                checkpoint[name].copy()
                for name in ["W1", "b1", "W2", "b2"]
            )
            velocities = [
                checkpoint[f"v{k}"].copy()
                for k in range(4)
            ]
            start_epoch = int(checkpoint["epoch"].item())
            loss_history = checkpoint["loss_history"].tolist()
            cpu_history = checkpoint["cpu_history"].tolist()
            wall_history = checkpoint["wall_history"].tolist()
        if start_epoch > epochs:
            raise ValueError("Checkpoint exceeds epoch limit")
        print(f"Resuming from epoch {start_epoch}")
    print("\n" + "=" * 65)
    print(f"RUN {run_id} | N={N} | Case={case}")
    print(f"eta={eta} | alpha={alpha} | B={batch_size}")
    print("=" * 65)
    context = (
        threadpool_limits(limits=1, user_api="blas")
        if HAS_THREADPOOLCTL
        else nullcontext()
    )
    with context:
        for epoch in range(start_epoch, epochs):
            wall_start = time.perf_counter()
            cpu_start = time.process_time()
            rng = np.random.default_rng(seed + epoch)
            order = rng.permutation(len(X_train))
            total_loss = 0.0
            if batch_size == 1:
                # Online learning with sparse inputs
                for i in order:
                    loss = advanced_step(
                        nonzero_values[i],
                        D_train[i],
                        params,
                        velocities,
                        case,
                        eta,
                        alpha,
                        idx=nonzero_indices[i]
                    )
                    total_loss += loss
            else:
                # Vectorized mini-batch learning
                for start in range(
                    0, len(order), batch_size
                ):
                    ids = order[start:start + batch_size]
                    loss = advanced_step(
                        X_train[ids],
                        D_train[ids],
                        params,
                        velocities,
                        case,
                        eta,
                        alpha
                    )
                    total_loss += loss * len(ids)
            average_loss = total_loss / len(X_train)
            cpu_elapsed = time.process_time() - cpu_start
            wall_elapsed = time.perf_counter() - wall_start
            if not np.isfinite(average_loss):
                raise FloatingPointError(
                    "Non-finite training loss"
                )
            loss_history.append(average_loss)
            cpu_history.append(cpu_elapsed)
            wall_history.append(wall_elapsed)
            # Save weights and momentum state
            W1, b1, W2, b2 = params
            temp_path = checkpoint_path + ".tmp.npz"
            np.savez(
                temp_path,
                W1=W1,
                b1=b1,
                W2=W2,
                b2=b2,
                v0=velocities[0],
                v1=velocities[1],
                v2=velocities[2],
                v3=velocities[3],
                epoch=epoch + 1,
                loss_history=np.array(loss_history),
                cpu_history=np.array(cpu_history),
                wall_history=np.array(wall_history),
                config=json.dumps(config, sort_keys=True)
            )
            os.replace(temp_path, checkpoint_path)
            print(
                f"Epoch {epoch + 1:02d}/{epochs} | "
                f"Error: {average_loss:.6f} | "
                f"Time: {wall_elapsed:.2f} s",
                flush=True
            )
        # Final evaluation
        train_metrics = evaluate_model(
            X_train, y_train, D_train, params, case
        )
        test_metrics = evaluate_model(
            X_test, y_test, D_test, params, case
        )
        inference_time = measure_inference_time(
            params, case
        )
    result = {
        "config": config,
        "epochs": len(loss_history),
        "train": train_metrics,
        "test": test_metrics,
        "average_cpu_time_per_epoch": float(np.mean(cpu_history)),
        "average_wall_time_per_epoch": float(np.mean(wall_history)),
        "total_training_time": float(np.sum(wall_history)),
        "total_cpu_time": float(np.sum(cpu_history)),
        "inference_time_per_sample": float(inference_time),
        "loss_history": loss_history,
        "cpu_history": cpu_history,
        "wall_history": wall_history
    }
    save_json(result_path, result)
    print("\nFINAL RESULTS")
    print(f"Training accuracy: {train_metrics['accuracy']:.2f}%")
    print(f"Test accuracy: {test_metrics['accuracy']:.2f}%")
    print(f"Training error: {train_metrics['average_error']:.6f}")
    print(f"Test error: {test_metrics['average_error']:.6f}")
    print(f"Total training time: {result['total_training_time']:.2f} s")
    print(f"Inference time: {inference_time * 1000:.4f} ms")
    print("Results saved successfully.")
    return result
def rate_at_step(eta, step, decay_every=0):
    # Decay by 10% at each interval, down to the original 0.01 floor.
    if decay_every == 0:
        return eta
    return max(0.01, eta * (0.9 ** (step // decay_every)))
def load_datasets(data_dir, smoke):
    global X_train, y_train, X_test, y_test
    global D_train_case1, D_test_case1, D_train_case2, D_test_case2
    global nonzero_indices, nonzero_values
    def read_split(filename, expected, limit):
        path = data_dir / filename
        data = pd.read_csv(path, header=None, dtype=np.uint8,
                           nrows=limit if smoke else None).to_numpy()
        if data.shape != (limit if smoke else expected, 785):
            raise ValueError(f"Unexpected MNIST shape for {path}: {data.shape}")
        y = data[:, 0].copy()
        if np.any(y > 9):
            raise ValueError(f"Invalid digit label in {path}")
        return data[:, 1:].astype(np.float32) / 255.0, y
    X_train, y_train = read_split("mnist_train.csv", 60000, 240)
    X_test, y_test = read_split("mnist_test.csv", 10000, 100)
    D_train_case1 = encode_labels(y_train, 1)
    D_test_case1 = encode_labels(y_test, 1)
    D_train_case2 = encode_labels(y_train, 2)
    D_test_case2 = encode_labels(y_test, 2)
    nonzero_indices = [np.flatnonzero(x) for x in X_train]
    nonzero_values = [x[idx] for x, idx in zip(X_train, nonzero_indices)]
    print(f"Training: {X_train.shape}; test: {X_test.shape}")
    print(f"Sparsity: {100 * (1 - np.mean([len(i) for i in nonzero_indices]) / 784):.2f}%")
def check_batch_gradient():
    # Compare batch update with the mean of independent sample updates,
    # each evaluated at the same initial parameters.
    for case in (1, 2):
        base = initialize_weights(400)
        targets = D_train_case1 if case == 1 else D_train_case2
        batch = tuple(p.copy() for p in base)
        velocities = [np.zeros_like(p) for p in batch]
        eta = 0.01
        advanced_step(X_train[:7], targets[:7], batch, velocities, case, eta)
        updates = [np.zeros_like(p, dtype=np.float64) for p in base]
        for i in range(7):
            single = tuple(p.copy() for p in base)
            online_step(X_train[i], targets[i], single, case, eta)
            for acc, p, initial in zip(updates, single, base):
                acc += p.astype(np.float64) - initial
        for actual, initial, update in zip(batch, base, updates):
            np.testing.assert_allclose(actual, initial + update / 7,
                                       atol=1e-6, rtol=1e-5)
        print(f"Batch gradient check, case {case}: PASSED")
def check_forward():
    for N in [400, 800]:
        W1, b1, W2, b2 = initialize_weights(N)
        for case in [1, 2]:
            max_difference = 0.0
            for i in range(100):
                h_dense, o_dense = forward_dense(
                    X_train[i], W1, b1, W2, b2, case
                )
                h_sparse, o_sparse = forward_sparse(
                    nonzero_indices[i],
                    nonzero_values[i],
                    W1, b1, W2, b2, case
                )
                difference = np.max(np.abs(o_dense - o_sparse))
                max_difference = max(max_difference, difference)
                assert np.allclose(
                    h_dense, h_sparse, atol=1e-6, rtol=1e-5
                )
                assert np.allclose(
                    o_dense, o_sparse, atol=1e-6, rtol=1e-5
                )
            print(f"N = {N}, Case = {case}")
            print(f"Maximum difference: {max_difference:.10f}")
            print("Equivalence test: PASSED\n")
def check_online():
    for N in [400, 800]:
        for case in [1, 2]:
            D = D_train_case1 if case == 1 else D_train_case2
            dense_params = initialize_weights(N, seed=42)
            sparse_params = initialize_weights(N, seed=42)
            max_loss_difference = 0.0
            for i in range(100):
                dense_loss = online_step(
                    X_train[i],
                    D[i],
                    dense_params,
                    case,
                    eta=0.01
                )
                sparse_loss = online_step(
                    nonzero_values[i],
                    D[i],
                    sparse_params,
                    case,
                    eta=0.01,
                    idx=nonzero_indices[i]
                )
                max_loss_difference = max(
                    max_loss_difference,
                    abs(dense_loss - sparse_loss)
                )
            print(f"\nN = {N}, Case = {case}")
            for name, dense, sparse in zip(
                ["W1", "b1", "W2", "b2"],
                dense_params,
                sparse_params
            ):
                max_difference = np.max(
                    np.abs(dense - sparse)
                )
                print(f"{name} difference: {max_difference:.10f}")
                assert np.allclose(
                    dense,
                    sparse,
                    atol=1e-5,
                    rtol=1e-4
                )
            print(f"Maximum loss difference: {max_loss_difference:.10f}")
            print("Backpropagation equivalence: PASSED")
def check_momentum():
    for N in [400, 800]:
        for case in [1, 2]:
            D = D_train_case1 if case == 1 else D_train_case2
            dense_params = initialize_weights(N, seed=42)
            sparse_params = initialize_weights(N, seed=42)
            dense_vel = [
                np.zeros_like(p) for p in dense_params
            ]
            sparse_vel = [
                np.zeros_like(p) for p in sparse_params
            ]
            for i in range(100):
                advanced_step(
                    X_train[i],
                    D[i],
                    dense_params,
                    dense_vel,
                    case,
                    eta=0.01,
                    alpha=0.9
                )
                advanced_step(
                    nonzero_values[i],
                    D[i],
                    sparse_params,
                    sparse_vel,
                    case,
                    eta=0.01,
                    alpha=0.9,
                    idx=nonzero_indices[i]
                )
            for dense, sparse in zip(
                dense_params, sparse_params
            ):
                np.testing.assert_allclose(
                    dense, sparse,
                    atol=1e-5,
                    rtol=1e-4
                )
            for dense, sparse in zip(
                dense_vel, sparse_vel
            ):
                np.testing.assert_allclose(
                    dense, sparse,
                    atol=1e-5,
                    rtol=1e-4
                )
            max_diff = max(
                np.max(np.abs(a - b))
                for a, b in zip(dense_params, sparse_params)
            )
            print(f"N={N}, Case={case}")
            print(f"Maximum difference: {max_diff:.10f}")
            print("Momentum equivalence: PASSED\n")
def run_benchmarks(smoke):
    rows = []
    samples = 100 if smoke else 1000
    for N in (400, 800):
        for case in (1, 2):
            dt, de = benchmark_online(N, case, False, samples)
            st, se = benchmark_online(N, case, True, samples)
            rows.append({"Hidden Neurons": N, "Case": case, "Samples": samples,
                         "Dense Time (s)": dt, "Sparse Time (s)": st,
                         "Dense Estimated Epoch (s)": de,
                         "Sparse Estimated Epoch (s)": se, "Speedup": dt/st})
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(RESULTS_DIR, "benchmark.csv"), index=False)
    print(table.to_string(index=False))
def run_decay_pilots():
    # Repeat the original training-only one-epoch schedule exploration.
    # The recovery runs below use the intervals selected in the original Colab runs.
    rows = []
    for N in (400, 800):
        for interval in (10, 100, 1000):
            params = initialize_weights(N, seed=42)
            order = np.random.default_rng(42).permutation(len(X_train))
            start = time.perf_counter()
            for step, i in enumerate(order):
                online_step(nonzero_values[i], D_train_case1[i], params, 1,
                            rate_at_step(0.05, step, interval), nonzero_indices[i])
            metrics = evaluate_model(X_train, y_train, D_train_case1, params, 1)
            rows.append({"Hidden Neurons": N, "Decay Interval": interval,
                         "Train Accuracy (%)": metrics["accuracy"],
                         "Train Error": metrics["average_error"],
                         "Elapsed Time (s)": time.perf_counter() - start})
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(RESULTS_DIR, "decay_pilot.csv"), index=False)
    print(table.to_string(index=False))
    for N in (400, 800):
        best = max((r for r in rows if r["Hidden Neurons"] == N),
                   key=lambda r: (r["Train Accuracy (%)"], -r["Train Error"]))
        print(f"Pilot-selected interval for N={N}: {best['Decay Interval']}")
def plot_first(result_1):
    plt.figure(figsize=(9, 5))
    plt.plot(
        range(1, len(result_1["loss_history"]) + 1),
        result_1["loss_history"],
        linewidth=2,
        label="Training error"
    )
    plt.xlabel("Epoch")
    plt.ylabel("Average squared error")
    plt.title("Run 1: N=400, Tanh-Tanh, Learning Rate=0.01")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        os.path.join(PLOTS_DIR, "run_01_learning_curve.png"),
        dpi=200
    )
    plt.close()
def recovery_report(online_results, recovery_results):
    recovery_rows = []
    for original, recovered in zip(
        [online_results[1], online_results[5]],
        recovery_results
    ):
        original_acc = original["test"]["accuracy"]
        recovered_acc = recovered["test"]["accuracy"]
        recovery_rows.append({
            "Original Run": original["config"]["run_id"],
            "Recovery Run": recovered["config"]["run_id"],
            "Hidden Neurons": recovered["config"]["N"],
            "Original Accuracy (%)": original_acc,
            "Recovered Accuracy (%)": recovered_acc,
            "Improvement (pp)": recovered_acc - original_acc,
            "Original Train Error": original["train"]["average_error"],
            "Recovered Train Error": recovered["train"]["average_error"],
            "Original Test Error": original["test"]["average_error"],
            "Recovered Test Error": recovered["test"]["average_error"]
        })
    recovery_summary = pd.DataFrame(recovery_rows)
    recovery_summary.to_csv(
        os.path.join(RESULTS_DIR, "recovery_summary.csv"),
        index=False
    )
    print(recovery_summary.round(6))
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, original, recovered in zip(
        axes,
        [online_results[1], online_results[5]],
        recovery_results
    ):
        N = original["config"]["N"]
        ax.plot(
            range(1, original["epochs"] + 1),
            original["loss_history"],
            linewidth=2,
            label="Constant learning rate (0.05)"
        )
        ax.plot(
            range(1, recovered["epochs"] + 1),
            recovered["loss_history"],
            linewidth=2,
            label="Learning rate decay"
        )
        ax.set_title(f"Recovery Experiment: N={N}")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Average squared error")
        ax.grid(alpha=0.3)
        ax.legend()
    plt.tight_layout()
    plt.savefig(
        os.path.join(PLOTS_DIR, "learning_rate_recovery.png"),
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()
def momentum_report(best_online, result_9):
    momentum_rows = []
    for result in [best_online, result_9]:
        momentum_rows.append({
            "Run": result["config"]["run_id"],
            "Momentum": result["config"]["momentum"],
            "Train Accuracy (%)": result["train"]["accuracy"],
            "Test Accuracy (%)": result["test"]["accuracy"],
            "Train Error": result["train"]["average_error"],
            "Test Error": result["test"]["average_error"],
            "Training Time (s)": result["total_training_time"],
            "Avg CPU Time (s)": result["average_cpu_time_per_epoch"],
            "Inference Time (ms)": (
                result["inference_time_per_sample"] * 1000
            )
        })
    momentum_summary = pd.DataFrame(momentum_rows)
    momentum_summary.to_csv(
        os.path.join(RESULTS_DIR, "momentum_summary.csv"),
        index=False
    )
    print(momentum_summary.round(6))
    plt.figure(figsize=(10, 5))
    for result, label in [
        (best_online, "Without momentum"),
        (result_9, "Momentum = 0.9")
    ]:
        plt.plot(
            range(1, result["epochs"] + 1),
            result["loss_history"],
            linewidth=2,
            label=label
        )
    plt.xlabel("Epoch")
    plt.ylabel("Average squared error")
    plt.title("Effect of Momentum on Online Learning")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        os.path.join(PLOTS_DIR, "momentum_comparison.png"),
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()
    best_for_batch = max(
        [best_online, result_9],
        key=lambda r: r["test"]["accuracy"]
    )
    print("\nBEST CONFIGURATION FOR BATCH LEARNING")
    print(json.dumps(best_for_batch["config"], indent=4))
    print(f"Test accuracy: {best_for_batch['test']['accuracy']:.2f}%")
    return best_for_batch
def batch_report(best_for_batch, batch_results):
    batch_rows = []
    for result in [best_for_batch] + batch_results:
        config = result["config"]
        batch_rows.append({
            "Run": config["run_id"],
            "Batch Size": config["batch_size"],
            "Momentum": config["momentum"],
            "Epochs": result["epochs"],
            "Train Accuracy (%)": result["train"]["accuracy"],
            "Test Accuracy (%)": result["test"]["accuracy"],
            "Train Error": result["train"]["average_error"],
            "Test Error": result["test"]["average_error"],
            "Avg CPU Time (s)": result["average_cpu_time_per_epoch"],
            "Training Time (s)": result["total_training_time"],
            "Inference Time (ms)": (
                result["inference_time_per_sample"] * 1000
            )
        })
    batch_summary = pd.DataFrame(batch_rows)
    batch_summary.to_csv(
        os.path.join(RESULTS_DIR, "batch_summary.csv"),
        index=False
    )
    print(batch_summary.round(6))
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    comparison_results = [best_for_batch] + batch_results
    labels = ["Online (B=1)", "Batch 20", "Batch 200"]
    for result, label in zip(comparison_results, labels):
        axes[0].plot(
            range(1, result["epochs"] + 1),
            result["loss_history"],
            linewidth=2,
            label=label
        )
    axes[0].set_title("Learning Curves")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Average squared error")
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    accuracies = [
        r["test"]["accuracy"] for r in comparison_results
    ]
    bars = axes[1].bar(labels, accuracies)
    axes[1].bar_label(bars, fmt="%.2f%%")
    axes[1].set_title("Test Accuracy")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_ylim(0, 105)
    axes[1].grid(axis="y", alpha=0.3)
    training_times = [
        r["total_training_time"] for r in comparison_results
    ]
    bars = axes[2].bar(labels, training_times)
    axes[2].bar_label(bars, fmt="%.1f")
    axes[2].set_title("Total Training Time")
    axes[2].set_ylabel("Time (seconds)")
    axes[2].set_ylim(0, max(training_times) * 1.15)
    axes[2].grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        os.path.join(PLOTS_DIR, "batch_comparison.png"),
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()
def master_report():
    import os
    import json
    import pandas as pd
    all_results = []
    for run_id in range(1, 14):
        path = os.path.join(
            RESULTS_DIR, f"run_{run_id:02d}.json"
        )
        with open(path, "r") as f:
            all_results.append(json.load(f))
    master_rows = []
    train_class_rows = []
    test_class_rows = []
    for result in all_results:
        c = result["config"]
        master_rows.append({
            "Run": c["run_id"],
            "Hidden Neurons": c["N"],
            "Activation": (
                "Tanh-Tanh" if c["case"] == 1
                else "ReLU-Sigmoid"
            ),
            "Initial Learning Rate": c["eta"],
            "Decay Interval": c.get("decay_every", 0),
            "Momentum": c["momentum"],
            "Batch Size": c["batch_size"],
            "Epochs": result["epochs"],
            "Train Accuracy (%)": result["train"]["accuracy"],
            "Test Accuracy (%)": result["test"]["accuracy"],
            "Train Error": result["train"]["average_error"],
            "Test Error": result["test"]["average_error"],
            "Train Misclassified": result["train"]["total_misclassified"],
            "Test Misclassified": result["test"]["total_misclassified"],
            "Avg CPU Time (s)": result["average_cpu_time_per_epoch"],
            "Training Time (s)": result["total_training_time"],
            "Inference Time (ms)": (
                result["inference_time_per_sample"] * 1000
            )
        })
        train_row = {"Run": c["run_id"]}
        test_row = {"Run": c["run_id"]}
        for digit in range(10):
            train_row[str(digit)] = (
                result["train"]["misclassified_per_class"][digit]
            )
            test_row[str(digit)] = (
                result["test"]["misclassified_per_class"][digit]
            )
        train_class_rows.append(train_row)
        test_class_rows.append(test_row)
    master_summary = pd.DataFrame(master_rows)
    train_class_summary = pd.DataFrame(train_class_rows)
    test_class_summary = pd.DataFrame(test_class_rows)
    master_summary.to_csv(
        os.path.join(RESULTS_DIR, "master_summary.csv"),
        index=False
    )
    train_class_summary.to_csv(
        os.path.join(RESULTS_DIR, "train_misclassification.csv"),
        index=False
    )
    test_class_summary.to_csv(
        os.path.join(RESULTS_DIR, "test_misclassification.csv"),
        index=False
    )
    print("MASTER SUMMARY")
    print(master_summary.round(6))
    print("TRAINING MISCLASSIFICATIONS PER DIGIT")
    print(train_class_summary)
    print("TEST MISCLASSIFICATIONS PER DIGIT")
    print(test_class_summary)
    print("All final tables saved successfully.")
def online_report(online_results):
    rows = []
    for r in online_results:
        c = r["config"]
        rows.append({"Run": c["run_id"], "Hidden Neurons": c["N"],
                     "Activation": "Tanh-Tanh" if c["case"] == 1 else "ReLU-Sigmoid",
                     "Learning Rate": c["eta"], "Epochs": r["epochs"],
                     "Train Accuracy (%)": r["train"]["accuracy"],
                     "Test Accuracy (%)": r["test"]["accuracy"],
                     "Train Error": r["train"]["average_error"],
                     "Test Error": r["test"]["average_error"],
                     "Avg CPU Time (s)": r["average_cpu_time_per_epoch"],
                     "Training Time (s)": r["total_training_time"],
                     "Inference Time (ms)": 1000 * r["inference_time_per_sample"]})
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(RESULTS_DIR, "online_summary.csv"), index=False)
    print(table.to_string(index=False))
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    for r in online_results:
        c = r["config"]
        axes[c["case"] - 1].plot(range(1, r["epochs"] + 1), r["loss_history"],
                                linewidth=1.8, label=f"N={c['N']}, eta={c['eta']}")
    for ax, title in zip(axes, ["Case 1: Tanh-Tanh", "Case 2: ReLU-Sigmoid"]):
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Average squared error")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, "online_learning_curves.png"), dpi=300,
                bbox_inches="tight")
    plt.close(fig)
def main():
    global RESULTS_DIR, CHECKPOINT_DIR, PLOTS_DIR
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--resume", action="store_true", help="Resume an existing matching run")
    parser.add_argument("--smoke-test", action="store_true", help="240 training / 100 test samples, one epoch per run")
    parser.add_argument("--momentum-epochs", type=int, default=5,
                        help="5 reproduces the early termination; 50 is an extended experiment")
    args = parser.parse_args()
    if args.momentum_epochs < 1:
        parser.error("--momentum-epochs must be positive")
    data_dir = args.data_dir.resolve()
    for name in ("mnist_train.csv", "mnist_test.csv"):
        if not (data_dir / name).is_file():
            parser.error(f"Missing {data_dir / name}; supply --data-dir")
    out = (args.output_dir or Path("assignment3_smoke" if args.smoke_test else "assignment3_output")).resolve()
    epochs = 1 if args.smoke_test else 50
    momentum_epochs = 1 if args.smoke_test else args.momentum_epochs
    # Prevent mixing smoke, full and extended runs or different datasets.
    def digest(path):
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(1024 * 1024), b""):
                h.update(block)
        return h.hexdigest()
    manifest = {"smoke_test": args.smoke_test, "epochs": epochs,
                "momentum_epochs": momentum_epochs, "seed": 42,
                "data_sha256": {name: digest(data_dir / name) for name in
                                ("mnist_train.csv", "mnist_test.csv")}}
    manifest_path = out / "experiment_manifest.json"
    if out.exists() and any(out.iterdir()):
        if not args.resume:
            parser.error(f"Output folder is not empty: {out}. Use --resume or a new --output-dir.")
        if not manifest_path.is_file() or json.loads(manifest_path.read_text()) != manifest:
            parser.error("Output manifest mismatch; use a new output directory.")
    out.mkdir(parents=True, exist_ok=True)
    save_json(str(manifest_path), manifest)
    RESULTS_DIR, CHECKPOINT_DIR, PLOTS_DIR = (str(out / x) for x in ("results", "checkpoints", "plots"))
    for directory in (RESULTS_DIR, CHECKPOINT_DIR, PLOTS_DIR):
        os.makedirs(directory, exist_ok=True)
    if args.smoke_test:
        print("SMOKE TEST ONLY - not full MNIST results.")
    elif momentum_epochs == 5:
        print("Run 9 reproduces early termination at epoch 5 (not convergence).")
    load_datasets(data_dir, args.smoke_test)
    context = threadpool_limits(limits=1, user_api="blas") if HAS_THREADPOOLCTL else nullcontext()
    with context:
        check_forward()
        check_online()
        check_momentum()
        check_batch_gradient()
        run_benchmarks(args.smoke_test)
        configs = [(1,400,1,0.01), (2,400,1,0.05), (3,400,2,0.01), (4,400,2,0.05),
                   (5,800,1,0.01), (6,800,1,0.05), (7,800,2,0.01), (8,800,2,0.05)]
        online_results = [run_online_experiment(r, N, c, eta, epochs=epochs, seed=42)
                          for r, N, c, eta in configs]
        plot_first(online_results[0])
        online_report(online_results)
        best_online = max(online_results, key=lambda r: r["test"]["accuracy"])
        print("BEST ONLINE CONFIGURATION:", best_online["config"])
        run_decay_pilots()
        # Reproduce the selected original schedules, not a new test-set tuning.
        recovery_results = [run_online_experiment(12, 400, 1, 0.05, epochs=epochs, seed=42, decay_every=100),
                            run_online_experiment(13, 800, 1, 0.05, epochs=epochs, seed=42, decay_every=10)]
        recovery_report(online_results, recovery_results)
        c = best_online["config"]
        result_9 = run_advanced_experiment(9, c["N"], c["case"], c["eta"], alpha=0.9,
                                           batch_size=1, epochs=momentum_epochs, seed=42)
        best_for_batch = momentum_report(best_online, result_9)
        c = best_for_batch["config"]
        batch_results = [run_advanced_experiment(r, c["N"], c["case"], c["eta"],
                         alpha=c["momentum"], batch_size=B, epochs=epochs, seed=42)
                         for r, B in [(10,20), (11,200)]]
        batch_report(best_for_batch, batch_results)
        master_report()
    print(f"Completed all experiments. Results and figures: {out}")
if __name__ == "__main__":
    main()
