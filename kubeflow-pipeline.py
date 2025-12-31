import kfp
from kfp import dsl
from kfp.dsl import component
from typing import NamedTuple
import yaml


CUSTOM_IMAGE = "windsurf-training:latest"

# Define component functions
@component(base_image=CUSTOM_IMAGE)
def prepare_data_op(
    data_dir: str,
    dataset_name: str,
    train_split: float,
    val_split: float,
    test_split: float
) -> NamedTuple('Outputs', [
    ('train_data_path', str),
    ('val_data_path', str),
    ('test_data_path', str)
]):
    """Prepare data for training."""
    import os
    import torch
    from torchvision import datasets, transforms
    from torch.utils.data import random_split
    
    print(f"Preparing {dataset_name} dataset...")
    
    # Create data directory
    os.makedirs(data_dir, exist_ok=True)
    
    # Data transformations
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    ])
    
    # Load dataset
    if dataset_name == "CIFAR10":
        full_dataset = datasets.CIFAR10(
            root=data_dir,
            train=True,
            download=True,
            transform=transform
        )
        test_dataset = datasets.CIFAR10(
            root=data_dir,
            train=False,
            download=True,
            transform=transform
        )
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")
    
    # Split training data
    num_train = len(full_dataset)
    num_val = int(val_split * num_train)
    num_train = num_train - num_val
    
    train_dataset, val_dataset = random_split(
        full_dataset,
        [num_train, num_val],
        generator=torch.Generator().manual_seed(42)
    )
    
    # Save datasets
    train_path = os.path.join(data_dir, "train.pt")
    val_path = os.path.join(data_dir, "val.pt")
    test_path = os.path.join(data_dir, "test.pt")
    
    torch.save(train_dataset, train_path)
    torch.save(val_dataset, val_path)
    torch.save(test_dataset, test_path)
    
    print(f"Data prepared successfully:")
    print(f"  Train: {len(train_dataset)} samples")
    print(f"  Val: {len(val_dataset)} samples")
    print(f"  Test: {len(test_dataset)} samples")
    
    return (train_path, val_path, test_path)

@component(base_image=CUSTOM_IMAGE)
def train_model_op(
    config_path: str,
    train_data_path: str,
    val_data_path: str,
    model_output_dir: str,
    num_workers: int = 2
) -> NamedTuple('Outputs', [
    ('model_path', str),
    ('metrics_path', str)
]):
    """Train the model using distributed training."""
    import os
    import subprocess
    import json
    import yaml
    
    print("Starting model training...")
    
    # Load config
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Update config with data paths
    config['data']['train_data_path'] = train_data_path
    config['data']['val_data_path'] = val_data_path
    config['training']['num_workers'] = num_workers
    
    # Save updated config
    updated_config_path = "/tmp/updated_config.yaml"
    with open(updated_config_path, 'w') as f:
        yaml.dump(config, f)
    
    # Create output directory
    os.makedirs(model_output_dir, exist_ok=True)
    
    # Run training
    cmd = [
        "python", "-m", "torch.distributed.launch",
        "--nproc_per_node", str(num_workers),
        "--nnodes", "1",
        "--node_rank", "0",
        "--master_addr", "localhost",
        "--master_port", "29500",
        "/app/src/training/train.py",
        "--config", updated_config_path,
        "--model-output-dir", model_output_dir
    ]
    
    print(f"Running command: {' '.join(cmd)}")
    
    # Execute training
    result = subprocess.run(cmd, capture_output=True, text=True)
    
    if result.returncode != 0:
        print(f"Training failed: {result.stderr}")
        raise RuntimeError(f"Training failed with return code {result.returncode}")
    
    # Find the best model
    model_path = os.path.join(model_output_dir, "model_best.pth")
    metrics_path = os.path.join(model_output_dir, "training_metrics.json")
    
    # Create metrics file if it doesn't exist
    if not os.path.exists(metrics_path):
        metrics = {
            "final_accuracy": 0.0,
            "final_loss": 0.0,
            "epochs_trained": 0
        }
        with open(metrics_path, 'w') as f:
            json.dump(metrics, f)
    
    print(f"Training completed successfully!")
    print(f"Model saved to: {model_path}")
    print(f"Metrics saved to: {metrics_path}")
    
    return (model_path, metrics_path)

@component(base_image=CUSTOM_IMAGE)
def evaluate_model_op(
    config_path: str,
    model_path: str,
    test_data_path: str,
    output_dir: str
) -> NamedTuple('Outputs', [
    ('evaluation_metrics', str),
    ('confusion_matrix_path', str)
]):
    """Evaluate the trained model."""
    import os
    import subprocess
    import json
    import yaml
    
    print("Starting model evaluation...")
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Run evaluation
    cmd = [
        "python", "-m", "src.training.evaluate",
        "--config", config_path,
        "--model-path", model_path,
        "--test-data-path", test_data_path,
        "--output-dir", output_dir
    ]
    
    print(f"Running command: {' '.join(cmd)}")
    
    # Execute evaluation
    result = subprocess.run(cmd, capture_output=True, text=True)
    
    if result.returncode != 0:
        print(f"Evaluation failed: {result.stderr}")
        raise RuntimeError(f"Evaluation failed with return code {result.returncode}")
    
    # Get paths
    metrics_path = os.path.join(output_dir, "evaluation_metrics.json")
    confusion_matrix_path = os.path.join(output_dir, "confusion_matrix.png")
    
    print(f"Evaluation completed successfully!")
    print(f"Metrics saved to: {metrics_path}")
    print(f"Confusion matrix saved to: {confusion_matrix_path}")
    
    return (metrics_path, confusion_matrix_path)


@component(base_image=CUSTOM_IMAGE)
def hyperparameter_tuning_op(
    config_path: str,
    data_dir: str,
    study_dir: str,
    n_trials: int,
    num_workers: int = 2,
) -> str:
    import os
    import subprocess

    os.makedirs(study_dir, exist_ok=True)

    cmd = [
        "python",
        "-m",
        "src.training.hyperparameter_tuning",
        "--config",
        config_path,
        "--n-trials",
        str(n_trials),
        "--study-name",
        "study",
        "--output-dir",
        study_dir,
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(result.stderr)

    return study_dir

# Define the pipeline
@dsl.pipeline(
    name="Distributed PyTorch Training",
    description="A pipeline that trains a PyTorch model using distributed training"
)
def pytorch_training_pipeline(
    config_path: str = "/app/configs/params.yaml",
    data_dir: str = "/app/data",
    model_dir: str = "/app/models",
    output_dir: str = "/app/output",
    dataset_name: str = "CIFAR10",
    train_split: float = 0.7,
    val_split: float = 0.15,
    test_split: float = 0.15,
    num_workers: int = 2,
    num_epochs: int = 10,
    batch_size: int = 64,
    learning_rate: float = 0.001
):
    # Step 1: Prepare data
    prepare_data = prepare_data_op(
        data_dir=data_dir,
        dataset_name=dataset_name,
        train_split=train_split,
        val_split=val_split,
        test_split=test_split
    )
    
    # Set container configuration for data preparation
    prepare_data.set_cpu_limit("1")
    prepare_data.set_memory_limit("4Gi")
    
    # Step 2: Train model
    train_model = train_model_op(
        config_path=config_path,
        train_data_path=prepare_data.outputs['train_data_path'],
        val_data_path=prepare_data.outputs['val_data_path'],
        model_output_dir=model_dir,
        num_workers=num_workers
    )
    
    # Set container configuration for training (CPU-only)
    train_model.set_cpu_limit(num_workers)
    train_model.set_memory_limit("8Gi")
    
    # Step 3: Evaluate model
    evaluate_model = evaluate_model_op(
        config_path=config_path,
        model_path=train_model.outputs['model_path'],
        test_data_path=prepare_data.outputs['test_data_path'],
        output_dir=output_dir
    )
    
    # Set container configuration for evaluation
    evaluate_model.set_cpu_limit("1")
    evaluate_model.set_memory_limit("4Gi")
    
    # Set dependencies
    evaluate_model.after(train_model)

# Alternative pipeline for hyperparameter tuning
@dsl.pipeline(
    name="Hyperparameter Tuning with Optuna",
    description="A pipeline that performs hyperparameter tuning using Optuna"
)
def hyperparameter_tuning_pipeline(
    config_path: str = "/app/configs/params.yaml",
    data_dir: str = "/app/data",
    study_dir: str = "/app/optuna_studies",
    n_trials: int = 50,
    num_workers: int = 2
):
    # Step 1: Prepare data
    prepare_data = prepare_data_op(
        data_dir=data_dir,
        dataset_name="CIFAR10",
        train_split=0.7,
        val_split=0.15,
        test_split=0.15
    )
    
    # Set container configuration
    prepare_data.set_cpu_limit("1")
    prepare_data.set_memory_limit("4Gi")

    # Step 2: Run hyperparameter tuning
    hyperparameter_tuning = hyperparameter_tuning_op(
        config_path=config_path,
        data_dir=data_dir,
        study_dir=study_dir,
        n_trials=n_trials,
        num_workers=num_workers,
    )

    hyperparameter_tuning.set_cpu_limit(num_workers)
    hyperparameter_tuning.set_memory_limit("8Gi")

    # Set dependencies
    hyperparameter_tuning.after(prepare_data)

if __name__ == "__main__":
    # Compile the pipeline
    kfp.compiler.Compiler().compile(
        pipeline_func=pytorch_training_pipeline,
        package_path='pytorch_training_pipeline.yaml'
    )
