#!/bin/bash
set -e

# Function to log messages
log() {
    echo "[$(date +'%Y-%m-%d %H:%M:%S')] $1"
}

# Function to check if CUDA is available
check_cuda() {
    if command -v nvidia-smi &> /dev/null; then
        log "NVIDIA GPU detected: $(nvidia-smi --query-gpu=name --format=csv,noheader,nounits | head -n 1)"
        export CUDA_VISIBLE_DEVICES=0
        export DEVICE="cuda"
    else
        log "No GPU detected, using CPU"
        export DEVICE="cpu"
    fi
}

# Function to set up distributed training environment
setup_distributed() {
    # Set default values for distributed training
    export WORLD_SIZE=${WORLD_SIZE:-1}
    export RANK=${RANK:-0}
    export LOCAL_RANK=${LOCAL_RANK:-0}
    export MASTER_ADDR=${MASTER_ADDR:-localhost}
    export MASTER_PORT=${MASTER_PORT:-29500}
    
    # Set backend based on device
    if [ "$DEVICE" = "cuda" ]; then
        export BACKEND="nccl"
    else
        export BACKEND="gloo"
    fi
    
    log "Distributed training setup:"
    log "  World size: $WORLD_SIZE"
    log "  Rank: $RANK"
    log "  Local rank: $LOCAL_RANK"
    log "  Master address: $MASTER_ADDR:$MASTER_PORT"
    log "  Backend: $BACKEND"
}

# Function to create directories
create_directories() {
    log "Creating necessary directories..."
    mkdir -p /app/data/raw
    mkdir -p /app/data/processed
    mkdir -p /app/models
    mkdir -p /app/checkpoints
    mkdir -p /app/logs
    mkdir -p /app/metrics
    mkdir -p /app/plots
    mkdir -p /app/output
}

# Function to validate configuration
validate_config() {
    local config_file=$1
    
    if [ ! -f "$config_file" ]; then
        log "Error: Configuration file $config_file not found"
        exit 1
    fi
    
    log "Validating configuration file: $config_file"
    python -c "
import yaml
import sys
try:
    with open('$config_file', 'r') as f:
        config = yaml.safe_load(f)
    print('Configuration is valid')
except Exception as e:
    print(f'Configuration error: {e}')
    sys.exit(1)
"
}

# Function to run training
run_training() {
    local config_file=$1
    shift
    local extra_args="$@"
    
    log "Starting training with config: $config_file"
    
    # Validate config
    validate_config "$config_file"
    
    # Set up distributed training if needed
    if [ "$WORLD_SIZE" -gt 1 ]; then
        setup_distributed
        
        log "Running distributed training with $WORLD_SIZE processes"
        exec python -m torch.distributed.launch \
            --nproc_per_node=$WORLD_SIZE \
            --nnodes=1 \
            --node_rank=$RANK \
            --master_addr=$MASTER_ADDR \
            --master_port=$MASTER_PORT \
            /app/src/training/train.py \
            --config "$config_file" \
            $extra_args
    else
        log "Running single-process training"
        exec python -m src/training.train \
            --config "$config_file" \
            $extra_args
    fi
}

# Function to run evaluation
run_evaluation() {
    local config_file=$1
    local model_path=$2
    shift
    shift
    local extra_args="$@"
    
    log "Starting evaluation with config: $config_file"
    log "Model path: $model_path"
    
    # Validate config
    validate_config "$config_file"
    
    # Check if model exists
    if [ ! -f "$model_path" ]; then
        log "Error: Model file $model_path not found"
        exit 1
    fi
    
    exec python -m src.training.evaluate \
        --config "$config_file" \
        --model-path "$model_path" \
        $extra_args
}

# Function to run hyperparameter tuning
run_hyperparameter_tuning() {
    local config_file=$1
    shift
    local extra_args="$@"
    
    log "Starting hyperparameter tuning with config: $config_file"
    
    # Validate config
    validate_config "$config_file"
    
    exec python -m src.training.hyperparameter_tuning \
        --config "$config_file" \
        $extra_args
}

# Function to run data preparation
run_data_preparation() {
    local config_file=$1
    shift
    local extra_args="$@"
    
    log "Starting data preparation with config: $config_file"
    
    # Validate config
    validate_config "$config_file"
    
    exec python -m src.data.prepare \
        --config "$config_file" \
        $extra_args
}

# Function to run tests
run_tests() {
    log "Running tests..."
    
    # Run unit tests
    pytest tests/ -v --cov=src --cov-report=term-missing
    
    # Run integration tests
    log "Running integration tests..."
    python -c "
from src.data.dataset import get_data_loaders
from src.models.model import SimpleCNN
import torch

# Test data loading
train_loader, val_loader, test_loader = get_data_loaders(
    data_dir='data/raw',
    batch_size=32,
    num_workers=2,
    train_split=0.8,
    val_split=0.1,
    test_split=0.1,
    download=True,
    distributed=False
)
print('Data loading test passed')

# Test model creation
model = SimpleCNN(num_classes=10)
print('Model creation test passed')

# Test forward pass
model.eval()
with torch.no_grad():
    x = torch.randn(1, 3, 32, 32)
    y = model(x)
    print(f'Forward pass test passed: output shape {y.shape}')
"
    
    log "All tests passed!"
}

# Function to show help
show_help() {
    cat << EOF
Usage: docker-entrypoint.sh [COMMAND] [OPTIONS]

Commands:
  train [config] [options]    Run training (default)
  eval [config] [model]       Run evaluation
  tune [config] [options]     Run hyperparameter tuning
  prepare [config]            Prepare data
  test                        Run tests
  help                        Show this help

Examples:
  docker-entrypoint.sh train configs/params.yaml
  docker-entrypoint.sh train configs/params.yaml --cpu --num-epochs 10
  docker-entrypoint.sh eval configs/params.yaml models/model_best.pt
  docker-entrypoint.sh tune configs/params.yaml --n-trials 50
  docker-entrypoint.sh test

Environment variables:
  WORLD_SIZE                   Number of processes for distributed training
  RANK                        Process rank
  LOCAL_RANK                  Local process rank
  MASTER_ADDR                 Master node address
  MASTER_PORT                 Master node port
  CUDA_VISIBLE_DEVICES        GPU devices to use
EOF
}

# Main execution
main() {
    log "Starting distributed PyTorch training container..."
    
    # Check for CUDA
    check_cuda
    
    # Create directories
    create_directories
    
    # Parse command
    case "${1:-train}" in
        "train")
            shift
            run_training "$@"
            ;;
        "eval"|"evaluate")
            shift
            run_evaluation "$@"
            ;;
        "tune"|"hyperparameter")
            shift
            run_hyperparameter_tuning "$@"
            ;;
        "prepare"|"data")
            shift
            run_data_preparation "$@"
            ;;
        "test")
            run_tests
            ;;
        "help"|"-h"|"--help")
            show_help
            ;;
        *)
            log "Unknown command: $1"
            show_help
            exit 1
            ;;
    esac
}

# Execute main function
main "$@"
