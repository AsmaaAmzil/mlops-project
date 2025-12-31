#!/usr/bin/env python3
"""
Distributed training launcher for PyTorch models.

This script provides a convenient way to launch distributed training
across multiple GPUs or nodes.
"""

import os
import sys
import argparse
import subprocess
import socket
from pathlib import Path
import torch


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Distributed training launcher')
    
    # Training script arguments
    parser.add_argument('--train-script', type=str, required=True,
                        help='Path to the training script to run')
    parser.add_argument('--config', type=str, required=True,
                        help='Path to the config file')
    parser.add_argument('--model-path', type=str, default=None,
                        help='Path to save/load model checkpoints')
    
    # Distributed training arguments
    parser.add_argument('--nnodes', type=int, default=1,
                        help='Number of nodes for distributed training')
    parser.add_argument('--node-rank', type=int, default=0,
                        help='Node rank for distributed training')
    parser.add_argument('--nproc-per-node', type=int, default=None,
                        help='Number of processes per node')
    parser.add_argument('--master-addr', type=str, default='127.0.0.1',
                        help='Master node address')
    parser.add_argument('--master-port', type=str, default='29500',
                        help='Master port')
    parser.add_argument('--backend', type=str, default='nccl',
                        choices=['nccl', 'gloo', 'mpi'],
                        help='Distributed backend')
    
    # Other arguments
    parser.add_argument('--dry-run', action='store_true',
                        help='Print the command without executing it')
    parser.add_argument('--log-dir', type=str, default='logs',
                        help='Directory to store logs')
    
    # Parse known args to get the config file
    args, unknown = parser.parse_known_args()
    
    # If nproc_per_node is not specified, use the number of available GPUs
    if args.nproc_per_node is None:
        args.nproc_per_node = torch.cuda.device_count() if torch.cuda.is_available() else 1
    
    return args, unknown


def get_available_port():
    """Find an available port on the system."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(('', 0))
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        return str(s.getsockname()[1])


def main():
    """Main function to launch distributed training."""
    args, unknown_args = parse_args()
    
    # Set environment variables for distributed training
    os.environ['MASTER_ADDR'] = args.master_addr
    os.environ['MASTER_PORT'] = args.master_port or get_available_port()
    os.environ['NCCL_DEBUG'] = 'INFO'
    os.environ['OMP_NUM_THREADS'] = '1'
    
    # Get the absolute path to the training script
    train_script = Path(args.train_script).resolve()
    if not train_script.exists():
        print(f"Error: Training script not found at {train_script}")
        sys.exit(1)
    
    # Get the absolute path to the config file
    config_path = Path(args.config).resolve()
    if not config_path.exists():
        print(f"Error: Config file not found at {config_path}")
        sys.exit(1)
    
    # Create log directory
    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    
    # Build the command
    cmd = [
        sys.executable, "-m", "torch.distributed.launch",
        f"--nproc_per_node={args.nproc_per_node}",
        f"--nnodes={args.nnodes}",
        f"--node_rank={args.node_rank}",
        f"--master_addr={args.master_addr}",
        f"--master_port={args.master_port}",
        str(train_script),
        f"--config={str(config_path)}",
    ]
    
    # Add model path if provided
    if args.model_path:
        cmd.append(f"--model-path={args.model_path}")
    
    # Add any additional arguments
    cmd.extend(unknown_args)
    
    # Print the command
    print("\n" + "=" * 80)
    print("Launching distributed training with the following command:")
    print(" ".join(cmd))
    print("=" * 80 + "\n")
    
    # Execute the command
    if not args.dry_run:
        try:
            # Set environment variables
            env = os.environ.copy()
            env['NCCL_DEBUG'] = 'INFO'
            env['OMP_NUM_THREADS'] = '1'
            
            # Redirect output to log files
            with open(log_dir / 'training.log', 'w') as f:
                process = subprocess.Popen(
                    cmd,
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    universal_newlines=True,
                    bufsize=1
                )
                
                # Stream output to both console and file
                for line in process.stdout:
                    print(line, end='')
                    f.write(line)
                    f.flush()
                
                # Wait for the process to complete
                process.wait()
                
                if process.returncode != 0:
                    print(f"\nError: Training failed with exit code {process.returncode}")
                    sys.exit(process.returncode)
                
        except KeyboardInterrupt:
            print("\nTraining interrupted by user")
            sys.exit(1)
        except Exception as e:
            print(f"\nError during training: {str(e)}")
            sys.exit(1)
    else:
        print("\nDry run completed. No commands were executed.")


if __name__ == '__main__':
    main()
