#!/usr/bin/env python3
"""
Script to set up Google Drive remote storage for DVC.

This script helps you configure Google Drive as a remote storage
for DVC, allowing you to store data, models, and checkpoints in the cloud.
"""

import os
import sys
import subprocess
import json
from pathlib import Path
from loguru import logger

def run_command(cmd, check=True):
    """Run a shell command and return the result."""
    try:
        result = subprocess.run(
            cmd, 
            shell=True, 
            capture_output=True, 
            text=True, 
            check=check
        )
        return result.stdout.strip(), result.stderr.strip(), result.returncode
    except subprocess.CalledProcessError as e:
        logger.error(f"Command failed: {cmd}")
        logger.error(f"Error: {e.stderr}")
        return e.stdout, e.stderr, e.returncode

def setup_gdrive_remote(folder_name="dvc-storage", remote_name="gdrive"):
    """
    Set up Google Drive remote storage for DVC.
    
    Args:
        folder_name (str): Name of the Google Drive folder to use
        remote_name (str): Name of the DVC remote
    """
    logger.info("Setting up Google Drive remote storage for DVC...")
    
    # Check if DVC is initialized
    dvc_dir = Path(".dvc")
    if not dvc_dir.exists():
        logger.info("Initializing DVC...")
        stdout, stderr, returncode = run_command("dvc init")
        if returncode != 0:
            logger.error(f"Failed to initialize DVC: {stderr}")
            return False
        logger.info("DVC initialized successfully.")
    
    # Add Google Drive remote
    logger.info(f"Adding Google Drive remote '{remote_name}'...")
    gdrive_url = f"gdrive://{folder_name}"
    
    cmd = f"dvc remote add -d {remote_name} {gdrive_url}"
    stdout, stderr, returncode = run_command(cmd)
    
    if returncode != 0:
        if "already exists" in stderr.lower():
            logger.info(f"Remote '{remote_name}' already exists. Updating...")
            cmd = f"dvc remote modify {remote_name} url {gdrive_url}"
            stdout, stderr, returncode = run_command(cmd)
            if returncode != 0:
                logger.error(f"Failed to update remote: {stderr}")
                return False
        else:
            logger.error(f"Failed to add remote: {stderr}")
            return False
    
    logger.info(f"Google Drive remote '{remote_name}' set up successfully.")
    
    # Configure remote settings
    logger.info("Configuring remote settings...")
    
    # Set up authentication
    run_command(f"dvc remote modify {remote_name} gdrive_service_account_json_file gdrive-service-account.json")
    run_command(f"dvc remote modify {remote_name} gdrive_user_credentials_file gdrive-user-credentials.json")
    
    # Show remote configuration
    stdout, stderr, returncode = run_command(f"dvc remote list")
    logger.info(f"Current remotes:\n{stdout}")
    
    return True

def create_sample_data():
    """Create sample data directory structure."""
    logger.info("Creating sample data directory structure...")
    
    directories = [
        "data/raw",
        "data/processed",
        "models",
        "checkpoints",
        "logs",
        "metrics",
        "plots"
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        logger.info(f"Created directory: {directory}")
    
    # Create .gitkeep files to preserve directory structure
    for directory in directories:
        (Path(directory) / ".gitkeep").touch()
    
    logger.info("Sample data directory structure created.")

def setup_gitignore():
    """Set up .gitignore file for DVC."""
    logger.info("Setting up .gitignore...")
    
    gitignore_path = Path(".gitignore")
    gitignore_content = """
# DVC
*.dvc
.dvc/cache
.dvc/tmp
.dvc/cache.lock

# Data
data/raw/*
!data/raw/.gitkeep
data/processed/*
!data/processed/.gitkeep

# Models
models/*
!models/.gitkeep
checkpoints/*
!checkpoints/.gitkeep

# Logs
logs/*
!logs/.gitkeep
metrics/*
!metrics/.gitkeep
plots/*
!plots/.gitkeep

# Credentials
gdrive-service-account.json
gdrive-user-credentials.json

# Python
__pycache__/
*.py[cod]
*$py.class
*.so
.Python
build/
develop-eggs/
dist/
downloads/
eggs/
.eggs/
lib/
lib64/
parts/
sdist/
var/
wheels/
*.egg-info/
.installed.cfg
*.egg

# Virtual environments
venv/
env/
ENV/
.venv/

# IDE
.vscode/
.idea/
*.swp
*.swo

# OS
.DS_Store
Thumbs.db
"""
    
    # Append to existing .gitignore or create new one
    if gitignore_path.exists():
        with open(gitignore_path, 'r') as f:
            existing_content = f.read()
        
        # Check if DVC section already exists
        if "# DVC" not in existing_content:
            with open(gitignore_path, 'a') as f:
                f.write(gitignore_content)
            logger.info("Appended DVC rules to existing .gitignore.")
        else:
            logger.info("DVC rules already exist in .gitignore.")
    else:
        with open(gitignore_path, 'w') as f:
            f.write(gitignore_content)
        logger.info("Created new .gitignore with DVC rules.")

def main():
    """Main function to set up Google Drive remote storage."""
    logger.info("Setting up Google Drive remote storage for DVC...")
    
    # Check if we're in a git repository
    if not Path(".git").exists():
        logger.error("Not in a git repository. Please run 'git init' first.")
        return False
    
    # Set up Google Drive remote
    success = setup_gdrive_remote()
    if not success:
        logger.error("Failed to set up Google Drive remote.")
        return False
    
    # Create sample data structure
    create_sample_data()
    
    # Set up .gitignore
    setup_gitignore()
    
    logger.info("\n" + "="*80)
    logger.info("Google Drive remote storage setup completed successfully!")
    logger.info("="*80)
    logger.info("\nNext steps:")
    logger.info("1. Authenticate with Google Drive:")
    logger.info("   - For personal account: dvc remote modify gdrive gdrive_user_credentials_file gdrive-user-credentials.json")
    logger.info("   - For service account: dvc remote modify gdrive gdrive_service_account_json_file gdrive-service-account.json")
    logger.info("\n2. Test the remote:")
    logger.info("   dvc remote list")
    logger.info("   dvc push")
    logger.info("\n3. Track your first file:")
    logger.info("   echo 'test' > test.txt")
    logger.info("   dvc add test.txt")
    logger.info("   git add test.txt.dvc .gitignore")
    logger.info("   git commit -m 'Add test file with DVC'")
    logger.info("   dvc push")
    logger.info("="*80)
    
    return True

if __name__ == "__main__":
    try:
        success = main()
        sys.exit(0 if success else 1)
    except KeyboardInterrupt:
        logger.info("\nSetup interrupted by user.")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Setup failed: {str(e)}")
        sys.exit(1)
