#!/usr/bin/env python3
"""Setup script for cooperative multi-agent reinforcement learning project."""

import subprocess
import sys
import os
from pathlib import Path


def run_command(command: str, description: str) -> bool:
    """Run a command and return success status."""
    print(f"Running: {description}")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"✓ {description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ {description} failed:")
        print(f"  Error: {e.stderr}")
        return False


def main():
    """Main setup function."""
    print("Cooperative Multi-Agent RL Setup")
    print("=" * 40)
    
    # Check Python version
    if sys.version_info < (3, 10):
        print("✗ Python 3.10 or higher is required")
        print(f"  Current version: {sys.version}")
        sys.exit(1)
    
    print(f"✓ Python version: {sys.version}")
    
    # Install dependencies
    print("\nInstalling dependencies...")
    
    # Install core dependencies
    if not run_command("pip install -r requirements.txt", "Installing core dependencies"):
        print("Failed to install core dependencies")
        sys.exit(1)
    
    # Install development dependencies (optional)
    install_dev = input("\nInstall development dependencies? (y/n): ").lower().strip()
    if install_dev in ['y', 'yes']:
        if not run_command("pip install -e .[dev]", "Installing development dependencies"):
            print("Failed to install development dependencies")
    
    # Set up pre-commit hooks (optional)
    setup_precommit = input("\nSet up pre-commit hooks? (y/n): ").lower().strip()
    if setup_precommit in ['y', 'yes']:
        if not run_command("pre-commit install", "Setting up pre-commit hooks"):
            print("Failed to set up pre-commit hooks")
    
    # Create necessary directories
    print("\nCreating directories...")
    directories = [
        "logs",
        "checkpoints", 
        "results",
        "assets/plots",
        "assets/videos",
        "data/raw",
        "data/processed",
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        print(f"✓ Created directory: {directory}")
    
    # Run basic tests
    print("\nRunning basic tests...")
    if not run_command("python -m pytest tests/ -v", "Running tests"):
        print("Some tests failed, but setup can continue")
    
    # Print success message
    print("\n" + "=" * 40)
    print("Setup completed successfully!")
    print("\nNext steps:")
    print("1. Run the example script:")
    print("   python scripts/example.py")
    print("\n2. Launch the interactive demo:")
    print("   streamlit run demo/app.py")
    print("\n3. Train with custom configuration:")
    print("   python scripts/train.py")
    print("\n4. Read the README.md for more information")
    print("\nWARNING: This software is for research and educational purposes only.")
    print("It is NOT intended for production control of real-world systems.")


if __name__ == "__main__":
    main()
