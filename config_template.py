"""
Configuration template for Bonsai Python Analysis Suite

This file defines all configurable paths and hardware settings.
Users should set environment variables or create a local config.py to override defaults.

USAGE:
    Option 1 - Environment Variables:
        import os
        os.environ['BONSAI_RECORDINGS_PATH'] = 'C:/your/path'
        # Then import this config
        from config_template import BONSAI_RECORDINGS_PATH

    Option 2 - .env file:
        pip install python-dotenv
        Create .env file with variables
        from dotenv import load_dotenv
        load_dotenv()

    Option 3 - config.py:
        Copy config_template.py to config.py and edit directly
        from config import BONSAI_RECORDINGS_PATH
"""

import os
from pathlib import Path

# ========== PATH CONFIGURATION ==========
# Base directory for Bonsai recordings
BONSAI_RECORDINGS_PATH = os.getenv(
    "BONSAI_RECORDINGS_PATH",
    "./data/recordings"
)

# MEP analysis data directory
MEP_DATA_PATH = os.getenv(
    "MEP_DATA_PATH",
    "./data/mep_analysis"
)

# Arduino CSV data directory
ARDUINO_DATA_PATH = os.getenv(
    "ARDUINO_DATA_PATH",
    "./data/arduino"
)

# Root Bonsai directory (for test data, workflows, etc.)
BONSAI_ROOT_PATH = os.getenv(
    "BONSAI_ROOT_PATH",
    "./data/bonsai"
)

# Network storage path (if using network-mounted data)
NETWORK_STORAGE_PATH = os.getenv(
    "NETWORK_STORAGE_PATH",
    "./data/network_storage"
)

# ========== HARDWARE CONFIGURATION ==========
# Serial port for Arduino connection
# Windows: COM3, COM4, etc.
# Linux: /dev/ttyUSB0, /dev/ttyACM0, etc.
# macOS: /dev/tty.usbserial-*, /dev/cu.usbserial-*, etc.
ARDUINO_PORT = os.getenv("ARDUINO_PORT", "COM3")

# Arduino baud rate (typically 9600 for standard Arduino)
ARDUINO_BAUDRATE = int(os.getenv("ARDUINO_BAUDRATE", "9600"))

# ========== EXPERIMENT CONFIGURATION ==========
# Experiment subject identifier
# e.g., "Mouse_001", "subject_001", or "chronic_implant_1"
EXPERIMENT_SUBJECT_ID = os.getenv("EXPERIMENT_SUBJECT_ID", "subject_001")

# Block identifier for multi-block experiments
# e.g., "block_1", "B1", "session_1"
BLOCK_IDENTIFIER = os.getenv("BLOCK_IDENTIFIER", "block_1")

# Sampling frequency for recordings (Hz)
SAMPLING_FREQUENCY = int(os.getenv("SAMPLING_FREQUENCY", "30000"))

# ========== PATH UTILITIES ==========

def get_recordings_path(filename=None):
    """Get path to recordings directory or specific file
    
    Args:
        filename (str, optional): Name of file in recordings directory
        
    Returns:
        Path: Absolute path to recordings directory or file
    """
    path = Path(BONSAI_RECORDINGS_PATH)
    if filename:
        return path / filename
    return path


def get_data_path(filename=None):
    """Get path to MEP data directory or specific file
    
    Args:
        filename (str, optional): Name of file in data directory
        
    Returns:
        Path: Absolute path to data directory or file
    """
    path = Path(MEP_DATA_PATH)
    if filename:
        return path / filename
    return path


def get_arduino_data_path(filename=None):
    """Get path to Arduino data directory or specific file
    
    Args:
        filename (str, optional): Name of file in Arduino directory
        
    Returns:
        Path: Absolute path to Arduino data directory or file
    """
    path = Path(ARDUINO_DATA_PATH)
    if filename:
        return path / filename
    return path


def get_network_storage_path(subdirectory=None, filename=None):
    """Get path to network storage directory or specific file
    
    Args:
        subdirectory (str, optional): Subdirectory within network storage
        filename (str, optional): Name of file
        
    Returns:
        Path: Absolute path to network storage location
    """
    path = Path(NETWORK_STORAGE_PATH)
    if subdirectory:
        path = path / subdirectory
    if filename:
        path = path / filename
    return path


def ensure_paths_exist():
    """Create all configured directories if they don't exist"""
    for path_var in [BONSAI_RECORDINGS_PATH, MEP_DATA_PATH, ARDUINO_DATA_PATH, 
                     BONSAI_ROOT_PATH, NETWORK_STORAGE_PATH]:
        Path(path_var).mkdir(parents=True, exist_ok=True)


if __name__ == "__main__":
    # Print configuration summary
    print("=" * 60)
    print("BONSAI PYTHON ANALYSIS SUITE - CONFIGURATION")
    print("=" * 60)
    print(f"Recordings Path:     {BONSAI_RECORDINGS_PATH}")
    print(f"MEP Data Path:       {MEP_DATA_PATH}")
    print(f"Arduino Data Path:   {ARDUINO_DATA_PATH}")
    print(f"Bonsai Root Path:    {BONSAI_ROOT_PATH}")
    print(f"Network Storage:     {NETWORK_STORAGE_PATH}")
    print(f"Arduino Port:        {ARDUINO_PORT}")
    print(f"Arduino Baudrate:    {ARDUINO_BAUDRATE}")
    print(f"Subject ID:          {EXPERIMENT_SUBJECT_ID}")
    print(f"Block ID:            {BLOCK_IDENTIFIER}")
    print(f"Sampling Frequency:  {SAMPLING_FREQUENCY} Hz")
    print("=" * 60)
