"""
Configuration template for the Bonsai Python codebase.

This file defines configurable paths and hardware settings used by the
experiment, analysis, and plotting scripts.

Recommended use
---------------
Most cleaned public scripts read paths directly from environment variables
with os.getenv. In that case, this template is mainly a reference showing the
available variables.

Optional use
------------
Users who prefer a local configuration file can copy this file to:

    config.py

and edit the values there. The local config.py file is ignored by Git and
should not be committed.

Important
---------
config.py is only used by scripts that explicitly import it, for example:

    from config import LA_RESULTS_PATH

or:

    import config

If a script uses os.getenv directly, set the environment variable in the
terminal instead.
"""

import os
from pathlib import Path


# ============================================================
# PATH CONFIGURATION
# ============================================================

# Folder where experiment scripts save new Bonsai or HDF5 recordings.
BONSAI_RECORDINGS_PATH = Path(
    os.getenv(
        "BONSAI_RECORDINGS_PATH",
        "./data/recordings"
    )
)

# Folder containing BMI / large-amplitude analysis data.
LA_RESULTS_PATH = Path(
    os.getenv(
        "LA_RESULTS_PATH",
        "./data/la_results"
    )
)

# Folder containing runtime, motor, and trial CSV tables.
RUNTIME_TABLE_DIR = Path(
    os.getenv(
        "RUNTIME_TABLE_DIR",
        LA_RESULTS_PATH / "runtime_tables"
    )
)

# Folder containing rotary encoder HDF5 recordings.
RE_ANALYSIS_DATA_DIR = Path(
    os.getenv(
        "RE_ANALYSIS_DATA_DIR",
        "./data/re_analysis"
    )
)

# Folder containing rotary encoder analysis tables.
RE_ANALYSIS_TABLE_DIR = Path(
    os.getenv(
        "RE_ANALYSIS_TABLE_DIR",
        RE_ANALYSIS_DATA_DIR / "analysis_tables"
    )
)

# Folder containing BMI performance summary tables.
BMI_PERFORMANCE_TABLE_DIR = Path(
    os.getenv(
        "BMI_PERFORMANCE_TABLE_DIR",
        "./data/bmi_performance_tables"
    )
)

# Folder containing BMI random-baseline analysis tables.
BMI_RANDOM_BASELINE_TABLE_DIR = Path(
    os.getenv(
        "BMI_RANDOM_BASELINE_TABLE_DIR",
        "./data/bmi_random_baseline_tables"
    )
)

# Folder containing an Open Ephys recording.
OPEN_EPHYS_RECORDING_DIR = Path(
    os.getenv(
        "OPEN_EPHYS_RECORDING_DIR",
        "./data/open_ephys/example_recording"
    )
)

# Optional folder for Arduino-related local data.
ARDUINO_DATA_PATH = Path(
    os.getenv(
        "ARDUINO_DATA_PATH",
        "./data/arduino"
    )
)

# Optional root folder for Bonsai workflows or test data.
BONSAI_ROOT_PATH = Path(
    os.getenv(
        "BONSAI_ROOT_PATH",
        "./data/bonsai"
    )
)

# Optional network storage path. Public scripts should not hardcode this.
NETWORK_STORAGE_PATH = Path(
    os.getenv(
        "NETWORK_STORAGE_PATH",
        "./data/network_storage"
    )
)


# ============================================================
# HARDWARE CONFIGURATION
# ============================================================

# Serial port for Arduino connection.
# Windows examples: COM3, COM4
# Linux examples: /dev/ttyUSB0, /dev/ttyACM0
# macOS examples: /dev/tty.usbserial-*, /dev/cu.usbserial-*
ARDUINO_PORT = os.getenv("ARDUINO_PORT", "COM3")

# Arduino baud rate used by the experiment scripts.
ARDUINO_BAUDRATE = int(os.getenv("ARDUINO_BAUDRATE", "115200"))


# ============================================================
# EXPERIMENT CONFIGURATION
# ============================================================

# Experiment subject identifier.
EXPERIMENT_SUBJECT_ID = os.getenv(
    "EXPERIMENT_SUBJECT_ID",
    "subject_001"
)

# Block or session identifier for multi-block experiments.
BLOCK_IDENTIFIER = os.getenv(
    "BLOCK_IDENTIFIER",
    "block_1"
)

# Neural recording sample rate in Hz.
NEURAL_SAMPLE_RATE = int(
    os.getenv(
        "NEURAL_SAMPLE_RATE",
        "20000"
    )
)

# Number of neural samples per processing buffer.
SAMPLES_PER_BUFFER = int(
    os.getenv(
        "SAMPLES_PER_BUFFER",
        "4096"
    )
)

# Spike detection threshold in standard deviations.
SPIKE_DETECTION_THRESHOLD_SD = float(
    os.getenv(
        "SPIKE_DETECTION_THRESHOLD_SD",
        "5.0"
    )
)

# Refractory period after a detected threshold crossing, in ms.
SPIKE_REFRACTORY_PERIOD_MS = float(
    os.getenv(
        "SPIKE_REFRACTORY_PERIOD_MS",
        "1.0"
    )
)


# ============================================================
# OUTPUT CONFIGURATION
# ============================================================

FIGURE_DPI_WEB = int(
    os.getenv(
        "FIGURE_DPI_WEB",
        "150"
    )
)

FIGURE_DPI_PUBLICATION = int(
    os.getenv(
        "FIGURE_DPI_PUBLICATION",
        "600"
    )
)

FIGURE_FORMAT = os.getenv(
    "FIGURE_FORMAT",
    "png"
)


# ============================================================
# PATH UTILITIES
# ============================================================

def get_recordings_path(filename=None):
    """
    Return the Bonsai recordings directory or a file inside it.
    """
    if filename:
        return BONSAI_RECORDINGS_PATH / filename
    return BONSAI_RECORDINGS_PATH


def get_la_results_path(filename=None):
    """
    Return the LA results directory or a file inside it.
    """
    if filename:
        return LA_RESULTS_PATH / filename
    return LA_RESULTS_PATH


def get_runtime_table_path(filename=None):
    """
    Return the runtime table directory or a file inside it.
    """
    if filename:
        return RUNTIME_TABLE_DIR / filename
    return RUNTIME_TABLE_DIR


def get_re_analysis_data_path(filename=None):
    """
    Return the rotary encoder analysis data directory or a file inside it.
    """
    if filename:
        return RE_ANALYSIS_DATA_DIR / filename
    return RE_ANALYSIS_DATA_DIR


def get_re_analysis_table_path(filename=None):
    """
    Return the rotary encoder analysis table directory or a file inside it.
    """
    if filename:
        return RE_ANALYSIS_TABLE_DIR / filename
    return RE_ANALYSIS_TABLE_DIR


def get_bmi_performance_table_path(filename=None):
    """
    Return the BMI performance table directory or a file inside it.
    """
    if filename:
        return BMI_PERFORMANCE_TABLE_DIR / filename
    return BMI_PERFORMANCE_TABLE_DIR


def get_bmi_random_baseline_table_path(filename=None):
    """
    Return the BMI random-baseline table directory or a file inside it.
    """
    if filename:
        return BMI_RANDOM_BASELINE_TABLE_DIR / filename
    return BMI_RANDOM_BASELINE_TABLE_DIR


def get_open_ephys_recording_path(filename=None):
    """
    Return the Open Ephys recording directory or a file inside it.
    """
    if filename:
        return OPEN_EPHYS_RECORDING_DIR / filename
    return OPEN_EPHYS_RECORDING_DIR


def get_arduino_data_path(filename=None):
    """
    Return the Arduino data directory or a file inside it.
    """
    if filename:
        return ARDUINO_DATA_PATH / filename
    return ARDUINO_DATA_PATH


def get_network_storage_path(subdirectory=None, filename=None):
    """
    Return the network storage directory, an optional subdirectory, or a file.
    """
    path = NETWORK_STORAGE_PATH

    if subdirectory:
        path = path / subdirectory

    if filename:
        path = path / filename

    return path


def ensure_paths_exist():
    """
    Create the commonly used local output directories if they do not exist.

    This should only be used for local output folders. Be careful with network
    locations or read-only data folders.
    """
    paths = [
        BONSAI_RECORDINGS_PATH,
        LA_RESULTS_PATH,
        RUNTIME_TABLE_DIR,
        RE_ANALYSIS_DATA_DIR,
        RE_ANALYSIS_TABLE_DIR,
        BMI_PERFORMANCE_TABLE_DIR,
        BMI_RANDOM_BASELINE_TABLE_DIR,
        ARDUINO_DATA_PATH,
        BONSAI_ROOT_PATH,
    ]

    for path in paths:
        Path(path).mkdir(parents=True, exist_ok=True)


# ============================================================
# CONFIGURATION SUMMARY
# ============================================================

def print_configuration_summary():
    """
    Print the active configuration.
    """
    print("=" * 70)
    print("BONSAI PYTHON CODEBASE - CONFIGURATION")
    print("=" * 70)
    print(f"Bonsai recordings path:        {BONSAI_RECORDINGS_PATH}")
    print(f"LA results path:               {LA_RESULTS_PATH}")
    print(f"Runtime table directory:       {RUNTIME_TABLE_DIR}")
    print(f"RE analysis data directory:    {RE_ANALYSIS_DATA_DIR}")
    print(f"RE analysis table directory:   {RE_ANALYSIS_TABLE_DIR}")
    print(f"BMI performance table dir:     {BMI_PERFORMANCE_TABLE_DIR}")
    print(f"BMI random baseline table dir: {BMI_RANDOM_BASELINE_TABLE_DIR}")
    print(f"Open Ephys recording dir:      {OPEN_EPHYS_RECORDING_DIR}")
    print(f"Arduino data path:             {ARDUINO_DATA_PATH}")
    print(f"Bonsai root path:              {BONSAI_ROOT_PATH}")
    print(f"Network storage path:          {NETWORK_STORAGE_PATH}")
    print("-" * 70)
    print(f"Arduino port:                  {ARDUINO_PORT}")
    print(f"Arduino baudrate:              {ARDUINO_BAUDRATE}")
    print("-" * 70)
    print(f"Experiment subject ID:         {EXPERIMENT_SUBJECT_ID}")
    print(f"Block identifier:              {BLOCK_IDENTIFIER}")
    print(f"Neural sample rate:            {NEURAL_SAMPLE_RATE} Hz")
    print(f"Samples per buffer:            {SAMPLES_PER_BUFFER}")
    print(f"Spike threshold SD:            {SPIKE_DETECTION_THRESHOLD_SD}")
    print(f"Spike refractory period:       {SPIKE_REFRACTORY_PERIOD_MS} ms")
    print("-" * 70)
    print(f"Figure DPI web:                {FIGURE_DPI_WEB}")
    print(f"Figure DPI publication:        {FIGURE_DPI_PUBLICATION}")
    print(f"Figure format:                 {FIGURE_FORMAT}")
    print("=" * 70)


if __name__ == "__main__":
    print_configuration_summary()