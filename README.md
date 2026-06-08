# Bonsai Python Codes

A comprehensive collection of Python scripts for analyzing, visualizing, and controlling brain-computer interface (BCI) experiments and data processing pipelines using the Bonsai framework.

##  Directory Structure

### **Analysis and plotting codes/**
Scripts for post-experiment data analysis and visualization.

#### *Analysis codes/*
- **AnalyseBMIRecordingsForSimulation.py** - Analyzes BMI (Brain-Machine Interface) recordings and prepares data for simulation
- **analyze_rotary_h5.py** - Analyzes rotary encoder data from HDF5 format files
- **extract_session_summary.py** - Extracts and summarizes session-level statistics from experiments
- **inspection_script.py** - General-purpose data inspection utility
- **LA_analysis.py** - Large amplitude signal analysis
- **offline_decoder_replay_validation.py** - Validates offline decoders by replaying recorded data
- **OpenEphysDataInspection.py** - Inspects and validates Open Ephys recording data
- **reconstruct_runtime_tables.py** - Reconstructs runtime state tables from raw recordings
- **reconstruct_runtime_tables_bmi.py** - BMI-specific runtime table reconstruction
- **RE_analysis.py** - Recording epoch analysis
- **SimulationLA.py** - Large amplitude signal simulation

#### *Plotting codes/*
- **BMIStabilityPlotter_Summary.py** - Plots BMI stability metrics and summary statistics
- **Censsored_distributions_from_recording.py** - Generates distribution plots from censored recording data
- **check_RE_tables.py** - Validates and checks recording epoch tables
- **construct_RE_tables.py** - Constructs recording epoch tables
- **Distributions_from_recording.py** - Extracts and plots distributions from raw recordings
- **Figure1_plotter.py** - Generates publication-ready figure 1

### **Arduino codes/**
Firmware and control scripts for Arduino-based hardware integration (sensors, actuators, data acquisition).

### **Experiment codes/**
Bonsai workflow definitions and experiment control scripts for running real-time BCI experiments.

##  Installation

### Requirements
- Python 3.8 or higher
- Required packages are listed in `requirements.txt`

### Setup

1. Clone the repository:
```bash
git clone https://github.com/Roelofjager/Bonsai-Python-codes.git
cd Bonsai-Python-codes
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

##  Dependencies

Key packages include:
- **Data Processing**: NumPy, Pandas, SciPy
- **Machine Learning**: scikit-learn, PyTorch, TensorFlow (via torch)
- **Visualization**: Matplotlib, Seaborn, Pillow
- **Hardware/IO**: PySerial, OpenCV
- **Data Formats**: HDF5 (h5py), OpenPyXL
- **Jupyter**: IPython, Jupyter (for interactive analysis)
- **Additional**: NetworkX, Sympy, and many scientific computing tools

##  Usage

### Running Analysis Scripts
```bash
python "Analysis and plotting codes/Analysis codes/analyze_rotary_h5.py"
```

### Running Plotting Scripts
```bash
python "Analysis and plotting codes/Plotting codes/Figure1_plotter.py"
```

### Running Experiments
Navigate to the `Experiment codes/` directory and follow the specific experiment's documentation.

##  Project Context

This codebase supports:
- **Neural Recording Analysis** - Processing and analyzing brain-machine interface recordings
- **BMI Decoder Validation** - Testing and validating offline and online decoders
- **Data Visualization** - Creating publication-quality figures for scientific papers
- **Real-time Experiment Control** - Bonsai-based experimental workflows for live BCI experiments
- **Hardware Integration** - Arduino-based sensor and actuator control

##  Key Features

- Comprehensive BMI analysis pipeline
- Real-time data processing with Bonsai workflows
- Offline decoder validation and replay
- Advanced plotting utilities for scientific publications
- Hardware integration for multi-modal experiments
- Support for multiple data formats (HDF5, binary, etc.)

##  Notes

- Ensure that required hardware (recordings, Arduino devices) is available before running hardware-dependent scripts
- Some scripts may require specific data formats or directory structures
- Check individual script docstrings for detailed parameter requirements
- Data paths may need to be adjusted based on your local setup

##  Author

Roelof Jager

---

For more information about individual scripts, please refer to the docstrings within each Python file or contact the author directly.
