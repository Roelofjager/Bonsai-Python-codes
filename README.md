# Bonsai Python Codes

A comprehensive framework for **real-time brain-computer interface (BCI) experiments**, **neural data analysis**, and **publication-quality figure generation**. This codebase integrates the Bonsai reactive platform for closed-loop control, Arduino hardware interfaces, and neurophysiology recording systems (Open Ephys).

## Scientific Overview

This project implements synchronized multi-modal recording for discrete behavioral tasks (Rotary Encoder, Large-Amplitude BMI):
- **Neural recording** at 20 kHz via Open Ephys acquisition
- **Real-time spike detection** with threshold crossing (5 SD) and refractory period enforcement
- **BMI decoder** computing EMA-smoothed firing rates → motor commands
- **Motorized control** via Arduino stepper/relay drivers with position feedback
- **Reward gating** by position or lick sensors, solenoid pulse delivery
- **Multi-modal synchronization** of neural, motor, camera, and TTL timing
- **Post-hoc validation** with offline decoder replay and trial-level metrics

## HDF5 Data Structure

All recordings follow a standardized hierarchical format:
```
/meta            - Recording parameters (sample_rate, channels, acquisition system)
/trial           - Trial outcomes (end_time, end_reason, success flag)
/motor           - Motor commands and position feedback
/neural          - Raw buffers (n_buffers × samples × channels), spike timestamps
/camera          - Frame numbers and timestamps for video validation
/viz             - Continuous state snapshots (trial state, firing rates, decoder output)
/firing_rate     - EMA-smoothed neural firing rates
/bonsai          - Trial state machine events and command timing
/debug           - Debug event logs
```

## Directory Structure

### **Analysis and plotting codes/**
Post-experiment data processing and figure generation.

#### *Analysis codes/*
**Purpose:** Extract trial-level and session-level metrics from HDF5 recordings

- **RE_analysis.py** - Rotary encoder task analysis; extracts trial outcomes, timing, behavioral metrics from `/trial`, `/motor`, `/bonsai` groups; normalizes ragged arrays → DataFrame conversion
- **LA_analysis.py** - Large-amplitude neural signal analysis; reconstructs trial rows from continuous `/viz` snapshots for BMI recordings with mismatched array lengths
- **AnalyseBMIRecordingsForSimulation.py** - Computes censored random baseline comparisons; generates random non-directed movement simulations and Z-scores vs random baseline for BMI control validation
- **offline_decoder_replay_validation.py** - Offline spike detection and decoder replay; reconstructs raw neural buffers and re-runs full pipeline (threshold crossing → refractory filtering → EMA firing rates → decoder output) to validate online processing
- **OpenEphysDataInspection.py** - Inspects Open Ephys binary recordings; applies line-noise notch filtering (50/100/150 Hz), FFT analysis, spectral visualization
- **extract_session_summary.py** - Batch session processor; iterates multiple HDF5 files and generates summary statistics (success rates, trial counts, durations per session)
- **analyze_rotary_h5.py** - Rotary encoder HDF5 analysis; encoder step tracking and position metrics
- **reconstruct_runtime_tables.py** / **reconstruct_runtime_tables_bmi.py** - Reconstruct trial/motor/firing-rate CSV tables from HDF5 hierarchies
- **SimulationLA.py** - Synthetic large-amplitude signal generation for testing spike detection and decoder logic

**Key Workflows:** Load HDF5 → normalize ragged arrays → compute trial-level statistics → export CSV tables

**Libraries:** h5py, pandas, numpy, scipy (wilcoxon, binomtest), matplotlib

#### *Plotting codes/*
**Purpose:** Generate publication-ready multi-panel figures from analyzed data

- **Figure1_plotter.py** - Synchronized runtime overview (6+ panel layout); validates closed-loop system synchronization across trial state machine, motor position, target, decoder output, Arduino commands/steps, reward delivery; plots shared time axis with annotations
- **Figure_RE_learning.py** - Behavioral learning curves across rotary encoder sessions (success rate by session, trial duration, path efficiency, success by starting position, target-directed steps, numerical summary)
- **offline_replay_neural_to_action.py** - Neural-to-action pipeline reconstruction; plots raw waveforms, differentiated traces, spike events (threshold crossings), EMA firing rates, decoder output, Arduino motor steps with online vs offline comparison
- **BMIStabilityPlotter_Summary.py** - Decoder stability metrics across sessions (temporal stability trends)
- **Distributions_from_recording.py** / **Censsored_distributions_from_recording.py** - Trial outcome distributions (success/timeout) with optional censoring filters
- **construct_RE_tables.py** / **check_RE_tables.py** - Build and validate rotary encoder analysis tables from HDF5
- **Waveform_inspection.py** - Visual inspection of raw neural waveforms with spike event overlays

**Styling:** Arial font, 9-11pt sizes, 0.8pt linewidths, 600-700 DPI for publication submissions

### **Arduino codes/**
Real-time hardware control firmware (C/Arduino IDE based).

**Functionality (inferred from experiment scripts):**
- Serial communication protocol (COM3, 115200 baud) with Bonsai
- **Motor control:** Stepper driver pulse commands, forward/backward directional control, discrete encoder steps, configurable min interval (0.02 s), max travel limits (10-15 steps)
- **Position feedback:** Rotary encoder reading and echo to host
- **Reward delivery:** Solenoid relay TTL pulse triggering with adjustable pulse duration
- **Real-time responsiveness:** Sub-millisecond command processing and state echo

### **Experiment codes/**
Real-time experimental control and data recording via Bonsai workflows.

**Core Experiment Scripts:**
- **RE_ExpScript_2605_StopAtZero.py** - Rotary encoder behavioral task; discrete motorized stage with lock mode, target-seeking, position-gated success conditions, serial Arduino control (COM3), HDF5 recording
- **LA_Experiment_2105_StopAtZero.py** - Large-amplitude (LA) closed-loop BMI task; acquires 20 kHz neural buffers from Open Ephys/Bonsai, performs spike detection (threshold crossing, refractory filtering), computes EMA firing rates, runs decoder, commands Arduino motor steps + reward pulses, logs all data to HDF5
- **LA_Experiment_2105_StopAtZero_Viz.py** - Real-time visualization companion; parallel process plotting trial state, firing rates, decoder output during recording
- **Camera test codes/** - Camera frame logging and validation; records frame numbers, timestamps, perf_counter; estimates FPS; validates frame sequencing integrity

**Task Variants:**
- **RE_Mode_With_F_And_B_Control/** - Forward/backward directional motor control extension
- **RE_Wheel_One_Direction_Only/** - Simplified unidirectional variant
- **RE_assisted_wheel_control/** - Motor assist/resistance during task execution

**Recording Parameters (Standardized):**
- **Neural:** 20 kHz sample rate, 4096 samples/buffer, 2 channels, 5 SD spike threshold, 1 ms refractory period
- **Motor:** Discrete encoder steps, 0.02 s minimum interval, 10-15 step max travel
- **Reward:** Position-gated or lick-gated TTL pulses, Arduino-controlled solenoid duration
- **Trial Control:** 45 s maximum trial duration, success conditions based on position/lick/combined logic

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

| Category | Libraries | Version | Purpose |
|----------|-----------|---------|---------|
| **Data I/O** | h5py | 3.15.1 | HDF5 hierarchical data storage |
|  | pandas | 3.0.1 | Tabular data manipulation |
|  | numpy | 2.3.5 | Numerical arrays and matrix operations |
|  | openpyxl | 3.1.5 | Excel file I/O |
| **Signal Processing** | scipy | 1.16.3 | Filtering (iirnotch, filtfilt), statistics (wilcoxon) |
|  | scikit-learn | 1.8.0 | Machine learning, preprocessing |
| **Visualization** | matplotlib | 3.10.7 | Publication-quality plotting |
|  | seaborn | 0.13.2 | Statistical visualization |
|  | pillow | 12.0.0 | Image I/O and processing |
| **Neural/ML** | torch | 2.1.0+cu126 | Neural network decoders (CUDA 12.6) |
|  | torchvision, torchinfo | 0.25.0+ | Vision models and inspection |
| **Hardware/IO** | pyserial | 3.5 | Arduino serial communication |
|  | opencv-python | 4.13.0.92 | Camera/video input and processing |
| **Jupyter/Dev** | ipython, jupyter-core | 9.8.0, 5.9.1 | Interactive analysis notebooks |
|  | ipykernel | 7.1.0 | Jupyter kernel |

**Installation:**
```bash
pip install -r requirements.txt
```

All dependencies are pinned to specific versions for reproducibility.

##  Usage

### Running Analysis Scripts

Extract trial metrics from a single HDF5 file:
```bash
python "Analysis and plotting codes/Analysis codes/RE_analysis.py" --input recording.h5 --output analysis.csv
python "Analysis and plotting codes/Analysis codes/LA_analysis.py" --input bmi_recording.h5
```

Batch process multiple sessions:
```bash
python "Analysis and plotting codes/Analysis codes/extract_session_summary.py" --session_dir /path/to/recordings
```

Validate offline decoder:
```bash
python "Analysis and plotting codes/Analysis codes/offline_decoder_replay_validation.py" --input recording.h5 --output replay_results.csv
```

Inspect Open Ephys recordings:
```bash
python "Analysis and plotting codes/Analysis codes/OpenEphysDataInspection.py" --ephys_dir /path/to/openephys
```

### Running Plotting Scripts

Generate publication figures:
```bash
python "Analysis and plotting codes/Plotting codes/Figure1_plotter.py" --trial_table trial_table.csv --motor_table motor_table.csv --runtime_table runtime_table.csv --output fig1.png
```

Plot behavioral learning curves:
```bash
python "Analysis and plotting codes/Plotting codes/Figure_RE_learning.py" --behavior_data sessions.csv
```

### Running Experiments

1. Start Bonsai with the appropriate workflow
2. Run the experiment script:
```bash
python "Experiment codes/LA_Experiment_2105_StopAtZero.py"
```

**Prerequisites:**
- Open Ephys recording system configured and running
- Arduino firmware loaded on microcontroller
- Serial port COM3 available at 115200 baud
- HDF5 output directory writable
- Bonsai reactive framework running the experiment workflow

##  Project Context

### Core Workflows

1. **Real-Time Experiment Recording**
   - Bonsai acquires neural data at 20 kHz from Open Ephys
   - Spike detection applied in real-time (threshold crossing)
   - EMA firing rates computed and fed to BMI decoder
   - Decoder output commands Arduino stepper pulses
   - Position feedback logged; rewards gated by task conditions
   - All data (neural, motor, camera, rewards, state) written to HDF5

2. **Post-Experiment Analysis**
   - HDF5 files parsed and normalized (ragged arrays → DataFrames)
   - Trial-level metrics extracted (success, duration, path efficiency)
   - Firing rate statistics and decoder performance computed
   - Results exported as CSV tables

3. **Offline Decoder Validation**
   - Raw neural buffers extracted from HDF5
   - Spike detection re-applied offline (identical parameters)
   - EMA firing rates and decoder output recomputed
   - Compared against online recording for validation

4. **Figure Generation**
   - CSV tables loaded and merged on shared time axis
   - Multi-panel layouts created (6+ panels per figure)
   - Publication styling applied (Arial, 0.8pt lines, 600-700 DPI)
   - Figures saved as PNG/PDF for submissions

### Supported Behavioral Tasks

- **Rotary Encoder (RE)** - Discrete motorized stage with target-seeking, position-feedback, discrete steps (0.02 s interval), max 10-15 steps
- **Large-Amplitude (LA) BMI** - Closed-loop decoder with real-time neural feedback, position or lick-gated success, Arduino reward delivery

This codebase supports:
- **Real-time neural recording** from Open Ephys amplifiers (20 kHz multi-channel)
- **Real-time spike detection** (threshold crossing, refractory filtering)
- **BMI decoder implementation** (threshold crossing → EMA firing rate → motor output)
- **Hardware integration** via serial Arduino communication (COM3, 115200 baud)
- **Multi-modal synchronization** (neural ↔ motor ↔ camera ↔ rewards ↔ TTL)
- **Publication-quality figure generation** with consistent styling
- **Offline analysis and validation** pipelines

##  Key Features

- ✅ **Synchronized closed-loop recording** - Neural buffers, motor commands, camera frames, TTL rewards all timestamped and aligned
- ✅ **Real-time spike detection** - Threshold crossing with configurable refractory period (1 ms default)
- ✅ **Online/offline decoder validation** - Identical spike detection and EMA firing rate computation for comparison
- ✅ **Publication-quality figures** - Multi-panel layouts with consistent Arial styling, 600-700 DPI
- ✅ **Batch session processing** - Single command to process multiple HDF5 recordings
- ✅ **Open Ephys integration** - Direct support for Open Ephys binary data, notch filtering for line noise
- ✅ **Arduino hardware control** - Serial stepper/relay control, position feedback, sub-millisecond responsiveness
- ✅ **Flexible task variants** - RE with directional control, assisted modes, BMI decoder swapping
- ✅ **Statistical validation** - Wilcoxon tests, Z-score comparisons, censored random baseline controls

##  Notes

- **Hardware Requirements:**
  - Open Ephys recording system with neural amplifiers (20 kHz capable)
  - Arduino microcontroller with stepper driver and relay circuit
  - Motorized stage (rotary encoder or linear slide)
  - Lick port with TTL sensor (optional, for reward gating)
  - USB camera (optional, for video validation)

- **Data Format:**
  - All recordings use HDF5 with standardized group structure
  - CSV analysis tables (trial_table.csv, motor_table.csv, runtime_table.csv) generated from HDF5
  - Figures saved as PNG (72-150 DPI for web) and PDF (600-700 DPI for publication)

- **Configuration:**
  - Serial port COM3 hardcoded in experiment scripts; modify for different Arduino connections
  - Spike detection threshold (5 SD) and refractory period (1 ms) adjustable per experiment
  - EMA smoothing window, decoder parameters, and trial duration limits configurable

- **Compatibility:**
  - Tested with Bonsai 2.x reactive framework
  - Open Ephys plugin API v0.5+
  - Python 3.8+
  - Windows 10/11 (Linux/macOS support untested)

##  Author

Roelof Jager


---

*Last updated: June 2026*
