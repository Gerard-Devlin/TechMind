---
icon: simple/anaconda
---

[TOC]

---

## I. Install Miniconda
Official download link: [Anaconda](https:www.anaconda.com/download/success)

**Be sure to check `Add Miniconda to PATH` during installation.**

```bash
conda --version # Verify that the installation was successful.
```

```bash
conda create -n myenv python=3.10   # Create an environment
conda activate myenv                # Activate the environment
conda deactivate                    # Exit the environment
conda env list                      # View the environment list.
```

```bash
conda install numpy pandas matplotlib   # Install common packages
conda list | findstr numpy              # Search for installed packages.
```

---

## II. Install the CUDA Toolkit

CUDA Official Download (Historical Versions): [CUDA Toolkit Archive](https://developer.nvidia.com/cuda-toolkit-archive)


!!! danger
    - It is not recommended to use the latest CUDA version directly.
    - The CUDA version, graphics card driver, and PyTorch version must be aligned.

??? example "Version Comparison Table"

    | CUDA Toolkit Version | Linux Driver Version (x86_64) | Windows Driver Version (x86_64) |
    |----------------|--------------------------|----------------------------|
    | CUDA 11.8 GA | ≥ 520.61.05 | ≥ 522.06 |
    | CUDA 11.7 Update 1 | ≥ 515.48.07 | ≥ 516.31 |
    | CUDA 11.7 GA | ≥ 515.43.04 | ≥ 516.01 |
    | CUDA 11.6 Update 2 | ≥ 510.47.03 | ≥ 511.65 |
    | CUDA 11.6 Update 1 | ≥ 510.47.03 | ≥ 511.65 |
    | CUDA 11.6 GA | ≥ 510.39.01 | ≥ 511.23 |
    | CUDA 11.5 Update 2 | ≥ 495.29.05 | ≥ 496.13 |
    | CUDA 11.5 Update 1 | ≥ 495.29.05 | ≥ 496.13 |
    | CUDA 11.5 GA | ≥ 495.29.05 | ≥ 496.04 |
    | CUDA 11.4 Update 4 | ≥ 470.82.01 | ≥ 472.50 |
    | CUDA 11.4 Update 3 | ≥ 470.82.01 | ≥ 472.50 |
    | CUDA 11.4 Update 2 | ≥ 470.57.02 | ≥ 471.41 |
    | CUDA 11.4 Update 1 | ≥ 470.57.02 | ≥ 471.41 |
    | CUDA 11.4.0 GA | ≥ 470.42.01 | ≥ 471.11 |
    | CUDA 11.3.1 Update 1 | ≥ 465.19.01 | ≥ 465.89 |
    | CUDA 11.3.0 GA | ≥ 465.19.01 | ≥ 465.89 |
    | CUDA 11.2.2 Update 2 | ≥ 460.32.03 | ≥ 461.33 |
    | CUDA 11.2.1 Update 1 | ≥ 460.32.03 | ≥ 461.09 |
    | CUDA 11.2.0 GA | ≥ 460.27.03 | ≥ 460.82 |
    | CUDA 11.1.1 Update 1 | ≥ 455.32 | ≥ 456.81 |
    | CUDA 11.1 GA | ≥ 455.23 | ≥ 456.38 |
    | CUDA 11.0.3 Update 1 | ≥ 450.51.06 | ≥ 451.82 |


    | CUDA environment | Supported PyTorch versions |
    |-----------|---------------------|
    | 9.2 | 0.4.1, 1.2.0, 1.4.0, 1.5.0(1), 1.6.0, 1.7.0(1) |
    | 10.0 | 1.2.0, 1.1.0, 1.0.0(1) |
    | 10.1 | 1.4.0, 1.5.0(1), 1.6.0, 1.7.0(1) |
    | 10.2 | 1.5.0(1), 1.6.0, 1.7.0(1), 1.8.0(1), 1.9.0, 1.10.0, 1.10.1, 1.11.0, 1.12.0, 1.12.1 |
    | 11.0 | 1.7.0(1) |
    | 11.1 | 1.8.0(1), 1.9.0, 1.10.0 |
    | 11.3 | 1.8.0(1), 1.9.0, 1.9.1, 1.10.0, 1.10.1, 1.11.0, 1.12.0, 1.12.1 |
    | 11.6 | 1.8.0(1), 1.9.0, 1.10.0, 1.12.0, 1.12.1 |
    | 11.7 | 1.12.0, 1.12.1, 1.13.1 |

---

## III. Install cuDNN

Official download link: [cuDNN Archive](https://developer.nvidia.com/rdp/cudnn-archive)

> Note: The cuDNN version must be consistent with the main CUDA version (11.x for 11.x).

Extract and copy cuDNN to the following directory (taking CUDA 11.7 as an example):

```
C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.7\bin
```

---

## IV. Install PyTorch

Official historical version page: [Previous PyTorch Versions](https://pytorch.org/get-started/previous-versions/)

!!! success "It is recommended to choose a stable installation."

    It is recommended to choose a stable installation.

    - CUDA: **11.7**
    - PyTorch: **1.13.1**

    ```
    conda install pytorch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 pytorch-cuda=11.7 -c pytorch -c nvidia
    ```

    NumPy version alignment (very important)

    ```
    conda install -c conda-forge numpy=1.22.4
    ```
