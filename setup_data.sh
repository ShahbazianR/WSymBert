#!/bin/bash

# WSymBERT — Setup and Unzip Datasets Script
# This script extracts all compressed datasets so that training scripts can access them immediately.

echo "============================================="
echo "WSymBERT — Dataset Setup"
echo "============================================="

# 1. Unzip NVD Dataset
if [ -f "Nvd/Dataset/final.zip" ]; then
    echo "Extracting NVD dataset..."
    unzip -o Nvd/Dataset/final.zip -d Nvd/Dataset/
else
    echo "NVD dataset already extracted or final.zip missing."
fi

# 2. Unzip Combine Dataset
if [ -f "combine/Dataset/final.zip" ]; then
    echo "Extracting Combine dataset..."
    unzip -o combine/Dataset/final.zip -d combine/Dataset/
else
    echo "Combine dataset already extracted or final.zip missing."
fi

# 3. Unzip other Dataset files
if [ -d "Dataset" ]; then
    echo "Extracting other dataset baseline files..."
    if [ -f "Dataset/ALL_datasets.zip" ]; then
        unzip -o Dataset/ALL_datasets.zip -d Dataset/
    fi
    if [ -f "Dataset/5.zip" ]; then
        unzip -o Dataset/5.zip -d Dataset/
    fi
fi

echo "============================================="
echo "Setup finished! All datasets are ready for training."
echo "============================================="
