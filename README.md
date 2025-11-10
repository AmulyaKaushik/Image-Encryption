# Image Encryption using Chaos and DNA/RNA Encoding

## Overview
This project is a **Streamlit-based web app** that performs **image encryption and decryption** using a combination of **chaos theory** and **DNA/RNA-inspired encoding** techniques.  
It demonstrates how bio-inspired operations and chaotic systems can be applied to secure digital images.

The app allows users to:
- Upload one or multiple images
- Automatically arrange them into canvases
- Encrypt and decrypt each image
- Visually compare the encrypted and decrypted results

---

## Features
- Supports **multiple image uploads**
- Works with **256×256** and **512×512** images
- Uses a **3D sine chaotic system** to generate pseudo-random sequences
- Applies **DNA/RNA encoding** and **mutation rules** for encryption
- Fully reversible decryption process
- Built with **Streamlit** for an interactive user interface

---

## Technologies Used
- **Python 3.8+**
- **Streamlit** — Web interface
- **NumPy** — Numerical operations
- **Pillow (PIL)** — Image processing
- **Matplotlib** — Visualization

---

## Working Principle

### 1. SHA-256 Hashing
The pixel data of each image is hashed using SHA-256 to generate a unique binary key.

### 2. Chaotic Map Generation
The hash values are used to initialize a 3D sine chaotic system that generates unpredictable pseudo-random sequences.

### 3. DNA Encoding
Each pixel value is represented in binary and encoded into a DNA sequence (A, T, C, G) using predefined mapping rules.

### 4. RNA Transcription & Mutation
DNA sequences are transcribed into RNA sequences (A, U, C, G) and mutated using values from the chaotic sequence.

### 5. RNA Computation (XOR-like Operation)
Two RNA sequences are combined using an XOR-like logical rule table to produce the encrypted image data.

### 6. Decryption
All transformations are applied in reverse order to perfectly reconstruct the original image.

---

## Folder Structure
ImageEncryption/
│
├── main.py # Main Streamlit application file
├── README.md # Project documentation
├── requirements.txt # Dependency list (optional)
└── sample_images/ # Optional folder for test images

---

## Installation

### Step 1: Clone the repository
```bash
git clone https://github.com/AmulyaKaushik/Image-Encryption.git
cd ImageEncryption
```

### Step 3: Install dependencies
```bash
pip install streamlit numpy pillow matplotlib
```
### Step 4: Run the Streamlit app
```bash
streamlit run main.py
```
After running, open the displayed local URL (usually http://localhost:8501) in your browser.

---

### Usage

Upload one or more images (must be 256×256 or 512×512 in size).
Click “Encrypt and Decrypt Images.”
The app will:
Combine small images into 512×512 canvases
Encrypt and decrypt each image
Display encrypted and decrypted results side-by-side

---

### License

This project is released under the MIT License.
You are free to use, modify, and distribute it for personal or academic purposes.