# 🚀 AI-Based Background Removal using Image Segmentation (U²-Net)

## 📌 Overview

This project implements an AI-powered background removal system using image segmentation. It leverages a lightweight U²-Net architecture to separate foreground objects from the background and generate clean output images.

---

## ⚙️ 1. Environment Setup

### 🔹 Prerequisites

* Python 3.8 or higher
* Git installed

---

## 📦 2. Clone the Repository

```bash
git clone https://github.com/priyanshuranjan02/VITyarthi-Project-Computer-Vision.git
cd VITyarthi-Project-Computer-Vision
```

---

## 📥 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 📁 4. Dataset Setup

### 🔹 Prepare Dataset Structure

Ensure your dataset is organized as follows:

```
dataset/
├── images/
├── masks/
```

* Images → `.jpg` files
* Masks → `.png` files (white = object, black = background)

---

## 🧠 5. Train the Model

Run the following command to train the segmentation model:

```bash
python main.py --mode train --epochs 3 --batch_size 2
```

### 🔹 Output:

* Trained model will be saved at:

```
models/u2net.pth
```

---

## 🖼️ 6. Run Inference (Single Image)

Place your test image inside the `input/` folder and run:

```bash
python main.py --mode infer --input input/test.jpg --output output/result.png --bg white
```

---

## 📂 7. Run Inference (Batch Processing)

To process multiple images:

```bash
python main.py --mode infer --input input/ --output output/
```

---

## 🎨 8. Background Options

You can choose different background types:

| Option | Description      |
| ------ | ---------------- |
| white  | White background |
| black  | Black background |

Example:

```bash
python main.py --mode infer --input input/test.jpg --output output/result.png --bg black
```

---

## 📁 Project Structure

```
├── dataset/
├── input/
├── output/
├── models/
├── src/
├── main.py
├── metadata.csv
├── requirements.txt
├── Project File Tree.md
├── Report.pdf
├── README.md
```

---

## ⚠️ Notes

* Ensure dataset paths are correct before training
* Training on CPU may take time (~30–60 minutes)
* Use smaller dataset (200–500 images) for faster results

---

## 🚀 Future Improvements

* Add transparent background support
* Improve edge refinement
* Deploy as web application

---
