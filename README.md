# CPU-Based Image Classification Web App (ResNet-18)

**Course:** BSD3513 — Introduction to Artificial Intelligence  
**Institution:** Universiti Malaysia Pahang Al-Sultan Abdullah (UMPSA)  
**Topic:** Chapter 5 — Computer Vision (Lab Report 5)  

🌐 **Live Web Application:** [https://ai-lab-5.streamlit.app/](https://ai-lab-5.streamlit.app/)

---

## Overview

A simple CPU-based image classification web application developed using PyTorch and Streamlit. The application uses a pre-trained ResNet-18 model trained on the ImageNet dataset to recognise and classify images into 1,000 predefined object categories.

Users can upload an image and view the top five predicted classes with their corresponding probabilities, presented through a prediction metric, table, and bar chart.

---

## Key Features

- **Strict CPU Execution:** Explicitly configured to run inference on `torch.device("cpu")` without requiring GPU acceleration.
- **Pre-trained ResNet-18 Model:** Uses `ResNet18_Weights.DEFAULT` in evaluation mode (`model.eval()`) with model caching (`@st.cache_resource`) for fast response times.
- **Automated Preprocessing Pipeline:** Applies the official transforms associated with the pre-trained weights (RGB conversion, resize to 256, center crop to $224 \times 224$, tensor scaling, and ImageNet normalization).
- **Gradient-Free Inference & Softmax:** Computes forward passes under `torch.no_grad()` and converts raw logits into class probabilities using `torch.nn.functional.softmax`.
- **Interactive Results & Visualization:** Displays the Top-1 confidence metric, a formatted Top-5 predictions table (`Pandas`), tensor dimensions, and a probability bar chart (`st.bar_chart`).

---

## Repository Structure

```text
├── computer_vision.py    # Main Streamlit & PyTorch classification application
├── requirements.txt      # CPU-only PyTorch and Streamlit dependencies
├── input_images/         # Sample test images used for evaluation
├── output/               # Screenshots of classification results and charts
└── README.md             # Project documentation
```

---

## Processing Pipeline

1. **Image Upload & RGB Conversion:** Accepts a `JPG`, `JPEG`, or `PNG` file via `st.file_uploader` and converts it into a 3-channel RGB image using `PIL.Image`.
2. **Preprocessing & Tensor Conversion:** Applies `ResNet18_Weights.DEFAULT.transforms()` and adds a batch dimension to produce a tensor of shape `(1, 3, 224, 224)`.
3. **CPU Inference:** Runs the input tensor through ResNet-18 on CPU without gradient tracking.
4. **Probability Ranking & Charting:** Applies Softmax across the 1,000 output logits, extracts the Top-5 classes via `torch.topk`, and renders both a Pandas DataFrame and a Streamlit bar chart.

---

## Run Locally

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/](https://github.com/)<your-username>/<your-repo-name>.git
   cd <your-repo-name>
   ```

2. **Install the required dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Launch the Streamlit application:**
   ```bash
   streamlit run computer_vision.py
   ```

---

## How to Use

1. **Open the Application:** Access the live app at [https://ai-lab-5.streamlit.app/](https://ai-lab-5.streamlit.app/) or launch it locally via `streamlit run computer_vision.py`.
2. **Upload an Image:** Click **Browse files** (or drag and drop) in the file uploader to select a `JPG`, `JPEG`, or `PNG` image (sample test images are available in the `input_images/` folder).
3. **Inspect Tensor Shapes (Optional):** Expand the **Tensor Shapes** section to compare the original `(C, H, W)` image dimensions against the preprocessed `(1, 3, 224, 224)` model input tensor.
4. **Review Classification Results:**
   - Check the **Top-1 Prediction** metric card for the highest-confidence class and percentage.
   - Examine the **Top-5 Predicted Classes** table for exact probability scores across the top five ImageNet labels.
   - View the **Prediction Probabilities** bar chart to visually compare confidence distribution across classes.

---

## Deployment & Sample Output

This application is deployed on **Streamlit Community Cloud** using `computer_vision.py` as the main entry point and `requirements.txt` configured with lightweight CPU-only PyTorch wheels. Sample test inputs are stored in `input_images/`, and screenshots of the classification outputs are saved in `output/`.

![Classification Output Preview](output/sample_output.png)
