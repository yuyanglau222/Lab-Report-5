import streamlit as st
import torch
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image
import pandas as pd

# Step 1: Configure page title and layout
st.set_page_config(
    page_title="CPU Image Classification (PyTorch ResNet-18)",
    page_icon="🖼️",
    layout="centered"
)

# Step 3: Configure the application to run strictly on CPU
device = torch.device("cpu")


# Step 4 & Step 5: Load pre-trained ResNet18 in eval mode + recommended transforms
@st.cache_resource
def load_model():
    weights = models.ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights)
    model.to(device)
    model.eval()
    preprocess = weights.transforms()
    labels = weights.meta["categories"]
    return model, preprocess, labels


model, resnet_preprocess, imagenet_labels = load_model()

# Main UI Header
st.title("Simple Image Classification Web App")
st.write("Using **PyTorch ResNet-18 (pretrained on ImageNet)** + Streamlit")


# Step 6: User interface to upload an image file (JPG or PNG)
uploaded_file = st.file_uploader(
    "Upload an image (JPG or PNG)",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    original_image = Image.open(uploaded_file).convert("RGB")

    st.subheader("Uploaded Image")
    st.image(original_image, caption="Input Image", use_container_width=True)

    # Step 5 & Step 7: Apply ResNet18 preprocessing, convert to tensor, run CPU inference
    input_tensor = resnet_preprocess(original_image).unsqueeze(0).to(device)

    with st.expander("Tensor Shapes"):
        original_tensor = transforms.ToTensor()(original_image)
        st.write(f"**Original Tensor:** `{tuple(original_tensor.shape)}` (C, H, W)")
        st.write(f"**Model Input Tensor:** `{tuple(input_tensor.shape)}` (Batch, C, H, W)")

    with torch.no_grad():
        outputs = model(input_tensor)
        # Step 8: Apply softmax and extract Top-5 predicted classes & probabilities
        probabilities = F.softmax(outputs[0], dim=0)

    top5_prob, top5_catid = torch.topk(probabilities, 5)

    results_df = pd.DataFrame({
        "Rank": range(1, 6),
        "Class": [imagenet_labels[idx] for idx in top5_catid.tolist()],
        "Probability": [float(p) for p in top5_prob.tolist()]
    })
    results_df["Probability (%)"] = (results_df["Probability"] * 100).round(2)

    st.subheader("Top-5 Predicted Classes")
    st.metric(
        label="Top-1 Prediction",
        value=results_df.iloc[0]["Class"],
        delta=f"{results_df.iloc[0]['Probability (%)']:.2f}% confidence"
    )
    st.dataframe(results_df, hide_index=True, use_container_width=True)

    # Step 9: Visualize prediction probabilities using a bar chart in Streamlit
    st.subheader("Prediction Probabilities")
    st.bar_chart(results_df.set_index("Class")["Probability"])

else:
    st.info("👆 Please upload a JPG or PNG image to classify it with ResNet-18.")
