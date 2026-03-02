import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms, datasets
from torch.utils.data import DataLoader
from PIL import Image
import time
import pandas as pd
import plotly.express as px
import subprocess
import os
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, roc_curve, auc
from sklearn.preprocessing import label_binarize
from pathlib import Path


st.set_page_config(
    page_title="SN TRANSFER LEARNING",
    page_icon="🚀",
    layout="wide"
)

st.title("🚀 SN TRANSFER LEARNING")
st.markdown("Application d'évaluation et de benchmark de modèles en **Transfer Learning**")
st.markdown("---")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

st.sidebar.header("⚙️ Informations Matérielles")
st.sidebar.write("Appareil utilisé :", DEVICE)

if DEVICE.type == "cuda":
    gpu_name = torch.cuda.get_device_name(0)
    total_mem = torch.cuda.get_device_properties(0).total_memory / 1e9
    used_mem = torch.cuda.memory_allocated(0) / 1e9
    st.sidebar.write("GPU :", gpu_name)
    st.sidebar.metric("Mémoire GPU (GB)", f"{used_mem:.2f} / {total_mem:.2f}")
else:
    st.sidebar.info("Exécution sur CPU")


st.sidebar.header("🧠 Sélection du Modèle")

model_choice = st.sidebar.selectbox(
    "Choisir un modèle",
    ["resnet50", "efficientnet_b0", "mobilenet_v3"]
)


@st.cache_resource
def build_model(name, num_classes):

    if name == "resnet50":
        model = models.resnet50(weights="DEFAULT")
        model.fc = nn.Linear(model.fc.in_features, num_classes)

    elif name == "efficientnet_b0":
        model = models.efficientnet_b0(weights="DEFAULT")
        model.classifier[1] = nn.Linear(
            model.classifier[1].in_features, num_classes
        )

    elif name == "mobilenet_v3":
        model = models.mobilenet_v3_large(weights="DEFAULT")
        model.classifier[3] = nn.Linear(
            model.classifier[3].in_features, num_classes
        )

    model.to(DEVICE)
    model.eval()
    return model


st.header("🖼️ Prédiction sur Image")
st.write("Téléchargez une image pour tester la prédiction en temps réel.")

uploaded_file = st.file_uploader("Télécharger une image", type=["jpg", "png", "jpeg"])

if uploaded_file:

    image = Image.open(uploaded_file).convert("RGB")
    col1, col2 = st.columns([1, 1])

    with col1:
        st.image(image, use_container_width=True)

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])

    input_tensor = transform(image).unsqueeze(0).to(DEVICE)
    model = build_model(model_choice, 10)

    start = time.time()
    with torch.no_grad():
        outputs = model(input_tensor)
        probs = F.softmax(outputs, dim=1)
    inference_time = (time.time() - start) * 1000

    probs_np = probs.cpu().numpy()[0]
    top5_idx = probs_np.argsort()[-5:][::-1]

    with col2:
        st.success(f"Temps d'inférence : {inference_time:.2f} ms")

        df_probs = pd.DataFrame({
            "Classe": [f"Classe {i}" for i in top5_idx],
            "Probabilité": probs_np[top5_idx]
        })

        fig = px.bar(
            df_probs,
            x="Probabilité",
            y="Classe",
            orientation="h",
            text_auto=".3f",
            title="Top 5 des Prédictions"
        )

        st.plotly_chart(fig, use_container_width=True)


st.markdown("---")
st.header("📊 Évaluation sur Dataset")

DEFAULT_DATASET_PATH = Path("data/dataset")

dataset_input = st.text_input(
    "Chemin du dataset (format ImageFolder)",
    value=str(DEFAULT_DATASET_PATH)
)

dataset_path = Path(dataset_input)
st.caption(f"Chemin absolu détecté → {dataset_path.resolve()}")

if st.button("Lancer l'évaluation"):

    if not dataset_path.exists():
        st.error(f"Dataset introuvable : {dataset_path.resolve()}")
        st.stop()

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])

    dataset = datasets.ImageFolder(dataset_path, transform=transform)

    if len(dataset.classes) < 2:
        st.error("Le dataset doit contenir au moins 2 classes.")
        st.stop()

    NUM_CLASSES = len(dataset.classes)
    CLASS_NAMES = dataset.classes

    loader = DataLoader(dataset, batch_size=16, shuffle=False)
    model = build_model(model_choice, NUM_CLASSES)

    all_preds = []
    all_labels = []
    all_probs = []

    progress = st.progress(0)

    with torch.no_grad():
        for i, (images, labels) in enumerate(loader):

            images = images.to(DEVICE)
            outputs = model(images)
            probs = F.softmax(outputs, dim=1)
            preds = torch.argmax(probs, dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_probs.extend(probs.cpu().numpy())

            progress.progress((i + 1) / len(loader))

    accuracy = np.mean(np.array(all_preds) == np.array(all_labels))
    st.success(f"✅ Précision globale : {accuracy:.4f}")

    st.subheader("Matrice de Confusion")

    cm = confusion_matrix(all_labels, all_preds)

    fig_cm, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        ax=ax
    )
    ax.set_xlabel("Prédiction")
    ax.set_ylabel("Réel")
    st.pyplot(fig_cm)

    st.subheader("Courbes ROC")

    y_true_bin = label_binarize(all_labels, classes=list(range(NUM_CLASSES)))
    all_probs = np.array(all_probs)

    fig_roc, ax = plt.subplots(figsize=(7, 6))

    for i in range(NUM_CLASSES):
        fpr, tpr, _ = roc_curve(y_true_bin[:, i], all_probs[:, i])
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, label=f"{CLASS_NAMES[i]} (AUC={roc_auc:.2f})")

    ax.plot([0, 1], [0, 1], "k--")
    ax.set_xlabel("Taux de Faux Positifs")
    ax.set_ylabel("Taux de Vrais Positifs")
    ax.legend()
    st.pyplot(fig_roc)


st.markdown("---")
st.header("⚡ Benchmark Avancé")

if st.button("Lancer le Benchmark"):

    progress_bar = st.progress(0)
    log_container = st.empty()

    process = subprocess.Popen(
        ["python", "compare_models.py"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True
    )

    logs = ""

    for line in process.stdout:
        line = line.strip()

        if line.startswith("PROGRESS:"):
            percent = int(line.split(":")[1])
            progress_bar.progress(percent)

        logs += line + "\n"
        log_container.code(logs)

    progress_bar.progress(100)
    st.success("✅ Benchmark terminé avec succès")


if os.path.exists("benchmark_results.csv"):

    st.header("📈 Résultats du Benchmark")

    df = pd.read_csv("benchmark_results.csv")
    st.dataframe(df, use_container_width=True)

    col1, col2 = st.columns(2)

    with col1:
        fig1 = px.bar(df, x="Model", y="FPS", title="Comparaison FPS")
        st.plotly_chart(fig1, use_container_width=True)

    with col2:
        fig2 = px.bar(df, x="Model", y="Accuracy", title="Comparaison Précision")
        st.plotly_chart(fig2, use_container_width=True)

    best_model = df.sort_values("Score", ascending=False)["Model"].iloc[0]
    st.success(f"🏆 Meilleur modèle sélectionné automatiquement : {best_model}")


st.markdown("---")
st.markdown(
    "<center><b>Devoir de MBOG Aime Thierry — Session de Février 2026</b></center>",
    unsafe_allow_html=True
)
