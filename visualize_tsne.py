
import os
import torch
import numpy as np
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader, Subset
from sklearn.manifold import TSNE

from data.dataset import get_dataset
from models.cnn import CNN


# Configuration
CHECKPOINT_PATH = "checkpoints/mnist_fedstg_final.pth"
OUTPUT_DIR = "results/tsne"
BATCH_SIZE = 256
RANDOM_STATE = 2024
MAX_SAMPLES = 3000

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cuda" if torch.cuda.is_available()
    else "cpu"
)


def main():

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    if not os.path.exists(CHECKPOINT_PATH):
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}"
        )

    # Load MNIST test dataset
    _, test_dataset = get_dataset("mnist")

    # Use a reproducible subset for faster t-SNE
    rng = np.random.default_rng(RANDOM_STATE)
    indices = rng.choice(
        len(test_dataset),
        size=min(MAX_SAMPLES, len(test_dataset)),
        replace=False
    )

    subset = Subset(test_dataset, indices.tolist())
    loader = DataLoader(
        subset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    # Load trained global model
    model = CNN().to(DEVICE)
    state_dict = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE
    )
    model.load_state_dict(state_dict)
    model.eval()

    # Extract 512-dimensional features
    all_features = []
    all_labels = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(DEVICE)

            features = model.extract_features(images)

            all_features.append(features.cpu().numpy())
            all_labels.append(labels.numpy())

    features = np.concatenate(all_features, axis=0)
    labels = np.concatenate(all_labels, axis=0)

    print("Feature shape:", features.shape)

    # Generate t-SNE embedding
    tsne = TSNE(
        n_components=2,
        perplexity=30,
        learning_rate="auto",
        init="pca",
        max_iter=1000,
        random_state=RANDOM_STATE
    )

    embeddings = tsne.fit_transform(features)

    # Plot t-SNE
    plt.figure(figsize=(10, 8))

    scatter = plt.scatter(
        embeddings[:, 0],
        embeddings[:, 1],
        c=labels,
        cmap="tab10",
        s=12,
        alpha=0.75
    )

    colorbar = plt.colorbar(scatter, ticks=range(10))
    colorbar.set_label("Digit Class")

    plt.title("t-SNE Visualization of FedSTG on MNIST")
    plt.xlabel("t-SNE Dimension 1")
    plt.ylabel("t-SNE Dimension 2")
    plt.tight_layout()

    # Save PNG and PDF
    png_path = os.path.join(
        OUTPUT_DIR, "fedstg_mnist_tsne.png"
    )
    pdf_path = os.path.join(
        OUTPUT_DIR, "fedstg_mnist_tsne.pdf"
    )

    plt.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.savefig(pdf_path, bbox_inches="tight")

    print("\nt-SNE visualization completed!")
    print("PNG:", png_path)
    print("PDF:", pdf_path)

    plt.show()


if __name__ == "__main__":
    main()
