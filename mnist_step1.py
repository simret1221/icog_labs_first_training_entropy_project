from torchvision import datasets, transforms
train_dataset = datasets.MNIST(
    root="./data",
    train=True,
    download=True,
    transform=transforms.ToTensor()
)
"""
MNIST MLP Training with Custom Entropy & Cross-Entropy
Task: Understanding Model Confidence and Loss Using Entropy & Cross-Entropy
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt

# ─────────────────────────────────────────────
# STEP 0: Settings / Hyperparameters
# ─────────────────────────────────────────────
BATCH_SIZE   = 64
EPOCHS       = 5
LEARNING_RATE = 0.001
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")


# ─────────────────────────────────────────────
# STEP 1.1: Load MNIST Dataset
# ─────────────────────────────────────────────
transform = transforms.ToTensor()   # converts image pixels from [0,255] → [0.0, 1.0]

train_dataset = datasets.MNIST(root="./data", train=True,  download=True, transform=transform)
test_dataset  = datasets.MNIST(root="./data", train=False, download=True, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader  = DataLoader(test_dataset,  batch_size=BATCH_SIZE, shuffle=False)

print(f"Training samples : {len(train_dataset)}")
print(f"Test samples     : {len(test_dataset)}")


# ─────────────────────────────────────────────
# STEP 1.2: Define the MLP Model
# ─────────────────────────────────────────────
# MNIST images are 28×28 = 784 pixels (grayscale)
# We flatten them into a 1-D vector and pass through fully-connected layers.

class MLP(nn.Module):
    def __init__(self):
        super(MLP, self).__init__()
        self.network = nn.Sequential(
            nn.Flatten(),            # 28×28 → 784
            nn.Linear(784, 256),     # hidden layer 1
            nn.ReLU(),
            nn.Linear(256, 128),     # hidden layer 2
            nn.ReLU(),
            nn.Linear(128, 10),      # output: 10 classes (digits 0-9)
            # NOTE: No Softmax here — we apply it manually later
            # so we can study the raw probabilities ourselves.
        )

    def forward(self, x):
        return self.network(x)      # returns raw logits

model = MLP().to(DEVICE)
print(f"\nModel architecture:\n{model}")


# ─────────────────────────────────────────────
# HELPER: Numerically Stable Softmax
# Used in EVERY place we need probabilities.
# Why stable? Subtracting max prevents exp() overflow.
# ─────────────────────────────────────────────
def softmax(logits):
    shifted  = logits - logits.max(dim=1, keepdim=True).values
    exp_vals = torch.exp(shifted)
    return exp_vals / exp_vals.sum(dim=1, keepdim=True)   # shape [batch, 10]


# ─────────────────────────────────────────────
# STEP 2: Custom Cross-Entropy Loss
# (used INSTEAD of nn.CrossEntropyLoss)
# Formula: H(p,q) = -Σ p(x) * log(q(x))
# For one-hot true labels:  = -log(q[true_class])
# ─────────────────────────────────────────────
def custom_cross_entropy(logits, targets):
    """
    logits  : raw model output  [batch, 10]
    targets : true class index  [batch]

    Steps:
    1. Softmax → probabilities q
    2. Pick q[true_class] for each sample
    3. Return mean of -log(q[true_class])
    """
    # --- Softmax → probabilities ---
    probs = softmax(logits)   # shape [batch, 10]

    # --- Pick probability of the correct class ---
    eps = 1e-12                                              # avoid log(0)
    correct_probs = probs[range(len(targets)), targets]      # shape [batch]

    # --- Cross-entropy loss ---
    loss = -torch.log(correct_probs + eps)
    return loss.mean()


# ─────────────────────────────────────────────
# STEP 1.2 continued: Optimizer
# ─────────────────────────────────────────────
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)


# ─────────────────────────────────────────────
# STEP 1.3: Training Loop
# ─────────────────────────────────────────────
train_losses = []

print("\n── Training ──────────────────────────────")
for epoch in range(1, EPOCHS + 1):
    model.train()
    epoch_loss = 0.0

    for batch_idx, (images, labels) in enumerate(train_loader):
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        optimizer.zero_grad()               # 1. clear old gradients
        logits = model(images)              # 2. forward pass
        loss = custom_cross_entropy(logits, labels)  # 3. compute loss
        loss.backward()                     # 4. backprop
        optimizer.step()                    # 5. update weights

        epoch_loss += loss.item()

    avg_loss = epoch_loss / len(train_loader)
    train_losses.append(avg_loss)
    print(f"Epoch {epoch}/{EPOCHS}  |  Loss: {avg_loss:.4f}")

print("Training complete!\n")


# ─────────────────────────────────────────────
# STEP 2: Compute Entropy on Test Set
# Formula: H(p) = -Σ p(x) * log(p(x))
# ─────────────────────────────────────────────
def compute_entropy(probs_np):
    """
    probs_np : numpy array of shape [batch, num_classes]
    Returns  : 1-D array of entropy per sample

    Edge case: if p(x) = 0, the term 0 * log(0) is defined as 0
    (mathematically the limit as p→0 of p*log(p) = 0).
    We handle this with np.where.
    """
    eps = 1e-12
    # Replace zeros with eps inside log to avoid -inf, but
    # where p is truly 0 the whole term should be 0 → use np.where
    log_probs = np.where(probs_np > 0, np.log(probs_np + eps), 0.0)
    entropy = -np.sum(probs_np * log_probs, axis=1)
    return entropy


def compute_cross_entropy_np(probs_np, true_labels):
    """
    Compute cross-entropy per sample (numpy version for analysis).
    probs_np   : [N, 10] probability arrays
    true_labels: [N] integer class labels
    """
    eps = 1e-12
    correct_probs = probs_np[np.arange(len(true_labels)), true_labels]
    return -np.log(correct_probs + eps)


# ─────────────────────────────────────────────
# STEP 2 & 3: Evaluate on Test Set
# Collect: probabilities, predictions, entropy, cross-entropy
# ─────────────────────────────────────────────
model.eval()

all_probs   = []
all_preds   = []
all_labels  = []

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(DEVICE)
        logits = model(images)

        # Softmax → probabilities
        probs = softmax(logits)   # shape [batch, 10]

        preds = probs.argmax(dim=1)

        all_probs.append(probs.cpu().numpy())
        all_preds.append(preds.cpu().numpy())
        all_labels.append(labels.numpy())

all_probs  = np.vstack(all_probs)   # [10000, 10]
all_preds  = np.concatenate(all_preds)
all_labels = np.concatenate(all_labels)

# Accuracy
accuracy = (all_preds == all_labels).mean() * 100
print(f"Test Accuracy: {accuracy:.2f}%\n")

# Entropy per sample
entropy_vals = compute_entropy(all_probs)

# Cross-entropy loss per sample
ce_vals = compute_cross_entropy_np(all_probs, all_labels)

# Correct / incorrect masks
correct_mask   = (all_preds == all_labels)
incorrect_mask = ~correct_mask

# ─────────────────────────────────────────────
# Analysis printout
# ─────────────────────────────────────────────
print("── Entropy Analysis ──────────────────────")
print(f"Average entropy  (all)       : {entropy_vals.mean():.4f}")
print(f"Average entropy  (correct)   : {entropy_vals[correct_mask].mean():.4f}")
print(f"Average entropy  (incorrect) : {entropy_vals[incorrect_mask].mean():.4f}")

print("\n── Cross-Entropy Loss Analysis ───────────")
print(f"Average CE loss  (all)       : {ce_vals.mean():.4f}")
print(f"Average CE loss  (correct)   : {ce_vals[correct_mask].mean():.4f}")
print(f"Average CE loss  (incorrect) : {ce_vals[incorrect_mask].mean():.4f}")


# ─────────────────────────────────────────────
# STEP 4: Visualizations
# ─────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("MNIST MLP — Entropy & Cross-Entropy Analysis", fontsize=15, fontweight="bold")

# --- Plot 1: Training Loss Curve ---
axes[0, 0].plot(range(1, EPOCHS + 1), train_losses, marker="o", color="steelblue", linewidth=2)
axes[0, 0].set_title("Training Loss per Epoch")
axes[0, 0].set_xlabel("Epoch")
axes[0, 0].set_ylabel("Cross-Entropy Loss")
axes[0, 0].grid(True, alpha=0.3)

# --- Plot 2: Histogram of Entropy ---
axes[0, 1].hist(entropy_vals[correct_mask],   bins=50, alpha=0.6, color="green",  label="Correct")
axes[0, 1].hist(entropy_vals[incorrect_mask], bins=50, alpha=0.6, color="red",    label="Incorrect")
axes[0, 1].set_title("Entropy Distribution (Correct vs Incorrect)")
axes[0, 1].set_xlabel("Entropy H(p)")
axes[0, 1].set_ylabel("Count")
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3)

# --- Plot 3: Box Plot — Entropy ---
axes[1, 0].boxplot(
    [entropy_vals[correct_mask], entropy_vals[incorrect_mask]],
    labels=["Correct", "Incorrect"],
    patch_artist=True,
    boxprops=dict(facecolor="lightblue"),
)
axes[1, 0].set_title("Entropy: Correct vs Incorrect Predictions")
axes[1, 0].set_ylabel("Entropy H(p)")
axes[1, 0].grid(True, alpha=0.3)

# --- Plot 4: Box Plot — Cross-Entropy Loss ---
axes[1, 1].boxplot(
    [ce_vals[correct_mask], ce_vals[incorrect_mask]],
    labels=["Correct", "Incorrect"],
    patch_artist=True,
    boxprops=dict(facecolor="lightsalmon"),
)
axes[1, 1].set_title("Cross-Entropy Loss: Correct vs Incorrect")
axes[1, 1].set_ylabel("Cross-Entropy Loss")
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("./analysis_plots.png", dpi=150, bbox_inches="tight")
print("\nPlot saved → analysis_plots.png")


# ─────────────────────────────────────────────
# STEP 5: Find High / Low Entropy Examples
# ─────────────────────────────────────────────
sorted_idx = np.argsort(entropy_vals)

low_entropy_idx  = sorted_idx[:5]    # most confident
high_entropy_idx = sorted_idx[-5:]   # most uncertain

def show_examples(indices, title, filename):
    fig, axes = plt.subplots(1, len(indices), figsize=(15, 3))
    fig.suptitle(title, fontsize=13, fontweight="bold")
    for i, idx in enumerate(indices):
        img  = test_dataset[idx][0].squeeze().numpy()
        prob = all_probs[idx]
        pred = all_preds[idx]
        true = all_labels[idx]
        H    = entropy_vals[idx]
        CE   = ce_vals[idx]

        axes[i].imshow(img, cmap="gray")
        axes[i].axis("off")
        axes[i].set_title(
            f"True: {true}  Pred: {pred}\n"
            f"H={H:.3f}  CE={CE:.3f}\n"
            f"Conf: {prob.max()*100:.1f}%",
            fontsize=8
        )
    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches="tight")
    print(f"Saved → {filename}")

show_examples(low_entropy_idx,  "Low Entropy — Confident Predictions",  "low_entropy_examples.png")
show_examples(high_entropy_idx, "High Entropy — Uncertain Predictions", "high_entropy_examples.png")

print("\n✅ All done! Check the output files.")