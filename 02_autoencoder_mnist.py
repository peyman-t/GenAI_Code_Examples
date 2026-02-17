"""
=============================================================================
EXAMPLE 2 — Simple Autoencoder on MNIST
=============================================================================
Lecture reference: Chapter 4 (Autoencoders & VAEs)

KEY IDEA:
  An autoencoder squeezes data through a tiny "bottleneck" and tries to
  reconstruct the original input on the other side.

      Input image (784 pixels)
          ↓
      ENCODER (compress to just 16 numbers)
          ↓
      Bottleneck — the "latent code" (16 numbers)
          ↓
      DECODER (reconstruct back to 784 pixels)
          ↓
      Output image (should look like the input)

  The bottleneck forces the model to learn ONLY the important features.
  This is the foundation of VAEs and many generative models.

Requirements:  pip install torch torchvision matplotlib
=============================================================================
"""

import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt

# ── 1. Load MNIST handwritten digits ───────────────────────────────────────
#   Each image is 28×28 = 784 pixels, values between 0 and 1.
#   We only need the training set for this demo.
transform = transforms.ToTensor()
dataset = torchvision.datasets.MNIST(
    root='./data', train=True, download=True, transform=transform
)
loader = torch.utils.data.DataLoader(dataset, batch_size=128, shuffle=True)
print(f"Loaded {len(dataset)} images of handwritten digits (28×28 pixels)\n")


# ── 2. Define the Autoencoder ──────────────────────────────────────────────
#   This is the simplest possible autoencoder: just fully-connected layers.
#   No convolutions, no fancy math — just squeeze and expand.
class SimpleAutoencoder(nn.Module):
    def __init__(self):
        super().__init__()

        # ENCODER: 784 -> 128 -> 16
        # Takes a flat image (784 numbers) and compresses it to 16 numbers.
        self.encoder = nn.Sequential(
            nn.Linear(784, 128),    # 784 pixels -> 128 features
            nn.ReLU(),              # activation function (keeps things non-linear)
            nn.Linear(128, 16),     # 128 features -> 16 numbers (the bottleneck!)
            nn.ReLU(),
        )

        # DECODER: 16 -> 128 -> 784
        # Takes those 16 numbers and tries to reconstruct the full image.
        self.decoder = nn.Sequential(
            nn.Linear(16, 128),     # 16 numbers -> 128 features
            nn.ReLU(),
            nn.Linear(128, 784),    # 128 features -> 784 pixels
            nn.Sigmoid(),           # output between 0 and 1 (pixel values)
        )

    def forward(self, x):
        code = self.encoder(x)     # compress
        reconstructed = self.decoder(code)  # reconstruct
        return reconstructed


# ── 3. Train the autoencoder ───────────────────────────────────────────────
#   The loss is simply: how different is the output from the input?
#   We want output ≈ input, so we minimize the difference (MSE loss).
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = SimpleAutoencoder().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
loss_fn = nn.MSELoss()   # Mean Squared Error: measures pixel-by-pixel difference

NUM_EPOCHS = 5  # 5 passes through the full dataset (quick for a demo)

print("Training the autoencoder...")
for epoch in range(NUM_EPOCHS):
    total_loss = 0
    for images, _ in loader:  # we ignore labels — autoencoders are unsupervised!
        # Flatten each 28×28 image into a vector of 784 numbers
        images = images.view(-1, 784).to(device)

        # Forward pass: compress and reconstruct
        output = model(images)

        # How bad is the reconstruction?
        loss = loss_fn(output, images)

        # Backward pass: update the weights to improve
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    avg_loss = total_loss / len(loader)
    print(f"  Epoch {epoch+1}/{NUM_EPOCHS}  —  Avg Loss: {avg_loss:.4f}")

print("Done training!\n")


# ── 4. Visualize: Original vs. Reconstructed ──────────────────────────────
#   Let's see how well the autoencoder learned to compress and rebuild.
model.eval()  # switch to evaluation mode

# Grab a few test images
test_images, _ = next(iter(loader))
test_flat = test_images.view(-1, 784).to(device)

with torch.no_grad():  # no need to compute gradients for display
    reconstructed = model(test_flat)

# Reshape back to 28×28 for display
originals = test_flat.cpu().view(-1, 28, 28)
outputs   = reconstructed.cpu().view(-1, 28, 28)

# Plot 8 examples side by side
fig, axes = plt.subplots(2, 8, figsize=(16, 4))
for i in range(8):
    axes[0, i].imshow(originals[i], cmap='gray')
    axes[0, i].axis('off')
    if i == 0:
        axes[0, i].set_title('Original', fontsize=11)

    axes[1, i].imshow(outputs[i], cmap='gray')
    axes[1, i].axis('off')
    if i == 0:
        axes[1, i].set_title('Reconstructed', fontsize=11)

plt.suptitle('Autoencoder: 784 pixels -> 16 numbers -> 784 pixels', fontsize=13)
plt.tight_layout()
plt.savefig('02_autoencoder_results.png', dpi=100)
plt.show()
print("✅ Saved plot as 02_autoencoder_results.png")


# ── 5. Bonus: Generate new digits by sampling the latent space ─────────────
#   This is a ROUGH generation — plain autoencoders aren't great generators
#   (VAEs fix this), but it shows the idea of sampling from latent codes.
print("\nGenerating new digits from random latent codes...")
with torch.no_grad():
    random_codes = torch.randn(8, 16).to(device)  # 8 random 16-number codes
    generated = model.decoder(random_codes).cpu().view(-1, 28, 28)

fig, axes = plt.subplots(1, 8, figsize=(16, 2))
for i in range(8):
    axes[i].imshow(generated[i], cmap='gray')
    axes[i].axis('off')
plt.suptitle('Generated from random latent codes (rough — VAEs do this better!)', fontsize=12)
plt.tight_layout()
plt.savefig('02_autoencoder_generated.png', dpi=100)
plt.show()
print("✅ Saved plot as 02_autoencoder_generated.png")

print("""
SUMMARY
-------
- The autoencoder compresses 784 pixels into just 16 numbers (the "latent code").
- It then reconstructs the image from those 16 numbers.
- The bottleneck FORCES the model to learn what's important about each digit.
- This is the foundation for VAEs, which add randomness to the latent codes
  to make the latent space smooth and better for generation.
""")
