"""
=============================================================================
EXAMPLE 1 — Generative vs. Discriminative Models
=============================================================================
Lecture reference: Chapter 2 (Generative vs. Discriminative)

KEY IDEA:
  - A DISCRIMINATIVE model learns to CLASSIFY: "Is this a cat or a dog?"
  - A GENERATIVE model learns to CREATE: "Generate a new cat image."

In this example we keep things super simple:
  - We create tiny fake "data" (just 2D points) for two classes.
  - We train a discriminative model (Logistic Regression) that draws a
    boundary between the classes.
  - We train a generative model (Gaussian) that learns the *shape* of each
    class so it can produce brand-new points that look like the originals.

No GPU, no deep learning — just plain scikit-learn and numpy.
=============================================================================
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression

# ── 1. Create some fake 2D data ────────────────────────────────────────────
#   Class A: points clustered around (2, 2)
#   Class B: points clustered around (6, 6)
np.random.seed(42)
class_a = np.random.randn(100, 2) + [2, 2]   # 100 points near (2,2)
class_b = np.random.randn(100, 2) + [6, 6]   # 100 points near (6,6)

# Combine into one dataset with labels (0 = class A, 1 = class B)
X = np.vstack([class_a, class_b])          # shape: (200, 2)
y = np.array([0]*100 + [1]*100)            # labels

# ── 2. DISCRIMINATIVE approach: Logistic Regression ─────────────────────────
#   This model learns a DECISION BOUNDARY — a line that separates A from B.
#   It can classify new points, but it CANNOT generate new data.
model = LogisticRegression()
model.fit(X, y)

# Classify a brand-new point
test_point = np.array([[4, 4]])
prediction = model.predict(test_point)[0]
print(f"Discriminative model says point (4,4) belongs to class: {prediction}")
print("  -> It can CLASSIFY, but it cannot CREATE new data points.\n")

# ── 3. GENERATIVE approach: Learn the distribution of each class ────────────
#   We compute the mean and standard deviation of each class.
#   Then we can SAMPLE (= generate) new points that look like real ones.
mean_a = class_a.mean(axis=0)   # average position of class A
std_a  = class_a.std(axis=0)    # spread of class A
mean_b = class_b.mean(axis=0)
std_b  = class_b.std(axis=0)

# Generate 10 brand-new points for each class
new_a = np.random.randn(10, 2) * std_a + mean_a
new_b = np.random.randn(10, 2) * std_b + mean_b

print("Generative model created NEW class-A points:")
for p in new_a[:3]:
    print(f"  ({p[0]:.2f}, {p[1]:.2f})")
print("  ... and so on.")
print("  -> It can CREATE new data that looks like the originals!\n")

# ── 4. Visualize ────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Left plot: Discriminative — shows the decision boundary
ax = axes[0]
ax.scatter(class_a[:,0], class_a[:,1], c='steelblue', alpha=0.5, label='Class A')
ax.scatter(class_b[:,0], class_b[:,1], c='coral',      alpha=0.5, label='Class B')
# Draw the decision boundary
xx = np.linspace(-1, 9, 200)
# The boundary line is where model.decision_function == 0
w = model.coef_[0]
b = model.intercept_[0]
boundary_y = -(w[0] * xx + b) / w[1]
ax.plot(xx, boundary_y, 'k--', linewidth=2, label='Decision boundary')
ax.set_title('DISCRIMINATIVE\n(learns a boundary, cannot generate)', fontsize=12)
ax.legend()
ax.set_xlim(-1, 9)
ax.set_ylim(-1, 9)

# Right plot: Generative — shows generated samples
ax = axes[1]
ax.scatter(class_a[:,0], class_a[:,1], c='steelblue', alpha=0.3, label='Real A')
ax.scatter(class_b[:,0], class_b[:,1], c='coral',      alpha=0.3, label='Real B')
ax.scatter(new_a[:,0], new_a[:,1], c='blue', s=100, marker='*', label='Generated A')
ax.scatter(new_b[:,0], new_b[:,1], c='red',  s=100, marker='*', label='Generated B')
ax.set_title('GENERATIVE\n(learns the shape, CAN generate new data)', fontsize=12)
ax.legend()
ax.set_xlim(-1, 9)
ax.set_ylim(-1, 9)

plt.tight_layout()
plt.savefig('01_gen_vs_disc.png', dpi=100)
plt.show()

print("✅ Saved plot as 01_gen_vs_disc.png")
print("""
SUMMARY
-------
Discriminative: Learns boundaries -> classifies (Logistic Regression, SVM, ResNet)
Generative:     Learns distributions -> creates new data (VAE, GAN, GPT, Diffusion)
""")
