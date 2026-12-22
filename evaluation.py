import tensorflow as tf
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# =========================
# LOAD MODEL
# =========================
model = tf.keras.models.load_model("ai_vs_real_model.keras")

# =========================
# LOAD TEST DATA
# =========================
from datapreprocessing import test_ds

# =========================
# EVALUATE MODEL
# =========================
loss, accuracy = model.evaluate(test_ds)

print(f"\nTest Accuracy: {accuracy:.4f}")
print(f"Test Loss: {loss:.4f}")

# =========================
# COLLECT PREDICTIONS
# =========================
y_true = []
y_pred = []

for images, labels in test_ds:
    predictions = model.predict(images, verbose=0)
    predictions = (predictions > 0.5).astype(int)
    y_true.extend(labels.numpy())
    y_pred.extend(predictions)

# =========================
# CONVERT TO NUMPY
# =========================
y_true = np.array(y_true).flatten()
y_pred = np.array(y_pred).flatten()

print("\nUnique y_true:", np.unique(y_true))
print("Unique y_pred:", np.unique(y_pred))

# =========================
# CLASSIFICATION REPORT
# =========================
print("\nClassification Report:\n")

print(
    classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["Real", "AI"],
        zero_division=0
    )
)

# =========================
# CONFUSION MATRIX (TEXT)
# =========================
print("\nConfusion Matrix:\n")
print(confusion_matrix(y_true, y_pred))

# =========================
# CONFUSION MATRIX (HEATMAP)
# =========================
cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='YlOrRd',
            xticklabels=['Real', 'AI'],
            yticklabels=['Real', 'AI'])
plt.title('Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.tight_layout()
plt.show()