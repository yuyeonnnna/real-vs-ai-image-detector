import tensorflow as tf

test_ds = tf.keras.utils.image_dataset_from_directory(
    "dataset/test",
    image_size=(224, 224),
    batch_size=16,
    label_mode="binary",
    shuffle=False
)

print("Class names:", test_ds.class_names)

all_labels = []

for images, labels in test_ds:
    all_labels.extend(labels.numpy())

print("Labels found:")
print(all_labels)