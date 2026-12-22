import tensorflow as tf

# =========================
# PATHS
# =========================
train_path = "dataset/train"
test_path = "dataset/test"

IMG_SIZE = (224, 224)
BATCH_SIZE = 16
SEED = 123

# =========================
# LOAD TRAIN DATA
# =========================
train_ds = tf.keras.utils.image_dataset_from_directory(
    train_path,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    validation_split=0.2,
    subset="training",
    seed=SEED
)

# =========================
# LOAD VALIDATION DATA
# =========================
val_ds = tf.keras.utils.image_dataset_from_directory(
    train_path,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    validation_split=0.2,
    subset="validation",
    seed=SEED
)

# =========================
# LOAD TEST DATA
# =========================
test_ds = tf.keras.utils.image_dataset_from_directory(
    test_path,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    shuffle=False
)

# =========================
# DATA AUGMENTATION (TRAIN ONLY)
# =========================
data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.1),
    tf.keras.layers.RandomZoom(0.1),
    tf.keras.layers.RandomContrast(0.1),
])

# =========================
# NORMALIZATION
# =========================
normalization_layer = tf.keras.layers.Rescaling(1./255)

# =========================
# APPLY AUGMENTATION + NORMALIZATION
# =========================
def process_train(image, label):
    image = data_augmentation(image, training=True)
    image = normalization_layer(image)
    return image, label

def process_val_test(image, label):
    image = normalization_layer(image)
    return image, label

train_ds = train_ds.map(process_train)
val_ds = val_ds.map(process_val_test)
test_ds = test_ds.map(process_val_test)

# =========================
# PERFORMANCE OPTIMIZATION
# =========================
AUTOTUNE = tf.data.AUTOTUNE

train_ds = (
    train_ds
    .shuffle(1000)
    .cache()
    .prefetch(buffer_size=AUTOTUNE)
)

val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)
test_ds = test_ds.cache().prefetch(buffer_size=AUTOTUNE)

# =========================
# FINAL CHECK
# =========================
print("Dataset loaded successfully ✔")
print("Train batches:", len(train_ds))
print("Val batches:", len(val_ds))
print("Test batches:", len(test_ds))