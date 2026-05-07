import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os
import gc
import tensorflow as tf
from tensorflow.keras.applications import ResNet50V2
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, RandomRotation, \
    RandomZoom, RandomTranslation, BatchNormalization, Rescaling
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from sklearn.metrics import classification_report, confusion_matrix

tf.keras.backend.clear_session()
gc.collect()

# 1. Thiết lập đường dẫn cơ bản

DATA_DIR = '/kaggle/input/datasets/qucvitn/asl-agument/ASL_MegaDataset'
TRAIN_DIR = os.path.join(DATA_DIR, 'Train')
VAL_DIR = os.path.join(DATA_DIR, 'Validation')
TEST_DIR = os.path.join(DATA_DIR, 'Test')

CHECKPOINT_PATH = '/kaggle/working/best_resnet50v2_asl.keras'
FINAL_MODEL_PATH = '/kaggle/working/Final_ResNet50V2_ASL.keras'

# Cấu hình siêu tham số
BATCH_SIZE = 32
IMG_SIZE = (224, 224)
EPOCHS = 30

# 2. Thiết lập dữ liệu train và trích tên lớp

print("Đang nạp dữ liệu từ thư mục...")
train_ds = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR, image_size=IMG_SIZE, batch_size=BATCH_SIZE, label_mode='int'
)
val_ds = tf.keras.utils.image_dataset_from_directory(
    VAL_DIR, image_size=IMG_SIZE, batch_size=BATCH_SIZE, label_mode='int'
)
test_ds = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR, image_size=IMG_SIZE, batch_size=BATCH_SIZE, label_mode='int', shuffle=False
)

class_names = train_ds.class_names
NUM_CLASSES = len(class_names)
print(f"Phát hiện {NUM_CLASSES} lớp cử chỉ.")

AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.prefetch(buffer_size=AUTOTUNE)
test_ds = test_ds.prefetch(buffer_size=AUTOTUNE)

# 3. Tăng cường Data

data_augmentation = Sequential([
    RandomRotation(0.1),
    RandomZoom(0.1),
    RandomTranslation(0.1, 0.1)
])

# 4. Cấu hình mô hình MobileNetV2

print("\n Bắt đầu xây dựng ResNet50V2 mới kèm Fine-Tuning...")

base_model = ResNet50V2(input_shape=IMG_SIZE + (3,), include_top=False, weights='imagenet')

base_model.trainable = True
for layer in base_model.layers[:-40]:
    layer.trainable = False

model = Sequential([
    data_augmentation,
    Rescaling(1. / 127.5, offset=-1),
    base_model,
    GlobalAveragePooling2D(),
    BatchNormalization(),
    Dense(256, activation='relu'),
    Dropout(0.4),
    Dense(NUM_CLASSES, activation='softmax')
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# 5. Thiết lập giảm learning rate tự động và dừng sớm. Lưu checkpoint.

reduce_lr = ReduceLROnPlateau(monitor='val_accuracy', factor=0.5, patience=2, min_lr=1e-6, verbose=1)
early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True, verbose=1)
checkpoint = ModelCheckpoint(CHECKPOINT_PATH, monitor='val_accuracy', save_best_only=True, verbose=1)

# 6. Huấn luyện mô hình

print("\nBắt đầu huấn luyện mô hình...")
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=[early_stop, checkpoint, reduce_lr]
)

model.save(FINAL_MODEL_PATH)
print(f" Đã lưu toàn bộ mô hình tại: {FINAL_MODEL_PATH}")

# 7. Đánh giá, Vẽ đồ thị Accuracy và Loss, Ma trận nhầm lẫn.

metrics = pd.DataFrame(history.history)

plt.figure(figsize=(15, 5))

# Đồ thị Loss
plt.subplot(1, 2, 1)
plt.plot(metrics['loss'], label='Train Loss', color='blue', marker='o')
plt.plot(metrics['val_loss'], label='Validation Loss', color='red', marker='o')
plt.title('Đồ thị Loss (Độ lỗi) - ResNet50V2')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)

# Đồ thị Accuracy
plt.subplot(1, 2, 2)
plt.plot(metrics['accuracy'], label='Train Accuracy', color='blue', marker='o')
plt.plot(metrics['val_accuracy'], label='Validation Accuracy', color='red', marker='o')
plt.title('Đồ thị Accuracy (Độ chính xác) - ResNet50V2')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()

test_loss, test_acc = model.evaluate(test_ds)
print(f" Độ chính xác thực tế trên tập Test: {test_acc * 100:.2f}%\n")

y_true = np.concatenate([y for x, y in test_ds], axis=0)

print("Đang chạy dự đoán để lập ma trận...")
predictions = model.predict(test_ds)
y_pred = np.argmax(predictions, axis=1)

print("\n BÁO CÁO PHÂN LOẠI:")
print(classification_report(y_true, y_pred, target_names=class_names))

# Vẽ Ma trận nhầm lẫn
plt.figure(figsize=(16, 12))
sns.heatmap(
    confusion_matrix(y_true, y_pred),
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=class_names,
    yticklabels=class_names
)
plt.title('Ma trận nhầm lẫn - ResNet50V2', fontsize=16)
plt.ylabel('Thực tế (True Label)')
plt.xlabel('Dự đoán (Predicted Label)')
plt.show()