import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import gc
import tensorflow as tf
from tensorflow.keras.models import load_model, Sequential
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.model_selection import StratifiedKFold

# 1. Thiết lập đường dẫn cơ bản

DATA_DIR = '/kaggle/input/datasets/qucvitn/asl-agument/ASL_MegaDataset'
LOAD_MODEL_PATH = '/kaggle/input/models/qucvitn/efficientnetv2b0-v1/keras/default/1/best_efficientnetv2b0_asl.keras'

BATCH_SIZE = 32
IMG_SIZE = (224, 224)
K_FOLDS = 5
EPOCHS = 10

# 2. Quét dữ liệu và chuẩn bị K-Folds

print("Đang quét và gộp dữ liệu từ Train, Val, Test...")
filepaths = []
labels = []

for split_folder in ['Train', 'Validation', 'Test']:
    split_path = os.path.join(DATA_DIR, split_folder)
    if os.path.exists(split_path):
        for class_name in os.listdir(split_path):
            class_path = os.path.join(split_path, class_name)
            if os.path.isdir(class_path):
                for img_file in os.listdir(class_path):
                    filepaths.append(os.path.join(class_path, img_file))
                    labels.append(class_name)

df = pd.DataFrame({'filepath': filepaths, 'label': labels})

# Mã hóa nhãn
class_names = sorted(df['label'].unique())
NUM_CLASSES = len(class_names)
class_indices = {name: index for index, name in enumerate(class_names)}
df['label_int'] = df['label'].map(class_indices)

print(f"Tổng số ảnh thu thập được: {len(df)}")
print(f"Số lượng lớp ({NUM_CLASSES}): {class_names}")



# 3. Xử lý dữu liệu bằng TF.DATA

def process_path(filepath, label):
    img = tf.io.read_file(filepath)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, IMG_SIZE)
    return img, label


def create_dataset(dataframe, shuffle=True):
    ds = tf.data.Dataset.from_tensor_slices((dataframe['filepath'].values, dataframe['label_int'].values))
    ds = ds.map(process_path, num_parallel_calls=tf.data.AUTOTUNE)
    if shuffle:
        ds = ds.shuffle(buffer_size=1000)
    ds = ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
    return ds


# 4. Tiến hành test bằng phương pháp K-FOLD

skf = StratifiedKFold(n_splits=K_FOLDS, shuffle=True, random_state=42)

fold_no = 1
acc_per_fold = []
loss_per_fold = []

print("\n" + "=" * 50)
print(f" BẮT ĐẦU K-FOLD = {K_FOLDS} VỚI MODEL ĐÃ LƯU TRƯỚC ĐÓ")
print("=" * 50)

# Thiết lập reset trọng số trước khi đưa vào K-fold
if os.path.exists(LOAD_MODEL_PATH):
    print(f"Đang nạp mô hình gốc từ: {LOAD_MODEL_PATH}...")
    model = load_model(LOAD_MODEL_PATH)

    print("Lưu trọng số weight...")
    initial_weights = model.get_weights()
else:
    raise FileNotFoundError(f"LỖI: Không tìm thấy file model tại {LOAD_MODEL_PATH}. Vui lòng kiểm tra lại đường dẫn!")

# Tiến hành test K-Fold
for train_index, test_index in skf.split(df['filepath'], df['label_int']):
    print(f"\n--- ĐANG XỬ LÝ FOLD {fold_no} / {K_FOLDS} ---")

    train_df = df.iloc[train_index]
    test_df = df.iloc[test_index]

    train_ds = create_dataset(train_df, shuffle=True)
    test_ds = create_dataset(test_df, shuffle=False)

    print("Khôi phục trọng số cho lần lặp mới...")
    model.set_weights(initial_weights)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    early_stop = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True, verbose=1)

    print(f"Bắt đầu huấn luyện cho Fold {fold_no}...")
    history = model.fit(
        train_ds,
        validation_data=test_ds,
        epochs=EPOCHS,
        callbacks=[early_stop],
        verbose=1
    )

    scores = model.evaluate(test_ds, verbose=0)
    print(f" KẾT QUẢ FOLD {fold_no}: Loss: {scores[0]:.4f} - Accuracy: {scores[1] * 100:.2f}%")

    # Lưu kết quả
    acc_per_fold.append(scores[1] * 100)
    loss_per_fold.append(scores[0])

    fold_no += 1
    fold_no += 1

    del train_ds, test_ds
    gc.collect()


# 5. Tổng kết và vẽ biểu đồ

print("\n" + "*" * 50)
print(f" BẢNG TỔNG KẾT SAU {K_FOLDS} FOLDS (EFFICIENTNETV2B0)")
print("*" * 50)
for i in range(len(acc_per_fold)):
    print(f"Fold {i + 1} | Accuracy: {acc_per_fold[i]:>6.2f}% | Loss: {loss_per_fold[i]:.4f}")

print("-" * 50)
mean_acc = np.mean(acc_per_fold)
std_acc = np.std(acc_per_fold)
print(f"ĐỘ CHÍNH XÁC TRUNG BÌNH: {mean_acc:.2f}% (+/- {std_acc:.2f}%)")
print(f"ĐỘ LỖI TRUNG BÌNH:       {np.mean(loss_per_fold):.4f}")
print("*" * 50)

# Vẽ biểu đồ
plt.figure(figsize=(8, 5))
plt.plot(range(1, K_FOLDS + 1), acc_per_fold, marker='o', linestyle='-', color='b')
plt.title('Độ chính xác của EfficientNetV2B0 qua từng Fold')
plt.xlabel('Fold')
plt.ylabel('Accuracy (%)')
plt.xticks(range(1, K_FOLDS + 1))
plt.grid(True)
plt.savefig('/kaggle/working/KFold_EfficientNetV2B0_Result.png')
plt.show()