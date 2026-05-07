import gradio as gr
import tensorflow as tf
import numpy as np
import cv2
import os

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# 1. Đường dẫn model và khai báo class name
MODEL_PATHS = {
    "MobileNetV2": "C:/Users/ADMIN/Downloads/KHMT01_2022602428_NguyenDaoQuocViet_DATN/Final_MobileNetV2_ASL.keras",
    "ResNet50V2": "C:/Users/ADMIN/Downloads/KHMT01_2022602428_NguyenDaoQuocViet_DATN/Final_ResNet50V2_ASL.keras",
    "EfficientNetV2B0": "C:/Users/ADMIN/Downloads/KHMT01_2022602428_NguyenDaoQuocViet_DATN/Final_EfficientNetV2B0_ASL.keras"
}

CLASS_NAMES = ['A', 'B', 'Blank', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L',
               'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z']
NUM_CLASSES = len(CLASS_NAMES)
IMG_SIZE = (224, 224)


# 2. Load mô hình bằng tensorflow
def load_model(name, path):
    if name == "MobileNetV2":
        base = tf.keras.applications.MobileNetV2(input_shape=IMG_SIZE + (3,), include_top=False, weights=None)
        model = tf.keras.Sequential([
            tf.keras.layers.Rescaling(1. / 127.5, offset=-1), base, tf.keras.layers.GlobalAveragePooling2D(),
            tf.keras.layers.BatchNormalization(), tf.keras.layers.Dense(256, activation='relu'),
            tf.keras.layers.Dropout(0.4), tf.keras.layers.Dense(NUM_CLASSES, activation='softmax')
        ])

    elif name == "ResNet50V2":
        base = tf.keras.applications.ResNet50V2(input_shape=IMG_SIZE + (3,), include_top=False, weights=None)
        model = tf.keras.Sequential([
            tf.keras.layers.Rescaling(1. / 127.5, offset=-1), base, tf.keras.layers.GlobalAveragePooling2D(),
            tf.keras.layers.BatchNormalization(), tf.keras.layers.Dense(256, activation='relu'),
            tf.keras.layers.Dropout(0.4), tf.keras.layers.Dense(NUM_CLASSES, activation='softmax')
        ])

    elif name == "EfficientNetV2B0":
        base = tf.keras.applications.EfficientNetV2B0(input_shape=IMG_SIZE + (3,), include_top=False, weights=None)
        model = tf.keras.Sequential([
            base, tf.keras.layers.GlobalAveragePooling2D(),
            tf.keras.layers.BatchNormalization(), tf.keras.layers.Dense(256, activation='relu'),
            tf.keras.layers.Dropout(0.4), tf.keras.layers.Dense(NUM_CLASSES, activation='softmax')
        ])
    else:
        return None

    model.build(input_shape=(None, 224, 224, 3))
    model.load_weights(path)
    return model


# 3. Thực hiện tải mô hình
loaded_models = {}
print("Đang load mô hình, vui lòng đợi...")
for name, path in MODEL_PATHS.items():
    if os.path.exists(path):
        try:
            loaded_models[name] = load_model(name, path)
            print(f"[+] Đã tải thành công: {name}")
        except Exception as e:
            print(f"[-] Lỗi khi nạp {name}: {e}")
    else:
        print(f"[-] Không tìm thấy file cho {name} tại {path}")


# 4. Xử lý ảnh và logic dự đoán
def preprocess_image(image):
    h, w, _ = image.shape
    min_dim = min(h, w)
    start_y = (h - min_dim) // 2
    start_x = (w - min_dim) // 2
    cropped_image = image[start_y:start_y + min_dim, start_x:start_x + min_dim]
    img_resized = cv2.resize(cropped_image, IMG_SIZE, interpolation=cv2.INTER_AREA)
    return img_resized


# Hàm xử lý cho Ảnh Tĩnh
def predict_static(image, model_choice):
    if image is None:
        return {}, "Vui lòng tải ảnh lên!"
    if model_choice not in loaded_models:
        return {"Lỗi: Mô hình chưa tải": 1.0}, "Lỗi: Mô hình chưa tải"
    try:
        img_resized = preprocess_image(image)
        img_array = np.expand_dims(img_resized, axis=0)
        predictions = loaded_models[model_choice](img_array, training=False).numpy()[0]
        max_idx = np.argmax(predictions)
        pred_class = CLASS_NAMES[max_idx]

        result_text = f"=> Dự đoán kí hiệu: {pred_class} <="
        result_dict = {CLASS_NAMES[i]: float(predictions[i]) for i in range(NUM_CLASSES)}
        return result_dict, result_text
    except Exception as e:
        return {f"Lỗi: {str(e)}": 1.0}, f"Lỗi: {str(e)}"


# Hàm xử lý cho Camera Real-time
def predict_stream(image, model_choice, state):
    if image is None:
        return state["text"], {}, state
    if model_choice not in loaded_models:
        return state["text"], {"Lỗi: Mô hình chưa tải": 1.0}, state

    try:
        img_resized = preprocess_image(image)
        img_array = np.expand_dims(img_resized, axis=0)
        predictions = loaded_models[model_choice](img_array, training=False).numpy()[0]
        max_idx = np.argmax(predictions)
        pred_class = CLASS_NAMES[max_idx]
        max_prob = float(predictions[max_idx])

        current_text = state["text"]
        last_char = state["last_char"]


        if max_prob > 0.90:
            if pred_class != "Blank":
                if pred_class != last_char:
                    current_text += pred_class + " "
                    last_char = pred_class
            else:
                last_char = ""

        new_state = {"text": current_text, "last_char": last_char}

        result_dict = {CLASS_NAMES[i]: float(predictions[i]) for i in range(NUM_CLASSES)}

        return current_text, result_dict, new_state

    except Exception as e:
        return state["text"], {f"Lỗi: {str(e)}": 1.0}, state


# Hàm xóa văn bản
def clear_text():
    return "", {"text": "", "last_char": ""}


# 5. Giao diện xây dựng bằng Gradio
with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        """
        <h1 style="text-align: center;">Hệ Thống Nhận Diện Cử Chỉ Tay ASL</h1>
        <p style="text-align: center;">Hỗ trợ MobileNetV2, ResNet50V2, EfficientNetV2B0</p>
        """
    )

    with gr.Row():
        model_selector = gr.Radio(
            choices=["MobileNetV2", "ResNet50V2", "EfficientNetV2B0"],
            value="MobileNetV2",
            label=" Chọn Mô Hình AI Đang Sử Dụng",
            interactive=True
        )

    with gr.Tabs():
        # TAB 1: NHẬN DIỆN ẢNH TĨNH
        with gr.TabItem("🖼️ Nhận diện Ảnh tĩnh / Chụp ảnh"):
            with gr.Row():
                with gr.Column():
                    static_input = gr.Image(sources=["upload", "webcam"], label="Tải ảnh lên hoặc chụp từ Webcam")
                    btn_predict = gr.Button("🔍 Tiến Hành Nhận Diện", variant="primary")

                with gr.Column():
                    text_output = gr.Textbox(label="Thông Báo Kết Quả", interactive=False, text_align="center")
                    static_output = gr.Label(num_top_classes=5, label="Chi Tiết Xác Suất Top 5")

            btn_predict.click(
                fn=predict_static,
                inputs=[static_input, model_selector],
                outputs=[static_output, text_output]
            )

        # TAB 2: NHẬN DIỆN VIDEO STREAMING
        with gr.TabItem("🎥 Nhận diện Video Camera trực tiếp"):
            # Biến lưu trạng thái chuỗi đã nhận diện
            stream_state = gr.State(value={"text": "", "last_char": ""})

            with gr.Row():
                with gr.Column(scale=2):
                    # Sử dụng streaming=True để camera xử lý liên tục
                    stream_input = gr.Image(sources=["webcam"], streaming=True, label="Camera trực tiếp")

                with gr.Column(scale=1):
                    recorded_text = gr.Textbox(
                        label="Văn bản đã ghi nhận (Độ tin cậy > 90%)",
                        interactive=False,
                        lines=5,
                        text_align="left"
                    )
                    stream_output = gr.Label(num_top_classes=3, label="Xác suất hiện tại")
                    btn_clear = gr.Button("🗑️ Xóa văn bản ghi nhận")

            # Bắt sự kiện mỗi khi luồng camera có frame mới
            stream_input.stream(
                fn=predict_stream,
                inputs=[stream_input, model_selector, stream_state],
                outputs=[recorded_text, stream_output, stream_state]
            )

            # Xóa văn bản
            btn_clear.click(
                fn=clear_text,
                inputs=[],
                outputs=[recorded_text, stream_state]
            )

# 6. Hàm main khởi chạy ứng dụng
if __name__ == "__main__":
    print("/nBấm link để khởi chạy giao diện: http://127.0.0.1:7860 ")
    demo.launch(debug=True)