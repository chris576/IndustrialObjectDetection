from keras.src import layers
from keras.src.layers import Input
from keras.src.models import Model


def build_multitask_detector(input_shape=(320, 320, 3), num_classes=5):
    inputs = Input(shape=input_shape)
    # Shared convolutional base
    x = layers.Conv2D(32, 7, activation='relu', padding='same')(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(32, 5, activation='relu', padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(32, 3, activation='relu', padding='same')(x)

    x = layers.MaxPooling2D()(x)
    x = layers.BatchNormalization()(x)

    x = layers.Conv2D(64, 7, activation='relu', padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(64, 5, activation='relu', padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(64, 3, activation='relu', padding='same')(x)

    x = layers.MaxPooling2D()(x)
    x = layers.BatchNormalization()(x)

    x = layers.Conv2D(64, 7, activation='relu', padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(64, 5, activation='relu', padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(64, 3, activation='relu', padding='same')(x)

    x = layers.MaxPooling2D()(x)
    x = layers.BatchNormalization()(x)

    x = layers.Conv2D(128, 5, activation='relu', padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(128, 3, activation='relu', padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(128, 1, activation='relu', padding='same')(x)

    x = layers.BatchNormalization()(x)
    x = layers.GlobalAveragePooling2D()(x)

    # Branch 1: Classification
    cls_output = layers.Dense(128, activation='relu')(x)
    cls_output = layers.Dense(num_classes, activation='softmax', name="class_output")(cls_output)

    # Branch 2: Bounding Box Regression
    bbx_output = layers.Dense(128, activation='relu')(x)
    bbx_output = layers.Dense(128, activation='relu')(bbx_output)
    bbx_output = layers.Dense(4, activation='linear', name="bbox_output")(bbx_output)

    # Define model
    model = Model(inputs=inputs, outputs=[cls_output, bbx_output])
    return model


def predict_and_filter(model, image_batch, threshold=0.6):
    import numpy as np
    class_probs, bboxes = model.predict(image_batch)
    results = []

    for probs, bbox in zip(class_probs, bboxes):
        class_idx = np.argmax(probs)
        confidence = probs[class_idx]

        if confidence > threshold:
            results.append({
                "class_id": int(class_idx),
                "confidence": float(confidence),
                "bbox": bbox.tolist()  # [x, y, w, h] oder [x_min, y_min, x_max, y_max]
            })

    return results
