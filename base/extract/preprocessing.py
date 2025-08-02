

def resize_and_pad(img, target_size=320):
    import cv2

    # Seitenverhältnis beibehalten, maximale Größe berechnen
    w, h = img.size
    scale = min(target_size / w, target_size / h)
    new_w, new_h = int(w * scale), int(h * scale)
    img_resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

    # Padding berechnen
    pad_w = target_size - new_w
    pad_h = target_size - new_h
    padding = (pad_w // 2, pad_h // 2, pad_w - pad_w // 2, pad_h - pad_h // 2)
    img_padded = cv2.copyMakeBorder(img_resized,
                                    padding[1], padding[3], padding[0], padding[2],
                                    borderType=cv2.BORDER_CONSTANT, value=0)
    return img_padded


def preprocess_images(img_queue, processed_queue, selection_done, preprocessing_done) -> None:
    """
    Normalizes the images, so that they can be used for training.
    :param preprocessing_done:
    :param selection_done:
    :param img_queue:
    :param processed_queue:
    :return:
    """
    import numpy as np
    import queue
    while not selection_done.is_set():
        try:
            img_data, label = img_queue.get(timeout=1)
            print(f"Preprocessing image with label: {label}")
            img_processed = resize_and_pad(img_data)
            arr = np.array(img_processed).astype(np.float32) / 255.0
            processed_queue.put((arr, label))
            img_queue.task_done()
            print(f"Preprocessing image with label finished: {label}, shape: {arr.shape}")
        except queue.Empty:
            break
    preprocessing_done.set()