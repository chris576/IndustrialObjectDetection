def collect_from_queue(preprocessing_queue, preprocessing_done) -> tuple:
    """
    Collects a specified number of samples from a queue.

    :rtype: tuple
    :param preprocessing_done:
    :param preprocessing_queue:
s    :return: A tuple of numpy arrays (images, labels).
    """
    import numpy as np
    import queue
    images = []
    labels = []
    while not preprocessing_done.is_set():
        try:
            img_data, label = preprocessing_queue.get(timeout=1)
            images.append(img_data)
            labels.append(label)
            preprocessing_queue.task_done()
            print(f"Collected {len(images)} preprocessed images and labels from the queue.")
        except queue.Empty:
            break
    return np.array(images), np.array(labels)

def preprocess() -> tuple:
    """
    Starts the threads for image selection and preprocessing.
    """
    from extract import selection, preprocessing
    import queue
    import threading

    img_queue = queue.Queue()
    preprocessing_queue = queue.Queue()
    loading_done = threading.Event()
    preprocessing_done = threading.Event()
    print("Starting image selection and preprocessing threads...")
    selector = threading.Thread(target=selection.get_from_coco, args=(img_queue, loading_done,))
    preprocessor = threading.Thread(target=preprocessing.preprocess_images,
                                    args=(img_queue, preprocessing_queue, loading_done, preprocessing_done,))
    selector.start()
    preprocessor.start()
    data = collect_from_queue(preprocessing_queue, preprocessing_done)
    selector.join()
    preprocessor.join()
    print("Image selection and preprocessing completed.")
    return data

