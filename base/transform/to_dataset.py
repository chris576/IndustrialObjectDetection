def to_tensorflow_dataset(images, labels, batch_size: int = 32):
    """
    Converts images and labels to a TensorFlow dataset.

    :param batch_size:
    :param images: A numpy array of shape (num_samples, height, width, channels).
    :param labels: A numpy array of shape (num_samples,) or (num_samples, num_classes).
    :return: A TensorFlow dataset.
    """
    import numpy as np
    import tensorflow as tf
    # Ensure images are in float32 format
    images = images.astype(np.float32) / 255.0

    # Create a TensorFlow dataset from the images and labels
    dataset = tf.data.Dataset.from_tensor_slices((images, labels))

    # Shuffle and batch the dataset
    dataset = dataset.shuffle(buffer_size=len(images)).batch(batch_size).prefetch(tf.data.AUTOTUNE)

    return dataset