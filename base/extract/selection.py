from pycocotools.coco import COCO
from tqdm import tqdm


import numpy as np
import requests

from io import BytesIO
from PIL import Image

def get_from_coco(img_queue, task_done) -> (np.array, np.array):
    """
    This function is a placeholder for extracting data from the COCO dataset.
    It currently does not implement any functionality.
    """
    coco = COCO('../annotations/instances_train2017.json')
    labels = ['person', 'cake', 'fork', 'knife', 'cat']
    for label in labels:
        cat_ids = coco.getCatIds(catNms=[label])
        img_ids = coco.getImgIds(catIds=cat_ids)
        coco_imgs = coco.loadImgs(img_ids)
        for img_info in tqdm(coco_imgs, desc=f"Lade {label} Bilder"):
            response = requests.get(img_info["coco_url"], timeout=10)
            if response.status_code == 200:
                img_data = Image.open(BytesIO(response.content))
                print(f"Image {label} loaded: {img_info['file_name']}")
                img_queue.put((img_data, label))
    task_done.set()
    print("COCO data extraction completed.")
