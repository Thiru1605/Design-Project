import os
import cv2
import numpy as np
import pandas as pd
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

def load_data():
    df = pd.read_csv("HAM10000_metadata.csv")
    malignant = ['mel','bcc','akiec']
    df['label'] = df['dx'].apply(lambda x: 1 if x in malignant else 0)

    def get_path(image_id):
        p1 = f"HAM10000_images_part_1/{image_id}.jpg"
        p2 = f"HAM10000_images_part_2/{image_id}.jpg"
        return p1 if os.path.exists(p1) else p2

    df['image_path'] = df['image_id'].apply(get_path)
    return df[df['image_path'].apply(os.path.exists)]


def preprocess_image(path):
    img = cv2.imread(path)
    img = cv2.resize(img, (224,224))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img, gray


def extract_features(img, gray):
    features = []

    glcm = graycomatrix(gray,[1],[0],256,True,True)
    features += [
        graycoprops(glcm,'contrast')[0,0],
        graycoprops(glcm,'correlation')[0,0],
        graycoprops(glcm,'energy')[0,0],
        graycoprops(glcm,'homogeneity')[0,0]
    ]

    lbp = local_binary_pattern(gray,8,1,'uniform')
    hist,_ = np.histogram(lbp,bins=np.arange(0,11),density=True)
    features += hist.tolist()

    return features
