import os

def load_data(folder):

    classes = sorted(os.listdir(folder))  # ✅ consistent order
    images, labels = [], []

    for i, cls in enumerate(classes):
        class_path = os.path.join(folder, cls)

        for img in os.listdir(class_path):
            if img.endswith(("jpg","png","jpeg")):
                images.append(os.path.join(class_path, img))
                labels.append(i)

    return images, labels, classes