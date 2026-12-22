from PIL import Image
import os

folder = "dataset/train/ai"

for file in os.listdir(folder):
    if file.lower().endswith(".jfif"):
        path = os.path.join(folder, file)

        try:
            img = Image.open(path).convert("RGB")

            new_path = path.replace(".jfif", ".jpg")
            img.save(new_path, "JPEG")

            os.remove(path)
            print(f"Converted: {file}")

        except Exception as e:
            print(f"Failed: {file} → {e}")

print("Done")