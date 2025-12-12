import subprocess
import sys


def install(pkg):
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])


print("installing")
install(
    "git+https://github.com/huggingface/transformers.git"
)  # This gets the latest SAM3 transformers from Hugging Face

pkgs = [
    "accelerate",
    "gradio",
    "numpy",
    "pillow",
    "torch",
    "torchvision",
    "imageio[ffmpeg]",
]

for p in pkgs:
    install(p)

import numpy as np
import torch
from PIL import Image, ImageFilter
from transformers import Sam3Model, Sam3Processor


class Sam3PrivacyEngine:
    """
    Docstring for Sam3PrivacyEngine
    init() - Initializer selects best device and loads the Sam3Processor and weights array for the model, model is loaded to proper device (preferably CUDA - GPU if present)

    predict_masks() - Builds masks from PIL image and prompt, feeds inputs (images and text prompts) to model with torch.no_grad() and processes the results
    """

    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = None
        self.processor = None
        print(f"Initializing SAM3 on {self.device}")
        try:
            self.model = Sam3Model.from_pretrained(
                r"C:\Users\william.taylor1\Documents\Personal Projects\SAM3 Tutorials\sam3",
                local_files_only=True,
            ).to(self.device)
            self.processor = Sam3Processor.from_pretrained(
                r"C:\Users\william.taylor1\Documents\Personal Projects\SAM3 Tutorials\sam3",
                local_files_only=True,
            )
            print("SAM3 Loaded Successfully!")
        except Exception as e:
            print(f"Error loading SAM3: {e}")

    def predict_masks(self, image_pil, text_prompt, threshold=0.4):
        if self.model is None:
            return []
        inputs = self.processor(
            images=image_pil, text=text_prompt, return_tensors="pt"
        ).to(self.device)
        with torch.no_grad():
            outputs = self.model(**inputs)
        results = self.processor.post_process_instance_segmentation(
            outputs,
            threshold=threshold,
            mask_threshold=0.5,
            target_sizes=inputs["original_sizes"].tolist(),
        )[0]
        masks = []
        if "masks" in results:
            for i, mask_tensor in enumerate(results["masks"]):
                mask_np = (mask_tensor.cpu().numpy() * 255).astype(np.uint8)
                mask_pil = Image.fromarray(mask_np)
                masks.append(mask_pil)
        return masks


engine = Sam3PrivacyEngine()

Sam3Model.from_pretrained("facebook/sam3")


def apply_blur_pure(image_pil, masks, blur_strength):
    """
    Docstring for apply_blur_pure

    Apply blue to segmented parts of input image based on text prompts, creates gaussian blur across entire image
    segmented areas are made into white pixels (255, 0 , 0) in original image and gaussian blur is pasted over top
    blur will only appear where white hs been input to image

    :param image_pil: input PIL image
    :param masks: masks or image segments pulled by SAM3 model
    :param blur_strength: setting to blur
    """
    if not masks:
        return image_pil
    radius = blur_strength
    blurred_image = image_pil.filter(ImageFilter.GaussianBlur(radius=radius))
    composite_mask = Image.new("L", image_pil.size, 0)
    for mask in masks:
        composite_mask.paste(255, (0, 0), mask=mask)
    final_image = image_pil.copy()
    final_image.paste(blurred_image, (0, 0), mask=composite_mask)
    return final_image


def process_image(input_img, text_prompt, blur_strength, confidence):
    if input_img is None:
        return None, None
    if isinstance(input_img, np.ndarray):
        image_pil = Image.fromarray(input_img).convert("RGB")
    else:
        image_pil = input_img.convert("RBG")
    masks = engine.predict_masks(image_pil, text_prompt, confidence)
    result_pil = apply_blur_pure(image_pil, masks, blur_strength)
    output_path = "privacy_image.png"
    result_pil.save(output_path)
    return np.array(result_pil), output_path


# run the script without UI
img = np.array(
    Image.open(
        r"C:\Users\william.taylor1\Documents\Personal Projects\SAM3 Tutorials\pexels-justin-shaifer-501272-1222271.jpg"
    )
)
img_out, path = process_image(img, "faces", 30, 0.4)
