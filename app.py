import os
import cv2
import torch
import numpy as np
from PIL import Image
from flask import Flask, request, jsonify
from flask_cors import CORS
import io
import base64
# Only imports for Image Generation
from diffusers import StableDiffusionControlNetPipeline, ControlNetModel, UniPCMultistepScheduler

app = Flask(__name__)
# Allow uploads up to 16MB
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024
CORS(app)

# --- CONFIGURATION ---
CONTROLNET_ID = "lllyasviel/sd-controlnet-canny"
MODEL_ID = "runwayml/stable-diffusion-v1-5"
LORA_WEIGHTS_NAME = "room_style.safetensors"

print("Loading Redesign Models (CPU Mode)... this will take a minute...")

# FORCE CPU SETTINGS to prevent crashes
device = "cpu"
dtype = torch.float32

try:
    # 1. Load ControlNet
    controlnet = ControlNetModel.from_pretrained(
        CONTROLNET_ID,
        torch_dtype=dtype
    )

    # 2. Load Main Pipeline
    pipe = StableDiffusionControlNetPipeline.from_pretrained(
        MODEL_ID,
        controlnet=controlnet,
        safety_checker=None, # Disable to save RAM
        torch_dtype=dtype
    )

    # 3. Load Custom Style (LoRA)
    if os.path.exists(LORA_WEIGHTS_NAME):
        print(f"Loading custom style from {LORA_WEIGHTS_NAME}...")
        try:
            pipe.load_lora_weights(".", weight_name=LORA_WEIGHTS_NAME)
            print("Custom LoRA loaded successfully!")
        except Exception as e:
            print(f"LoRA Load Failed: {e}")
    else:
        print("No custom LoRA found, using base model.")

    # 4. Optimize for Speed
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
    print("Redesign Model Loaded Successfully")

except Exception as e:
    print(f"Critical Error loading models: {e}")
    pipe = None

def image_to_base64(image):
    buffered = io.BytesIO()
    image.save(buffered, format="PNG")
    return base64.b64encode(buffered.getvalue()).decode('utf-8')

@app.route('/', methods=['GET'])
def health_check():
    return jsonify({'status': 'healthy', 'service': 'redesign-only', 'device': device}), 200

@app.route('/api/redesign-room', methods=['POST'])
def redesign_room():
    if pipe is None:
        return jsonify({"error": "Model failed to load on server start"}), 500

    if 'image' not in request.files:
        return jsonify({"error": "No image provided"}), 400

    user_prompt = request.form.get('prompt', 'modern interior')
    full_prompt = f"{user_prompt}, best quality, photorealistic, 8k, interior design"

    file = request.files['image']

    try:
        # 1. Process Input Image
        input_image = Image.open(file.stream).convert("RGB")

        # CRITICAL: Resize to 512x512
        # Generating anything larger on a free CPU will likely crash RAM (OOM).
        input_image = input_image.resize((512, 512))

        # 2. Create Edge Map
        image_np = np.array(input_image)
        image_np = cv2.Canny(image_np, 100, 200)
        image_np = image_np[:, :, None]
        image_np = np.concatenate([image_np, image_np, image_np], axis=2)
        canny_image = Image.fromarray(image_np)

        # 3. Generate
        print("Generating image on CPU... (Expect 2-5 minutes wait)")
        output = pipe(
            full_prompt,
            image=canny_image,
            negative_prompt="low quality, bad quality, sketches, blurry, distorted, people, text",
            # 15 steps is the lowest "good" quality setting.
            num_inference_steps=15,
            guidance_scale=7.0,
        ).images[0]

        return jsonify({
            "generated_image": f"data:image/png;base64,{image_to_base64(output)}"
        })

    except Exception as e:
        print(f"Error: {e}")
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=7860)