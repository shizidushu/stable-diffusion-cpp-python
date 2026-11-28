#!/usr/bin/env python3
"""Python equivalent of the sd-cli invocation for MiniMax-H3-Image.

    ./sd-cli \
      --diffusion-model .../minimax_h3_image_pruned-UD-Q4_K_XL.gguf \
      --llm          .../Sakura-MiniMax-H3-TextEncoder-Uncensored-Q4_K_M-14.05GiB.gguf \
      --vae          .../diffusion_pytorch_model.safetensors \
      -p "A misty mountain valley at sunrise ..." \
      --steps 6 --cfg-scale 1.0 --sampling-method euler --sigmas minimax-h3-image --rng cpu \
      --offload-to-cpu \
      -W 2048 -H 2048 --seed 42 \
      -o valley-sdcpp.png
"""

import stable_diffusion_cpp as sd

DIFFUSION_MODEL = (
    "/mnt/data/persistence/volumes/huggingface/hub/models--unsloth--MiniMax-H3-Image-GGUF"
    "/snapshots/0d25c7349e007529691bbc0f4426b579fce7de01/minimax_h3_image_pruned-UD-Q4_K_XL.gguf"
)
LLM = (
    "/mnt/data/persistence/volumes/huggingface/hub/models--webmp3--Sakura-MiniMax-H3-Uncensored-GGUF"
    "/snapshots/50c85ff58e248d933dd17bc2b13c6d5aca6190ae"
    "/Sakura-MiniMax-H3-TextEncoder-Uncensored-Q4_K_M-14.05GiB.gguf"
)
VAE = (
    "/mnt/data/persistence/volumes/huggingface/hub/models--MiniMaxAI--MiniMax-H3-Image"
    "/snapshots/8ced60068623def5b74b4d10558117cb61d6482d/vae/diffusion_pytorch_model.safetensors"
)

PROMPT = (
    "A misty mountain valley at sunrise with a wooden footbridge over a calm river, "
    "autumn trees in red, orange and gold on both banks, and soft golden light breaking "
    "through the mist. Detailed landscape photograph."
)
OUTPUT = "valley-sdcpp.png"


def main() -> None:
    # --rng cpu / --offload-to-cpu
    model = sd.StableDiffusion(
        diffusion_model_path=DIFFUSION_MODEL,
        llm_path=LLM,
        vae_path=VAE,
        rng_type="cpu",
        offload_params_to_cpu=True,
    )

    images = model.generate_image(
        prompt=PROMPT,
        width=2048,
        height=2048,
        sample_steps=6,
        cfg_scale=1.0,
        sample_method="euler",
        sigmas="minimax-h3-image",
        seed=42,
    )

    images[0].save(OUTPUT)
    print(f"saved {OUTPUT}")


if __name__ == "__main__":
    main()
