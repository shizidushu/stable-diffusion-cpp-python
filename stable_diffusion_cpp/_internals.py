import os
import ctypes
from contextlib import ExitStack

import stable_diffusion_cpp.stable_diffusion_cpp as sd_cpp
from ._utils import suppress_stdout_stderr


def _prepend_backend_assignment(spec: str, assignment: str) -> str:
    """Mirror of the upstream CLI's backend assignment builder."""
    return assignment if not spec else f"{assignment},{spec}"

# ===========================================
# Stable Diffusion Model
# ===========================================


class _StableDiffusionModel:
    """Intermediate Python wrapper for a stable-diffusion.cpp stable_diffusion_model."""

    _free_sd_ctx = None
    # NOTE: this must be "saved" here to avoid exceptions when calling __del__

    def __init__(
        self,
        model_path: str,
        clip_l_path: str,
        clip_g_path: str,
        clip_vision_path: str,
        t5xxl_path: str,
        llm_path: str,
        llm_vision_path: str,
        diffusion_model_path: str,
        high_noise_diffusion_model_path: str,
        vae_path: str,
        taesd_path: str,
        control_net_path: str,
        embeddings: ctypes.Array[sd_cpp.sd_embedding_t],
        embedding_count: int,
        photo_maker_path: str,
        tensor_type_rules: str,
        n_threads: int,
        wtype: int,
        rng_type: int,
        sampler_rng_type: int,
        prediction: int,
        lora_apply_mode: int,
        enable_mmap: bool,
        flash_attn: bool,
        diffusion_flash_attn: bool,
        tae_preview_only: bool,
        diffusion_conv_direct: bool,
        vae_conv_direct: bool,
        force_sdxl_vae_conv_scale: bool,
        max_vram: str,
        backend: str = "",
        params_backend: str = "",
        offload_params_to_cpu: bool = False,
        keep_clip_on_cpu: bool = False,
        keep_control_net_on_cpu: bool = False,
        keep_vae_on_cpu: bool = False,
        split_mode: str = "",
        auto_fit: bool = False,
        rpc_servers: str = "",
        model_args: str = "",
        disable_segmented_compute: bool = False,
        batched_cfg: bool = False,
        linear_scale: float = 0.0,
        attn_scale: float = 0.0,
        tokenizer: str = "",
        sage_attn: bool = False,
        conditioning_cache_size: int = 0,
        flash_attn_mode: str = "",
        conv_direct_mode: str = "",
        disable_prefetch: bool = False,
        eager_load: bool = False,
        vae_format: int = sd_cpp.SDVaeFormat.SD_VAE_FORMAT_AUTO,
        verbose: bool = True,
    ):
        self._exit_stack = ExitStack()
        self.model = None

        # The per-module CPU flags became backend assignment specs upstream; this
        # mirrors the CLI's own translation so the Python flags keep their meaning.
        effective_backend = backend
        effective_params_backend = params_backend

        if keep_clip_on_cpu:
            effective_backend = _prepend_backend_assignment(effective_backend, "te=cpu")
        if keep_vae_on_cpu:
            effective_backend = _prepend_backend_assignment(effective_backend, "vae=cpu")
        if keep_control_net_on_cpu:
            effective_backend = _prepend_backend_assignment(effective_backend, "controlnet=cpu")
        if offload_params_to_cpu:
            effective_params_backend = _prepend_backend_assignment(effective_params_backend, "*=cpu")

        self.params = sd_cpp.sd_ctx_params_t(
            model_path=model_path.encode("utf-8"),
            clip_l_path=clip_l_path.encode("utf-8"),
            clip_g_path=clip_g_path.encode("utf-8"),
            clip_vision_path=clip_vision_path.encode("utf-8"),
            t5xxl_path=t5xxl_path.encode("utf-8"),
            llm_path=llm_path.encode("utf-8"),
            llm_vision_path=llm_vision_path.encode("utf-8"),
            diffusion_model_path=diffusion_model_path.encode("utf-8"),
            high_noise_diffusion_model_path=high_noise_diffusion_model_path.encode("utf-8"),
            vae_path=vae_path.encode("utf-8"),
            taesd_path=taesd_path.encode("utf-8"),
            control_net_path=control_net_path.encode("utf-8"),
            embeddings=embeddings,
            embedding_count=embedding_count,
            photo_maker_path=photo_maker_path.encode("utf-8"),
            tensor_type_rules=tensor_type_rules.encode("utf-8"),
            n_threads=n_threads,
            wtype=wtype,
            rng_type=rng_type,
            sampler_rng_type=sampler_rng_type,
            prediction=prediction,
            lora_apply_mode=lora_apply_mode,
            enable_mmap=enable_mmap,
            flash_attn=flash_attn,
            diffusion_flash_attn=diffusion_flash_attn,
            tae_preview_only=tae_preview_only,
            diffusion_conv_direct=diffusion_conv_direct,
            vae_conv_direct=vae_conv_direct,
            force_sdxl_vae_conv_scale=force_sdxl_vae_conv_scale,
            vae_format=vae_format,
            max_vram=max_vram.encode("utf-8"),
            disable_prefetch=disable_prefetch,
            eager_load=eager_load,
            backend=effective_backend.encode("utf-8"),
            params_backend=effective_params_backend.encode("utf-8"),
            split_mode=split_mode.encode("utf-8"),
            auto_fit=auto_fit,
            rpc_servers=rpc_servers.encode("utf-8"),
            model_args=model_args.encode("utf-8"),
            disable_segmented_compute=disable_segmented_compute,
            batched_cfg=batched_cfg,
            linear_scale=linear_scale,
            attn_scale=attn_scale,
            tokenizer=tokenizer.encode("utf-8"),
            sage_attn=sage_attn,
            conditioning_cache_size=conditioning_cache_size,
            flash_attn_mode=flash_attn_mode.encode("utf-8"),
            conv_direct_mode=conv_direct_mode.encode("utf-8"),
        )

        # Load the free_sd_ctx function
        self._free_sd_ctx = sd_cpp._lib.free_sd_ctx

        # Load the model from the file if the path is provided
        if model_path:
            if not os.path.exists(model_path):
                raise ValueError(f"Model path does not exist: '{model_path}'")

        if diffusion_model_path:
            if not os.path.exists(diffusion_model_path):
                raise ValueError(f"Diffusion model path does not exist: '{diffusion_model_path}'")

        if model_path or diffusion_model_path:
            with suppress_stdout_stderr(disable=verbose):
                # Call function with a pointer to params
                self.model = sd_cpp.new_sd_ctx(ctypes.pointer(self.params))

            # Check if the model was loaded successfully
            if self.model is None:
                raise ValueError(f"Failed to load model from file: '{model_path}'")

        def free_ctx():
            """Free the model from memory."""
            if self.model is not None and self._free_sd_ctx is not None:
                self._free_sd_ctx(self.model)
                self.model = None

        self._exit_stack.callback(free_ctx)

    def close(self):
        """Closes the exit stack, ensuring all context managers are exited."""
        self._exit_stack.close()

    def __del__(self):
        """Free memory when the object is deleted."""
        self.close()


# ===========================================
# Upscaler Model
# ===========================================


class _UpscalerModel:
    """Intermediate Python wrapper for an Esrgan image upscaling model."""

    _free_upscaler_ctx = None
    # NOTE: this must be "saved" here to avoid exceptions when calling __del__

    def __init__(
        self,
        upscaler_path: str,
        direct: bool,
        n_threads: int,
        tile_size: int,
        backend: str = "",
        params_backend: str = "",
        verbose: bool = True,
    ):
        self.upscaler_path = upscaler_path
        self.backend = backend
        self.params_backend = params_backend
        self.direct = direct
        self.n_threads = n_threads
        self.tile_size = tile_size
        self.verbose = verbose
        self._exit_stack = ExitStack()

        self.upscaler = None

        # Load the model from the file if the path is provided
        if upscaler_path:

            # Load the free_upscaler_ctx function
            self._free_upscaler_ctx = sd_cpp._lib.free_upscaler_ctx

            if not os.path.exists(upscaler_path):
                raise ValueError(f"Upscaler model path does not exist: '{upscaler_path}'")

            # Load the image upscaling model ctx
            self.upscaler = sd_cpp.new_upscaler_ctx(
                upscaler_path.encode("utf-8"),
                self.direct,
                self.n_threads,
                self.tile_size,
                self.backend.encode("utf-8"),
                self.params_backend.encode("utf-8"),
            )

            # Check if the model was loaded successfully
            if self.upscaler is None:
                raise ValueError(f"Failed to load upscaler model from file: '{upscaler_path}'")

        def free_ctx():
            """Free the model from memory."""
            if self.upscaler is not None and self._free_upscaler_ctx is not None:
                self._free_upscaler_ctx(self.upscaler)
                self.upscaler = None

        self._exit_stack.callback(free_ctx)

    def close(self):
        """Closes the exit stack, ensuring all context managers are exited."""
        self._exit_stack.close()

    def __del__(self):
        """Free memory when the object is deleted."""
        self.close()
