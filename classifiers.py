from typing import List, Tuple, Optional

from PIL import Image
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms
import torchvision.transforms.functional as TF
from torchvision.transforms.functional import InterpolationMode
from open_clip import create_model_and_transforms, get_tokenizer
from transformers import AutoModelForZeroShotImageClassification, AutoTokenizer
import matplotlib.pyplot as plt
from utils.transforms import (
    DifferentiableEvalTransform,
    DifferentiableSiglipTransform,
    DifferentiableOpenCLIPTransform,
)
from transformers.modeling_outputs import BaseModelOutputWithPooling
import open_clip


class SigClassifier:
    "Classifier van Google"

    def __init__(self, prompts: List[str], device: str = "cuda", *args, **kwargs):
        self.device = device
        self.prompts = prompts
        self.sig_model, self.processor, self.text_tokenizer = self._setup_sig_model()

        self.text_enc = self._encode_text(prompts).detach()

    # retourneer de class logits
    def __call__(self, im: torch.Tensor) -> torch.Tensor:
        return self._classifier(im, self.sig_model)

    def _encode_text(self, prompts: List[str]) -> torch.Tensor:
        batchsize = 16
        text_encs = []

        self.sig_model = self.sig_model.to(
            "cpu"
        )  # optional but matches your CLIP trick

        with torch.no_grad():
            for i in range(0, len(prompts), batchsize):
                batch = prompts[i : i + batchsize]

                text_inputs = self.text_tokenizer(
                    batch,
                    padding="max_length",
                    max_length=64,
                    return_tensors="pt",
                ).to("cpu")

                enc = self.sig_model.get_text_features(**text_inputs)

                if isinstance(enc, BaseModelOutputWithPooling):
                    enc = enc.pooler_output

                text_encs.append(enc)

        text_enc = torch.cat(text_encs)
        text_enc = F.normalize(text_enc, dim=-1)

        self.sig_model = self.sig_model.to(self.device)

        return text_enc.to(self.device)

    # retourneer het model, de preprocessor
    def _setup_sig_model(self) -> Tuple[torch.nn.Module, object]:
        # load pipeline
        ckpt = "google/siglip2-base-patch16-384"

        # Load SigLIP 2 via Transformers
        processor = DifferentiableSiglipTransform().to(device=self.device)
        text_tokenizer = AutoTokenizer.from_pretrained(ckpt)
        model = AutoModelForZeroShotImageClassification.from_pretrained(ckpt).to(
            self.device
        )

        return model, processor, text_tokenizer

    def _classifier(self, im: torch.Tensor, model: torch.nn.Module) -> torch.Tensor:

        images = self.processor(im)

        image_embeddings = model.get_image_features(pixel_values=images)

        if isinstance(image_embeddings, BaseModelOutputWithPooling):
            image_embeddings = image_embeddings.pooler_output

        im_enc = F.normalize(image_embeddings, dim=-1)

        return im_enc @ self.text_enc.T


class CLIPClassifier:
    """CLIP-based image classifier."""

    def __init__(
        self, prompts: List[str], arch, ds, device: str = "cuda", *args, **kwargs
    ) -> None:
        """Initialize CLIP classifier.

        Args:
            prompts: List of text prompts for zero-shot classification
            device: Device to run model on
            *args: Additional positional arguments (unused)
            **kwargs: Additional keyword arguments (unused)
        """
        self.device = device
        self.clip_model, self.clip_tokenizer = self._setup_clip_model(arch, ds)
        self.text_enc = self._encode_text(
            self.clip_model, self.clip_tokenizer, prompts
        ).detach()

    def __call__(self, im: torch.Tensor) -> torch.Tensor:
        """Classify input image.

        Args:
            im: Input image tensor

        Returns:
            Classification logits
        """
        return self._classifier(im, self.clip_model, self.text_enc)

    def _setup_clip_model(
        self, arch, ds
    ) -> Tuple[torch.nn.Module, transforms.Compose, object]:
        """Setup CLIP model components.

        Returns:
            Tuple of (model, preprocessing transforms, tokenizer)
        """

        # standard = ("ViT-H-14", "laion2b_s32b_b79k")
        clip_model, _, _ = create_model_and_transforms(arch, pretrained=ds)
        clip_model.eval().to(self.device)
        clip_tokenizer = get_tokenizer("ViT-B-32")
        return clip_model, clip_tokenizer

    def _encode_text(
        self, clip_model: torch.nn.Module, clip_tokenizer: object, prompts: List[str]
    ) -> torch.Tensor:
        batchsize = 16
        text_encs = []

        clip_model = clip_model.to("cpu")  # blijkbaar kan dit

        with torch.no_grad():
            for i in range(0, len(prompts), batchsize):
                tokens = clip_tokenizer(prompts[i : i + batchsize]).to("cpu")
    
                enc = clip_model.encode_text(tokens)
                text_encs.append(enc)

        text_enc = torch.cat(text_encs)
        text_enc = F.normalize(text_enc, dim=-1)

        clip_model = clip_model.to(self.device)  # move back

        return text_enc.to(self.device)

    def _encode_im(self, im, clip_model):
        if len(im.shape) == 3:
            im = im.unsqueeze(0)

        im = im.to(self.device)

        return clip_model.encode_image(im)

    def _classifier(
        self,
        im: torch.Tensor,
        clip_model: torch.nn.Module,
        text_enc: torch.Tensor,
    ) -> torch.Tensor:
        """Classify image using CLIP model.

        Args:
            im: Input image tensor
            clip_model: CLIP model
            clip_preprocess: Preprocessing transforms
            text_enc: Encoded text embeddings

        Returns:
            Classification logits
        """

        im_enc = self._encode_im(im, clip_model)
        im_enc = F.normalize(im_enc, dim=-1)

        # logits_per_image = im_enc @ text_enc.T

        # mins = logits_per_image.min(dim=-1).values
        # maxs = logits_per_image.max(dim=-1).values

        # print(
        #     f"Per-image stats → min: {mins.mean():.4f} (avg), "
        #     f"{mins.min():.4f} (global min) | "
        #     f"max: {maxs.mean():.4f} (avg), "
        #     f"{maxs.max():.4f} (global max)"
        # )

        return im_enc @ text_enc.T


from diffusers import StableDiffusionPipeline, EulerDiscreteScheduler

# Model configuration
STABLE_DIFFUSION_MODEL_ID = "Manojb/stable-diffusion-2-base"
ALLOWED_SIZES = [64, 128, 256, 512]

# Default parameters
DEFAULT_STEP_MIN = 500
DEFAULT_STEP_MAX = 1000
DEFAULT_STEP_STRIDE = 50
DEFAULT_BATCH_SIZE = 5
DEFAULT_NOISE_TENSORS = 50


class StableDiffusion:
    """Stable Diffusion model wrapper for energy-based scoring."""

    def __init__(
        self,
        model_id: str = STABLE_DIFFUSION_MODEL_ID,
        size: int = 256,
        custom_prompt: Optional[str] = None,
        num_noise_tensors: int = DEFAULT_NOISE_TENSORS,
        device: str = "cuda",
    ) -> None:
        """Initialize the Stable Diffusion model.

        Args:
            model_id: Model identifier for Stable Diffusion
            size: Size of input images (must be in ALLOWED_SIZES)
            custom_prompt: Optional custom prompt for text encoding
            num_noise_tensors: Number of noise tensors to pre-generate

        Raises:
            ValueError: If size is not in ALLOWED_SIZES
        """
        if size not in ALLOWED_SIZES:
            raise ValueError(f"Size must be one of {ALLOWED_SIZES}, got {size}")

        self.model_id = model_id
        self.size = size
        self.prompt = custom_prompt or ""
        self.device = device

        # Pre-generate noise tensors
        self.noise_tensor_list = [
            torch.randn(1000, 4, size // 8, size // 8).to(self.device).half()
            for _ in range(num_noise_tensors)
        ]

        # Initialize model components
        self._setup_pipeline()
        self._setup_text_encoder()
        self._setup_transform()

    def _setup_pipeline(self) -> None:
        """Setup the Stable Diffusion pipeline and scheduler."""
        # Initialize scheduler
        scheduler = EulerDiscreteScheduler.from_pretrained(
            self.model_id, subfolder="scheduler"
        )

        # Initialize pipeline
        pipe = StableDiffusionPipeline.from_pretrained(
            self.model_id, scheduler=scheduler, torch_dtype=torch.float16
        )
        pipe.enable_xformers_memory_efficient_attention()
        pipe.to(self.device)

        # Set models to eval mode and convert to half precision
        pipe.vae = pipe.vae.eval().half().to(self.device)
        pipe.unet = pipe.unet.eval().half().to(self.device)

        # Move scheduler parameters to GPU
        scheduler.alphas_cumprod = scheduler.alphas_cumprod.to(self.device).half()

        self.pipe = pipe
        self.scheduler = scheduler

    def _setup_text_encoder(self) -> None:
        """Setup the text encoder and generate embeddings."""
        tokenizer = self.pipe.tokenizer
        text_encoder = self.pipe.text_encoder.eval().to(self.device)

        # Tokenize prompt
        text_input = tokenizer(
            [self.prompt],
            padding="max_length",
            max_length=tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        )

        # Generate text embeddings
        self.text_embeddings = text_encoder(text_input.input_ids.to(self.device))[0]

    def _setup_transform(self) -> None:
        """Setup image transformation pipeline."""
        self.transform = transforms.Compose(
            [
                transforms.Resize(self.size),
                transforms.CenterCrop(self.size),
                transforms.Normalize([0.5], [0.5]),
            ]
        )

    def score(
        self,
        im: torch.Tensor,
        step_min: int = DEFAULT_STEP_MIN,
        step_max: int = DEFAULT_STEP_MAX,
        step_stride: int = DEFAULT_STEP_STRIDE,
        batchsize: int = DEFAULT_BATCH_SIZE,
        return_all_steps: bool = False,
        noise_tensor_idx: int = 0,
    ) -> np.ndarray:
        """Calculate diffusion loss for images at selected timesteps.

        Args:
            im: Input image tensor of shape (B, C, H, W)
            step_min: Minimum timestep to evaluate
            step_max: Maximum timestep to evaluate
            step_stride: Stride between timesteps
            batchsize: Batch size for processing
            return_all_steps: Whether to return losses for all steps
            noise_tensor_idx: Index of noise tensor to use

        Returns:
            Array of diffusion losses. If return_all_steps is True,
            shape is (B, num_steps), otherwise (B,)

        Raises:
            ValueError: If input parameters are invalid
            RuntimeError: If CUDA runs out of memory
        """
        # Validate input parameters
        if step_min >= step_max:
            raise ValueError(
                f"step_min ({step_min}) must be less than step_max ({step_max})"
            )
        if step_stride <= 0:
            raise ValueError(f"step_stride must be positive, got {step_stride}")
        if batchsize <= 0:
            raise ValueError(f"batchsize must be positive, got {batchsize}")
        if noise_tensor_idx >= len(self.noise_tensor_list):
            raise ValueError(
                f"noise_tensor_idx ({noise_tensor_idx}) must be less than "
                f"number of noise tensors ({len(self.noise_tensor_list)})"
            )

        try:
            with torch.inference_mode():
                losses = []
                steps = (
                    torch.arange(step_min, step_max, step_stride).int().to(self.device)
                )
                B, C, H, W = im.shape
                n_steps = len(steps)

                # Convert image to half precision
                im = im.half()

                # Prepare indices and parameters
                im_idx = (
                    torch.arange(B)
                    .int()
                    .to(self.device)[:, None]
                    .repeat(1, n_steps)
                    .reshape(B * n_steps)
                )
                steps = steps[None, :].repeat(B, 1).reshape(-1)
                noise = self.noise_tensor_list[noise_tensor_idx][steps]
                text_input = self.text_embeddings.repeat(B * n_steps, 1, 1)
                alphas = (
                    self.scheduler.alphas_cumprod[steps]
                    .view(-1, 1, 1, 1)
                    .to(self.device)
                )

                # Process batches
                for i in range(0, B * n_steps, batchsize):
                    batch_slice = slice(i, i + batchsize)

                    # Prepare batch inputs
                    im_batch = im[im_idx[batch_slice]].to(self.device)
                    noise_batch = noise[batch_slice].to(self.device)
                    text_input_batch = text_input[batch_slice].to(self.device)
                    alphas_batch = alphas[batch_slice].to(self.device)
                    steps_batch = steps[batch_slice].to(self.device)

                    # Transform images
                    im_batch = self.transform(im_batch)

                    # Generate latents
                    latent_batch = self.pipe.vae.encode(im_batch).latent_dist.mean
                    latent_batch *= 0.18215

                    # Add noise to latents
                    noised_latent_batch = latent_batch * (
                        alphas_batch**0.5
                    ) + noise_batch * ((1 - alphas_batch) ** 0.5)

                    # Predict noise and calculate loss
                    noise_pred_batch = self.pipe.unet(
                        noised_latent_batch,
                        steps_batch,
                        encoder_hidden_states=text_input_batch,
                    ).sample

                    loss = (
                        F.mse_loss(noise_batch, noise_pred_batch, reduction="none")
                        .mean(dim=(1, 2, 3))
                        .detach()
                        .cpu()
                        .numpy()
                    )

                    losses.append(loss)

                # Reshape and return results
                losses = np.concatenate(losses).reshape(B, n_steps)
                return losses if return_all_steps else losses.mean(axis=1)

        except RuntimeError as e:
            if "out of memory" in str(e):
                raise RuntimeError(
                    f"CUDA out of memory. Try reducing batch size (currently {batchsize}) "
                    "or using a smaller model/image size"
                ) from e
            raise


class OpenClipNotDiff:
    def __init__(self, model_name, pretrained, prompts, device):
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained
        )

        self.model.eval()
        self.model = self.model.to(device)
        self.device = device

        tokenizer = open_clip.get_tokenizer(model_name)
        text = tokenizer(prompts).to(device)
        self.text_features = self.model.encode_text(text)
        self.text_features = F.normalize(self.text_features)

    # retourneer de class logits
    def __call__(self, im: torch.Tensor) -> torch.Tensor:
        return self._classify(im)

    def _classify(self, images):
        # het moet ook echt een PIL zijn
        pil_images = [TF.to_pil_image(img) for img in images]
        processed = torch.stack([self.preprocess(img) for img in pil_images]).to(
            self.device
        )

        image_features = self.model.encode_image(processed)
        image_features = F.normalize(image_features)

        return image_features @ self.text_features.T
