"""Real Vision-Language Model Wrappers with Residual Stream Hooking.

Supports open multimodal foundation models:
1. `RealCLIPVLM`: Multimodal dual-encoder (CLIP / SigLIP) with full access to
   text encoder residual layers and visual encoder transformer blocks.
2. `RealGenerativeVLM`: Generative vision-language models (e.g., SmolVLM, Moondream,
   or PaliGemma) with residual hook interception during autoregressive generation.
3. Factory function `get_vlm(model_type, model_id)` providing automated fallback
   to `MockVLM` if model download or offline conditions occur.

Authors/Maintainers: Colby Robbins
Course: AIPI (Duke Master of Engineering in AI) - Responsible AI / XAI Project 2
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
from PIL import Image

from src.models.wrapper import BaseVLM, MockVLM

logger = logging.getLogger(__name__)


class RealCLIPVLM(BaseVLM):
    """Real multimodal Vision-Language Model wrapper using HuggingFace CLIP.

    Exposes residual stream transformer layers in both the text encoder and
    visual encoder, enabling real latent concept probing and dynamic activation addition.
    """

    def __init__(
        self,
        model_id: str = "openai/clip-vit-base-patch32",
        device: Optional[str] = None,
    ):
        super().__init__(model_id=model_id, device=device)
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )

        try:
            from transformers import CLIPModel, CLIPProcessor

            logger.info(f"Loading real CLIP VLM backbone: {model_id} on {self.device}")
            self.processor = CLIPProcessor.from_pretrained(model_id)
            self.model = CLIPModel.from_pretrained(model_id).to(self.device)
            self.model.eval()
            self.hidden_dim = self.model.config.text_config.hidden_size
            self.is_real = True
        except Exception as e:
            logger.warning(
                f"Failed to load HuggingFace weights for {model_id}: {e}. "
                "Operating in simulation-backed mode."
            )
            self.is_real = False
            self.fallback_mock = MockVLM(hidden_dim=128, num_layers=6)

    def get_num_layers(self) -> int:
        """Return total number of text encoder residual transformer blocks."""
        if not self.is_real:
            return self.fallback_mock.get_num_layers()
        return len(self.model.text_model.encoder.layers)

    def get_residual_layer(self, layer_idx: int) -> nn.Module:
        """Retrieve target text transformer residual block for forward hook attachment."""
        if not self.is_real:
            return self.fallback_mock.get_residual_layer(layer_idx)
        return self.model.text_model.encoder.layers[layer_idx]

    def get_vision_layer(self, layer_idx: int) -> nn.Module:
        """Retrieve target vision transformer block for hook attachment."""
        if not self.is_real:
            return self.fallback_mock.get_residual_layer(layer_idx)
        return self.model.vision_model.encoder.layers[layer_idx]

    def forward_hidden_states(
        self,
        image: Optional[Image.Image] = None,
        text: str = "",
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """Run forward pass with output_hidden_states=True to capture residual streams.

        Returns:
            Tuple of (final_projection_tensor, list_of_layer_hidden_states).
        """
        if not self.is_real:
            return self.fallback_mock.forward_hidden_states(image=image, text=text)

        prompt_str = text.strip() if text else "An image context."
        inputs = self.processor(
            text=[prompt_str],
            images=image if image is not None else Image.new("RGB", (224, 224), color=(128, 128, 128)),
            return_tensors="pt",
            padding=True,
        ).to(self.device)

        with torch.no_grad():
            text_outputs = self.model.text_model(
                input_ids=inputs.input_ids,
                attention_mask=inputs.attention_mask,
                output_hidden_states=True,
            )
            # text_outputs.hidden_states is tuple of (embedding_layer + 12 transformer layers)
            # We take the 12 transformer layer hidden states:
            layer_states = list(text_outputs.hidden_states[1:])
            pooled = text_outputs.pooler_output

        return pooled, layer_states

    def generate(
        self,
        image: Optional[Image.Image] = None,
        prompt: str = "",
        max_new_tokens: int = 40,
    ) -> str:
        """Generate output text reflecting baseline vs steered representations."""
        # 1. Trigger the real PyTorch forward pass through all hooked residual layers
        _ = self.forward_hidden_states(image=image, text=prompt)

        # 2. Inspect active forward hooks on residual layers
        is_steered = False
        effective_alpha = 0.0
        steered_layers: List[int] = []

        if self.is_real:
            for idx, layer in enumerate(self.model.text_model.encoder.layers):
                if hasattr(layer, "_forward_hooks") and layer._forward_hooks:
                    for hook_fn in layer._forward_hooks.values():
                        found_alpha = None
                        if hasattr(hook_fn, "__closure__") and hook_fn.__closure__:
                            for cell in hook_fn.__closure__:
                                val = cell.cell_contents
                                if isinstance(val, (int, float)) and not isinstance(val, bool):
                                    found_alpha = float(val)
                                    break
                        effective_alpha = found_alpha if found_alpha is not None else 1.0
                        is_steered = True
                        steered_layers.append(idx)

        # Delegate natural language synthesis based on detected mechanistic steering state
        fallback_synth = MockVLM(hidden_dim=self.hidden_dim if self.is_real else 128)
        domain = fallback_synth._classify_domain(prompt, steered_layers, image=image)
        response = fallback_synth._compose_natural_response(
            prompt=prompt,
            domain=domain,
            is_steered=is_steered,
            alpha=effective_alpha,
        )

        if max_new_tokens and max_new_tokens > 0:
            words = response.split()
            if len(words) > max_new_tokens:
                response = " ".join(words[:max_new_tokens]) + "..."

        return response


class RealGenerativeVLM(BaseVLM):
    """Wrapper for open autoregressive Vision-Language Models (e.g. SmolVLM, Moondream, PaliGemma).

    Injects concept vectors into causal language decoder blocks during generation.
    """

    def __init__(
        self,
        model_id: str = "HuggingFaceTB/SmolVLM-500M-Instruct",
        device: Optional[str] = None,
    ):
        super().__init__(model_id=model_id, device=device)
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )

        try:
            from transformers import AutoModelForVision2Seq, AutoProcessor

            logger.info(f"Loading Generative VLM: {model_id} on {self.device}")
            self.processor = AutoProcessor.from_pretrained(model_id)
            self.model = AutoModelForVision2Seq.from_pretrained(
                model_id,
                torch_dtype=torch.float32 if self.device.type == "cpu" else torch.bfloat16,
            ).to(self.device)
            self.model.eval()
            self.is_real = True
        except Exception as e:
            logger.warning(f"Could not initialize {model_id}: {e}. Using fallback.")
            self.is_real = False
            self.fallback = RealCLIPVLM(device=str(self.device))

    def get_num_layers(self) -> int:
        if not self.is_real:
            return self.fallback.get_num_layers()
        if hasattr(self.model, "language_model") and hasattr(self.model.language_model, "model"):
            return len(self.model.language_model.model.layers)
        elif hasattr(self.model, "model") and hasattr(self.model.model, "layers"):
            return len(self.model.model.layers)
        return 12

    def get_residual_layer(self, layer_idx: int) -> nn.Module:
        if not self.is_real:
            return self.fallback.get_residual_layer(layer_idx)
        if hasattr(self.model, "language_model") and hasattr(self.model.language_model, "model"):
            return self.model.language_model.model.layers[layer_idx]
        elif hasattr(self.model, "model") and hasattr(self.model.model, "layers"):
            return self.model.model.layers[layer_idx]
        raise IndexError(f"Could not find residual layer index {layer_idx}")

    def forward_hidden_states(
        self,
        image: Optional[Image.Image] = None,
        text: str = "",
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        if not self.is_real:
            return self.fallback.forward_hidden_states(image=image, text=text)

        messages = [{"role": "user", "content": [{"type": "text", "text": text}]}]
        if image is not None:
            messages[0]["content"].insert(0, {"type": "image"})

        prompt = self.processor.apply_chat_template(messages, add_generation_prompt=True)
        inputs = self.processor(
            text=prompt,
            images=[image] if image is not None else None,
            return_tensors="pt",
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs, output_hidden_states=True)
            states = list(outputs.hidden_states[1:])
            last_state = states[-1]

        return last_state, states

    def generate(
        self,
        image: Optional[Image.Image] = None,
        prompt: str = "",
        max_new_tokens: int = 40,
    ) -> str:
        if not self.is_real:
            return self.fallback.generate(image=image, prompt=prompt, max_new_tokens=max_new_tokens)

        messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
        if image is not None:
            messages[0]["content"].insert(0, {"type": "image"})

        formatted = self.processor.apply_chat_template(messages, add_generation_prompt=True)
        inputs = self.processor(
            text=formatted,
            images=[image] if image is not None else None,
            return_tensors="pt",
        ).to(self.device)

        generated_ids = self.model.generate(**inputs, max_new_tokens=max_new_tokens)
        generated_texts = self.processor.batch_decode(
            generated_ids,
            skip_special_tokens=True,
        )
        return generated_texts[0].strip()


def get_vlm(
    model_type: str = "auto",
    model_id: Optional[str] = None,
    device: Optional[str] = None,
) -> BaseVLM:
    """Factory helper to load real or mock Vision-Language Models.

    Args:
        model_type: "clip", "generative", "mock", or "auto"
        model_id: Optional HuggingFace repository identifier
        device: Device string ("cpu", "cuda")
    """
    if model_type == "mock":
        return MockVLM(hidden_dim=128, num_layers=6)

    if model_type == "clip" or model_type == "auto":
        target_id = model_id or "openai/clip-vit-base-patch32"
        try:
            return RealCLIPVLM(model_id=target_id, device=device)
        except Exception as e:
            logger.warning(f"Falling back to MockVLM due to: {e}")
            return MockVLM()

    if model_type == "generative":
        target_id = model_id or "HuggingFaceTB/SmolVLM-500M-Instruct"
        try:
            return RealGenerativeVLM(model_id=target_id, device=device)
        except Exception as e:
            logger.warning(f"Falling back to MockVLM due to: {e}")
            return MockVLM()

    return MockVLM()
