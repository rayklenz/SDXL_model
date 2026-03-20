import torch
from diffusers import StableDiffusionXLPipeline


class SDXLPipeline:
    @classmethod
    def from_pretrained(cls, model, *args, **kwargs):
        """
        Создаёт pipeline для инференса, используя компоненты из объекта model.

        Args:
            model: объект, содержащий необходимые компоненты:
                - vae
                - unet
                - noise_scheduler (scheduler)
                - text_encoder (один или два)
                - tokenizer (один или два)
        Returns:
            StableDiffusionXLPipeline: готовый pipeline
        """
        # Базовые компоненты, которые есть всегда
        pipeline_kwargs = {
            'vae': model.vae,
            'unet': model.unet,
            'scheduler': model.noise_scheduler,
        }

        # Для SDXL обычно два текст-энкодера и два токенизатора.
        # Проверяем наличие первого (обязательного)
        if hasattr(model, 'text_encoder') and hasattr(model, 'tokenizer'):
            pipeline_kwargs['text_encoder'] = model.text_encoder
            pipeline_kwargs['tokenizer'] = model.tokenizer
        else:
            raise AttributeError("Model must have 'text_encoder' and 'tokenizer' attributes")

        # Проверяем наличие второго (опционально, но для SDXL нужен)
        if hasattr(model, 'text_encoder_2') and hasattr(model, 'tokenizer_2'):
            pipeline_kwargs['text_encoder_2'] = model.text_encoder_2
            pipeline_kwargs['tokenizer_2'] = model.tokenizer_2
        else:
            # Если второго нет, можно выдать предупреждение, но pipeline может работать и с одним?
            # Для SDXL это обязательно, но оставим на усмотрение.
            print("Warning: text_encoder_2 and tokenizer_2 not found. SDXL pipeline may not work correctly.")

        # Создаём pipeline
        pipeline = StableDiffusionXLPipeline(**pipeline_kwargs)
        return pipeline