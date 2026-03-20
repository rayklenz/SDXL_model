import torch
from torch import nn
from diffusers import AutoencoderKL, UNet2DConditionModel, DDPMScheduler
from transformers import CLIPTokenizer, CLIPTextModel
from peft import LoraConfig, get_peft_model


class DiffusionLora(nn.Module):
    def __init__(self, pretrained_model_name_or_path, rank, lora_modules, init_lora_weights, weight_dtype, device,
                 target_size=1024):
        super().__init__()
        self.pretrained_model_name_or_path = pretrained_model_name_or_path
        self.target_size = target_size
        self.device = device
        self.lora_rank = rank
        self.lora_modules = lora_modules  # например, ["q_proj", "v_proj"] или None для стандартных
        self.init_lora_weights = init_lora_weights  # например, "gaussian" или "pissa"

        # Опредяем тип данных (можно передать из конфига)
        self.weight_dtype = weight_dtype  # например, torch.float32 или torch.float16
        if isinstance(self.weight_dtype, str):
            # Если строка вида "torch.float32" — убираем "torch."
            if self.weight_dtype.startswith("torch."):
                self.weight_dtype = self.weight_dtype[6:]
            self.weight_dtype = getattr(torch, self.weight_dtype)

        # Загружаем компоненты модели
        # Токенизатор и текстовый энкодер (обычно CLIP)
        self.tokenizer = CLIPTokenizer.from_pretrained(
            pretrained_model_name_or_path,
            subfolder="tokenizer",
            torch_dtype=self.weight_dtype
        )
        self.text_encoder = CLIPTextModel.from_pretrained(
            pretrained_model_name_or_path,
            subfolder="text_encoder",
            torch_dtype=self.weight_dtype
        ).to(self.device)

        # Второй text encoder и tokenizer для SDXL
        self.text_encoder_2 = CLIPTextModel.from_pretrained(
            pretrained_model_name_or_path,
            subfolder="text_encoder_2",
            torch_dtype=self.weight_dtype
        ).to(self.device)

        self.tokenizer_2 = CLIPTokenizer.from_pretrained(
            pretrained_model_name_or_path,
            subfolder="tokenizer_2"
        )

        # Шумовой планировщик (для диффузионного процесса)
        self.noise_scheduler = DDPMScheduler.from_pretrained(
            pretrained_model_name_or_path,
            subfolder="scheduler"
        )

        # VAE - кодирует изображения в латентное пространство
        self.vae = AutoencoderKL.from_pretrained(
            pretrained_model_name_or_path,
            subfolder="vae",
            torch_dtype=self.weight_dtype
        ).to(self.device)

        # UNet - основная диффузионная модель
        self.unet = UNet2DConditionModel.from_pretrained(
            pretrained_model_name_or_path,
            subfolder="unet",
            torch_dtype=self.weight_dtype
        ).to(self.device)

    def prepare_for_training(self):
        # Замораживаем VAE и text_encoder (обычно их не обучают)
        self.vae.requires_grad_(False)
        self.text_encoder.requires_grad_(False)
        self.text_encoder_2.requires_grad_(False)

        # Переводим все модули в нужный тип данных (если ещё не там)
        self.vae.to(dtype=self.weight_dtype)
        self.text_encoder.to(dtype=self.weight_dtype)
        self.text_encoder_2.to(dtype=self.weight_dtype)
        self.unet.to(dtype=self.weight_dtype)

        # Настройка LoRA через PEFT
        if self.lora_modules is None:
            # Если модули не указаны, используем стандартные для UNet
            target_modules = ["to_q", "to_v", "query", "value"]  # зависит от архитектуры
        else:
            target_modules = self.lora_modules

        lora_config = LoraConfig(
            r=self.lora_rank,
            lora_alpha=self.lora_rank,
            target_modules=target_modules,
            lora_dropout=0.1,
            bias="none",
            init_lora_weights=self.init_lora_weights  # например, "gaussian"
        )

        # Оборачиваем UNet в PEFT модель
        self.unet = get_peft_model(self.unet, lora_config)
        self.unet.print_trainable_parameters()  # для отладки


# Оставляем только LoRA параметры обучаемыми (get_peft_model уже делает это)

    def get_trainable_params(self, config):
        """
        config может содержать learning rate для разных частей модели.
        Возвращаем список словарей с параметрами для оптимизатора.
        """
        trainable_params = []

        # Параметры LoRA (они уже помечены как trainable в unet)
        # Можно разделить по группам, если нужно
        lora_params = [p for p in self.unet.parameters() if p.requires_grad]
        # Если хотим отдельный lr для LoRA, берём из config
        lr = config.get('lora_lr', 1e-4)
        trainable_params.append({
            'params': lora_params,
            'lr': lr,
            'name': 'lora'
        })

        # Если вдруг мы хотим обучать и другие части (например, text_encoder), добавим их сюда
        # Но обычно для LoRA достаточно только параметров адаптера

        return trainable_params

    def get_state_dict(self):
        """
        Возвращаем состояние только обучаемых частей (LoRA веса).
        Обычно сохраняем только параметры адаптера.
        """
        # В PEFT состояние хранится в self.unet.peft_state_dict()
        if hasattr(self.unet, 'peft_state_dict'):
            return self.unet.peft_state_dict()
        else:
            # Альтернативно, можно собрать все параметры, требующие градиента
            return {k: v for k, v in self.unet.state_dict().items() if v.requires_grad}

    def load_state_dict_(self, state_dict):
        """
        Загружаем состояние в модель (только LoRA веса).
        """
        if hasattr(self.unet, 'load_state_dict'):
            # Для PEFT моделей используем их метод
            self.unet.load_state_dict(state_dict, strict=False)
        else:
            # Или напрямую загружаем в unet
            self.unet.load_state_dict(state_dict, strict=False)

    def forward(self, pixel_values, prompt, do_cfg=False, *args, **kwargs):
        """
        pixel_values: тензор размера (batch_size, 3, H, W)
        prompt: список строк
        do_cfg: использовать ли classifier-free guidance
        """
        batch_size = pixel_values.shape[0]

        # 1. Кодируем изображения в латентное пространство через VAE
        with torch.no_grad():
            latents = self.vae.encode(pixel_values.to(dtype=self.weight_dtype)).latent_dist.sample()
            latents = latents * self.vae.config.scaling_factor  # масштабирование как в диффузионных моделях

        # 2. Кодируем текст
        # Токенизация
        text_input = self.tokenizer(prompt, padding="max_length", max_length=77, truncation=True, return_tensors="pt")
        text_input = {k: v.to(self.device) for k, v in text_input.items()}
        with torch.no_grad():
            encoder_hidden_states = self.text_encoder(**text_input)[0]  # (batch_size, seq_len, hidden_size)

        # Токенизация и кодирование для второго text_encoder
        text_input_2 = self.tokenizer_2(prompt, padding="max_length", max_length=77, truncation=True, return_tensors="pt")
        text_input_2 = {k: v.to(self.device) for k, v in text_input_2.items()}
        with torch.no_grad():
            encoder_hidden_states_2 = self.text_encoder_2(**text_input_2)[0]  # (batch_size, 77, 1280)

        # 3. Добавляем шум
        noise = torch.randn_like(latents)
        timesteps = torch.randint(0, self.noise_scheduler.config.num_train_timesteps, (batch_size,),
                                  device=self.device).long()
        noisy_latents = self.noise_scheduler.add_noise(latents, noise, timesteps)

        # 4. Предсказание шума через UNet
        # Если do_cfg=True, то нужно сделать unconditional embedding и выполнить два прохода
        if do_cfg:
            # Получаем unconditional embeddings (пустой текст)
            uncond_input = self.tokenizer([""] * batch_size, padding="max_length", max_length=77, return_tensors="pt")
            uncond_input = {k: v.to(self.device) for k, v in uncond_input.items()}
            with torch.no_grad():
                uncond_embeddings = self.text_encoder(**uncond_input)[0]


# Объединяем для одного прохода (обычно делают concat по batch)
            text_embeddings = torch.cat([uncond_embeddings, encoder_hidden_states])
            noisy_latents_cfg = torch.cat([noisy_latents] * 2)
            timesteps_cfg = torch.cat([timesteps] * 2)

            model_pred = self.unet(noisy_latents_cfg, timesteps_cfg, encoder_hidden_states=text_embeddings).sample
            # Разделяем обратно
            noise_pred_uncond, noise_pred_text = model_pred.chunk(2)
            # guidance scale можно передать через kwargs (по умолчанию 7.5)
            guidance_scale = kwargs.get('guidance_scale', 7.5)
            model_pred = noise_pred_uncond + guidance_scale * (noise_pred_text - noise_pred_uncond)
        else:
            # time_ids (можно передать из kwargs или сделать заглушку)
            if "time_ids" in kwargs:
                time_ids = kwargs["time_ids"]
            else:
                time_ids = torch.tensor([[1024, 1024, 0, 0]] * batch_size, device=self.device)

            model_pred = self.unet(
                noisy_latents,
                timesteps,
                encoder_hidden_states=encoder_hidden_states,
                added_cond_kwargs={
                   # "text_embeds": encoder_hidden_states_2,
                    #"time_ids": time_ids
                }
            ).sample

        return {
            'model_pred': model_pred,
            'target': noise,  # цель — добавленный шум
        }