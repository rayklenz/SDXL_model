import torch

from src.metrics.tracker import MetricTracker
from src.trainer.base_trainer import BaseTrainer


class LoraTrainer(BaseTrainer):
    """
    Trainer class. Defines the logic of batch logging and processing.
    """

    def process_batch(self, batch, train_metrics: MetricTracker):
        """
        Run batch through the model, compute loss,
        and do training step.

        The function expects that criterion aggregates all losses
        (if there are many) into a single one defined in the 'loss' key.

        Args:
            batch (dict): dict-based batch containing the data from
                the dataloader.
            train_metrics (MetricTracker): MetricTracker object that computes
                and aggregates training losses.
        Returns:
            batch (dict): dict-based batch containing the data from
                the dataloader (possibly transformed via batch transform),
                model outputs, and losses.
        """
        # Move batch to device
        batch = {k: v.to(self.device) if torch.is_tensor(v) else v
                 for k, v in batch.items()}

        # Forward pass
        model_output = self.model(
            pixel_values=batch['pixel_values'],
            prompt=batch['prompt'],
            do_cfg=False  # или бери из конфига
        )
        batch.update(model_output)

        # Compute loss
        losses = self.criterion(batch)
        batch.update(losses)

        # Backward pass
        self.optimizer.zero_grad()
        batch['loss'].backward()

        # Gradient clipping if specified
        if hasattr(self, 'grad_clip_norm') and self.grad_clip_norm is not None:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip_norm)

        # Optimizer step
        self.optimizer.step()

        # Update learning rate scheduler if it's step-based
        if hasattr(self, 'scheduler') and self.scheduler is not None:
            if self.scheduler_step == 'batch':
                self.scheduler.step()

        # update metrics for each loss (in case of multiple losses)
        for loss_name in self.config.writer.loss_names:
            batch[loss_name] = batch[loss_name].mean()
            train_metrics.update(loss_name, batch[loss_name].item())

        # Update current batch index if needed
        if hasattr(self, 'current_batch'):
            self.current_batch += 1

        return batch

    @torch.no_grad()
    def process_evaluation_batch(self, batch, eval_metrics):
        # Generate images via pipeline
        # Assuming the pipeline is stored as self.pipeline and accepts prompts
        if hasattr(self, 'pipeline'):
            # Extract prompts from batch
            prompts = batch.get('prompt', batch.get('text', None))

            if prompts is not None:
                # Generate images
                generated_outputs = self.pipeline(
                    prompts,
                    num_inference_steps=50,  # Adjust as needed
                    guidance_scale=7.5,  # Adjust as needed
                    return_dict=True
                )

                # Extract generated images (assuming they're in 'images' or first element)
                if hasattr(generated_outputs, 'images'):
                    generated_images = generated_outputs.images
                elif isinstance(generated_outputs, list) and len(generated_outputs) > 0:
                    # Handle case where pipeline returns list of images
                    generated_images = generated_outputs
                elif isinstance(generated_outputs, dict) and 'images' in generated_outputs:
                    generated_images = generated_outputs['images']
                else:
                    # Default to assuming the output is the images themselves
                    generated_images = generated_outputs

                # Store generated images in batch
                batch['generated'] = generated_images
            else:
                # Handle case without prompts (e.g., unconditional generation)
                batch_size = len(batch.get('pixel_values', [1]))
                latent_shape = (batch_size, self.latent_channels, self.latent_height, self.latent_width)

                # Generate random latents
                latents = torch.randn(latent_shape, device=self.device)

                # Generate images from latents
                generated_images = self.pipeline.decode_latents(latents)
                batch['generated'] = generated_images

        # Compute metrics
        for metric in self.metrics:
            try:
                metric_result = metric(**batch)
                for k, v in metric_result.items():
                    eval_metrics.update(k, v)
            except Exception as e:
                print(f"Error computing metric ")
                continue

        return batch

    def _log_batch(self, batch_idx, batch, mode="train"):
        """
        Log data from batch. Calls self.writer.add_* to log data
        to the experiment tracker.

        Args:
            batch_idx (int): index of the current batch.
            batch (dict): dict-based batch after going through
                the 'process_batch' function.
            mode (str): train or inference. Defines which logging
                rules to apply.
        """
        # method to log data from you batch
        # such as audio, text or images, for example

        # logging scheme might be different for different partitions
        if mode == "train":  # the method is called only every self.log_step steps
            # Log Stuff
            pass
        else:
            # Log Stuff
            prompt = batch['prompt']
            if 'generated' in batch and batch['generated']:
                generated_img = batch['generated'][0].resize((256, 256))
                cutted_prompt = prompt.replace(" ", "_")[:30]
                image_name = f"{mode}_images/{cutted_prompt}"
                self.writer.add_image(image_name, generated_img)
            else:
                print(f"Warning: no generated image for batch {batch_idx}, skipping logging")
