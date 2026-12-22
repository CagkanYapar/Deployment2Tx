"""Batched, model-resident RadioNet inference. Imported only on compute workers."""
import platform
import time

import numpy as np


class RadioPredictor:
    def __init__(self, checkpoint, device, batch_size, progress):
        import torch
        from models.saipp_net import RadioNet
        self.torch, self.progress = torch, progress
        self.device = torch.device(device)
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable. Submit run_sensitivity_gpu.sh to gpusmp.")
        torch.set_num_threads(4)
        torch.manual_seed(42)
        if torch.cuda.is_available():
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cuda.matmul.allow_tf32 = False
        self.model = RadioNet(inputs=2)
        # Same bare state_dict format as the supplied dataset generator.
        self.model.load_state_dict(torch.load(str(checkpoint), map_location="cpu"), strict=True)
        self.model = self.model.float().to(self.device).eval()
        self.batch_size = batch_size
        self.hardware = {
            "hostname": platform.node(), "platform": platform.platform(),
            "python": platform.python_version(), "torch": str(torch.__version__),
            "numpy": np.__version__, "cuda_runtime": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(), "device": str(self.device),
            "gpu": torch.cuda.get_device_name(self.device) if self.device.type == "cuda" else None,
            "inference_dtype": "float32", "allow_tf32": False,
            "cudnn_deterministic": True, "cudnn_benchmark": False,
        }

    def _batch(self, building, coords, yy, xx):
        torch = self.torch
        with torch.no_grad():
            x = torch.zeros((len(coords), 2, 256, 256), device=self.device, dtype=torch.float32)
            x[:, 0] = building
            q = torch.tensor(coords, device=self.device, dtype=torch.long)
            x[torch.arange(len(coords), device=self.device), 1, q[:, 0], q[:, 1]] = 1.
            out = self.model(x)
            if tuple(out.shape) != (len(coords), 1, 256, 256):
                raise ValueError("Unexpected RadioNet output shape: {}".format(tuple(out.shape)))
            return out[:, 0, yy, xx].float().cpu().numpy()

    def predict(self, building_array, locations, outdoor):
        torch = self.torch
        receiver_mask = np.zeros((256, 256), dtype=bool)
        receiver_mask[53:203, 53:203] = outdoor[53:203, 53:203]
        ry, rx = np.where(receiver_mask)
        if not len(ry):
            raise ValueError("No outdoor receiver pixels")
        building = torch.from_numpy(building_array).to(self.device)
        yy = torch.tensor(ry, device=self.device, dtype=torch.long)
        xx = torch.tensor(rx, device=self.device, dtype=torch.long)
        cache = np.empty((len(locations), len(ry)), dtype=np.float32)
        start, done, batches = time.monotonic(), 0, []
        last_log = start
        while done < len(locations):
            count = min(self.batch_size, len(locations) - done)
            try:
                batch = self._batch(building, locations[done:done + count], yy, xx)
            except RuntimeError as exc:
                if self.device.type != "cuda" or "out of memory" not in str(exc).lower() or count <= 1:
                    raise
                self.batch_size = max(1, count // 2)
                self.progress("GPU memory limit; retrying with batch size {}".format(self.batch_size))
                torch.cuda.empty_cache()
                continue
            if not np.isfinite(batch).all():
                raise ValueError("RadioNet returned nonfinite values")
            cache[done:done + count] = batch
            done += count
            batches.append(count)
            now = time.monotonic()
            if len(batches) == 1 or now - last_log >= 20 or done == len(locations):
                self.progress("RadioNet: {}/{} unique locations; {:.1f}s".format(done, len(locations), now - start))
                last_log = now
        return cache, {
            "radionet_seconds": time.monotonic() - start,
            "unique_radionet_locations": len(locations), "outdoor_receiver_pixels": len(ry),
            "inference_batches": len(batches), "largest_actual_batch": max(batches),
            "effective_batch_limit_after_oom_retries": self.batch_size,
            "cache_mib": cache.nbytes / 1024. ** 2,
            "raw_field_min": float(cache.min()), "raw_field_max": float(cache.max()),
            "fraction_raw_values_outside_0_1": float(np.mean((cache < 0) | (cache > 1))),
        }
