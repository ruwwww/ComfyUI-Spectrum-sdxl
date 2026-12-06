import math
import torch
from .forecaster import ChebyshevForecaster, Spectrum

try:
    from comfy.patcher_extension import WrappersMP
except ImportError:  # older ComfyUI without sampling wrappers
    WrappersMP = None

class SpectrumSDXL:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "model": ("MODEL", {"tooltip": "The diffusion model to patch with Spectrum forecasting logic."}),
                "w": ("FLOAT", {"default": 0.3, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "Blending weight between predicted (Chebyshev) and local (Taylor) features. Lower (0.3-0.5) preserves sharpness, higher relies on global smoothing."}),
                "m": ("INT", {"default": 3, "min": 1, "max": 8, "tooltip": "Number of Chebyshev basis functions (forecast complexity). Lower values (3-4) are more stable for SDXL."}),
                "lam": ("FLOAT", {"default": 0.1, "min": 0.0, "max": 2.0, "step": 0.05, "tooltip": "Ridge regularization strength. Prevents latent explosions and rainbow artifacts in low-precision modes."}),
                "window_size": ("INT", {"default": 2, "min": 1, "max": 10, "tooltip": "Initial forecasting window size (number of skipped steps)."}),
                "flex_window": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 2.0, "step": 0.05, "tooltip": "Increment added to window size after each actual UNet pass. Higher = aggressive acceleration."}),
                "warmup_steps": ("INT", {"default": 5, "min": 0, "max": 20, "tooltip": "Initial full-model steps before forecasting begins. Gives the model time to establish composition."}),
                "stop_caching_step": ("INT", {"default": -1, "min": -1, "max": 100, "step": 1, "tooltip": "The exact step where Spectrum stops and returns to native UNet. Essential for final detail recovery. Set to Total Steps - 3."}),
                "steps": ("INT", {"default": 30, "min": 10, "max": 500, "step": 1, "tooltip": "Match this value with your KSampler total steps for stable forecast accuracy and drift reduction."}),
            }
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "sampling"

    def patch(self, model, w, m, lam, window_size, flex_window, warmup_steps, stop_caching_step, steps=30):
        self.total_steps = steps

        state = getattr(model, 'spectrum_state', {})
        state['total_steps'] = steps
        model.spectrum_state = state

        state = {
            # Keyed per conditioning item (see _item_keys) instead of by batch index, so that
            # cond and uncond keep separate histories even when ComfyUI runs them in separate calls.
            "forecasters": {},
            "num_cached": {},
            # Step index: one per model evaluation (one calc_cond_batch), however many
            # model calls ComfyUI splits that evaluation into.
            "cnt": 0,
            "started": False,
            "curr_ws": float(window_size),
            "last_t": None,
            "total_runs": 0,
            "estimated_total_steps": steps,
            # True while sampling runs under our OUTER_SAMPLE wrapper.
            "managed": False,
            # Nesting depth of our CALC_COND_BATCH wrapper.
            "in_eval": 0,
            # (kind, uuid) occurrences already seen in the current step, so that a cond
            # duplicated with the same uuid gets a distinct key even across split calls.
            "seen_in_step": {},
        }
        
        # Remove any lingering hooks from previously bypassed models to clear global memory leaks
        diffusion_model = model.model.diffusion_model
        if hasattr(diffusion_model, "_sp_hooks"):
            for h in diffusion_model._sp_hooks: h.remove()
            diffusion_model._sp_hooks = []
        if hasattr(diffusion_model, "spectrum_hook_handles"):
            for h in diffusion_model.spectrum_hook_handles: h.remove()
            diffusion_model.spectrum_hook_handles = []

        forecast_stream = torch.cuda.Stream() if torch.cuda.is_available() else None

        def _reset():
            state["forecasters"] = {}
            state["num_cached"] = {}
            state["cnt"] = 0
            state["started"] = False
            state["seen_in_step"] = {}
            state["curr_ws"] = float(window_size)
            state["total_runs"] += 1
            print(f"[Spectrum] Detected new pass ({state['total_runs']}) - Reset state")

        def _advance_step():
            # The first evaluation of a pass is step 0; every later one moves to the next step.
            state["seen_in_step"] = {}
            if not state["started"]:
                state["started"] = True
                return
            if state["cnt"] >= warmup_steps:
                state["curr_ws"] += flex_window
            state["cnt"] += 1

        def spectrum_outer_sample_wrapper(executor, *args, **kwargs):
            # Start of a sampling run: reset here instead of guessing from the timestep.
            _reset()
            state["managed"] = True
            try:
                return executor(*args, **kwargs)
            finally:
                # Release forecaster tensors (VRAM) as soon as sampling ends.
                state["managed"] = False
                state["forecasters"] = {}
                state["num_cached"] = {}
                state["seen_in_step"] = {}
                state["last_t"] = None

        def spectrum_calc_cond_batch_wrapper(executor, *args, **kwargs):
            # One model evaluation. ComfyUI may run its conds in several model calls
            # (cond/uncond split under memory pressure, different areas, ...); they all
            # belong to this step. Multi-evaluation samplers (heun, ...) still count each
            # evaluation as a step, as before.
            if state["managed"]:
                _advance_step()
            state["in_eval"] += 1
            try:
                return executor(*args, **kwargs)
            finally:
                state["in_eval"] -= 1

        def _item_keys(c, batch_size):
            # One stable key per batch item: (cond_or_uncond kind, cond uuid, occurrence, index in chunk).
            # The model input is the conds of this call concatenated in cond_or_uncond order.
            to = c.get("transformer_options", {}) if isinstance(c, dict) else {}
            cou = to.get("cond_or_uncond")
            if cou and batch_size % len(cou) == 0:
                uuids = to.get("uuids")
                if not uuids or len(uuids) != len(cou):
                    uuids = [None] * len(cou)
                per = batch_size // len(cou)
                seen = state["seen_in_step"]
                keys = []
                for kind, uid in zip(cou, uuids):
                    occ = seen.get((kind, uid), 0)
                    seen[(kind, uid)] = occ + 1
                    keys.extend((kind, uid, occ, j) for j in range(per))
                return keys
            return [(None, None, 0, i) for i in range(batch_size)]

        def spectrum_unet_wrapper(model_function, kwargs):
            x, timestep, c = kwargs["input"], kwargs["timestep"], kwargs["c"]
            batch_size = x.shape[0]
            t_scalar = timestep[0].item() if isinstance(timestep, torch.Tensor) and timestep.numel() > 0 else float(timestep)

            if not state["managed"]:
                # Fallback when the sampling wrappers did not run (e.g. older ComfyUI):
                # previous behaviour, one call = one step, new pass when the timestep goes up.
                if state["last_t"] is None or t_scalar > state["last_t"]:
                    _reset()
                _advance_step()
            elif state["in_eval"] == 0:
                # Sampling is wrapped but this call bypassed calc_cond_batch (custom code
                # calling the model directly): count it as its own step.
                _advance_step()

            state["last_t"] = t_scalar

            keys = _item_keys(c, batch_size)
            for key in keys:
                if key not in state["forecasters"]:
                    state["forecasters"][key] = Spectrum(
                        cheb_like=ChebyshevForecaster(M=m, K=100, lam=lam, t_max=float(steps)),
                        w=w
                    )
                    state["num_cached"][key] = 0

            do_actual = torch.ones(batch_size, dtype=torch.bool, device=x.device)
            for i in range(batch_size):
                key = keys[i]
                is_micro_final = False
                if stop_caching_step == -1:
                    auto_stop = int(state["estimated_total_steps"] * 0.8)
                    if state["cnt"] >= auto_stop:
                        is_micro_final = True
                elif stop_caching_step > 0 and state["cnt"] >= stop_caching_step:
                    is_micro_final = True
                if state["cnt"] >= warmup_steps and not is_micro_final:
                    # Match harness_port.py: FORCE actual forward if not enough cached points yet
                    if state["forecasters"][key].ready():
                        do_actual[i] = (state["num_cached"][key] + 1) % math.floor(state["curr_ws"]) == 0
                    else:
                        do_actual[i] = True

            # If items of one call disagree, run the real model for all of them: slicing the
            # call's conditioning (ControlNet, transformer_options, ...) per item is not safe.
            if do_actual.any() and not do_actual.all():
                do_actual[:] = True

            real_mask = do_actual
            forecast_mask = ~do_actual

            out = torch.empty_like(x)

            # ====================== REAL STEP: Run full diffusion_model → capture RAW 4D tensor (post final_layer/unpatchify) ======================
            if real_mask.any():
                x_real = x[real_mask]
                timestep_real = timestep[real_mask.to(timestep.device)] if isinstance(timestep, torch.Tensor) and timestep.shape[0] == batch_size else timestep
                c_real = {k: v[real_mask.to(v.device)] if isinstance(v, torch.Tensor) and v.shape[0] == batch_size else v for k, v in c.items()}

                with torch.cuda.stream(torch.cuda.default_stream()):
                    raw_real = model_function(x_real, timestep_real, **c_real)  # ← RAW 4D tensor from diffusion_model

                # ComfyUI's Sampler automatically applies calculate_denoised externally on the UNet's return value
                out[real_mask] = raw_real

                # Update forecaster with the RAW tensor (Spatial Feature)
                real_indices = real_mask.nonzero().squeeze()
                if real_indices.dim() == 0:
                    real_indices = [real_indices.item()]
                else:
                    real_indices = real_indices.tolist()

                for i, idx in enumerate(real_indices):
                    state["forecasters"][keys[idx]].update(state["cnt"], raw_real[i])
                    state["num_cached"][keys[idx]] = 0

                print(f"[Spectrum] Step {state['cnt']}: Real forward (RAW captured) for {real_mask.sum().item()} items")

            # ====================== SKIP STEP: Forecast RAW tensor ======================
            if forecast_mask.any():
                forecast_indices = forecast_mask.nonzero().squeeze()
                if forecast_indices.dim() == 0:
                    forecast_indices = [forecast_indices.item()]
                else:
                    forecast_indices = forecast_indices.tolist()

                out_forecast = torch.empty((len(forecast_indices), *x.shape[1:]), device=x.device, dtype=x.dtype)

                if forecast_stream:
                    with torch.cuda.stream(forecast_stream):
                        for j, i in enumerate(forecast_indices):
                            raw_pred = state["forecasters"][keys[i]].predict(state["cnt"])  # forecasted RAW 4D tensor
                            out_forecast[j] = raw_pred

                        out[forecast_mask] = out_forecast
                        for i in forecast_indices:
                            state["num_cached"][keys[i]] += 1
                    torch.cuda.current_stream().wait_stream(forecast_stream)
                else:
                    # CPU fallback
                    for j, i in enumerate(forecast_indices):
                        raw_pred = state["forecasters"][keys[i]].predict(state["cnt"])
                        out_forecast[j] = raw_pred

                    out[forecast_mask] = out_forecast
                    for i in forecast_indices:
                        state["num_cached"][keys[i]] += 1

                print(f"[Spectrum] Step {state['cnt']}: Forecast (RAW predicted) for {forecast_mask.sum().item()} items")

            return out

        new_model = model.clone()
        
        # SAFEGUARD: Deepcopy model_options to prevent the wrapper from permanently
        # mutating the globally cached CheckpointLoader model in memory.
        import copy
        if hasattr(model, 'model_options'):
            new_model.model_options = copy.deepcopy(model.model_options)
            
        new_model.set_model_unet_function_wrapper(spectrum_unet_wrapper)
        if WrappersMP is not None and hasattr(new_model, "add_wrapper_with_key"):
            # Replace (not stack) wrappers when patching a model that was already patched.
            new_model.remove_wrappers_with_key(WrappersMP.OUTER_SAMPLE, "spectrum")
            new_model.remove_wrappers_with_key(WrappersMP.CALC_COND_BATCH, "spectrum")
            new_model.add_wrapper_with_key(WrappersMP.OUTER_SAMPLE, "spectrum", spectrum_outer_sample_wrapper)
            new_model.add_wrapper_with_key(WrappersMP.CALC_COND_BATCH, "spectrum", spectrum_calc_cond_batch_wrapper)
        return (new_model,)

NODE_CLASS_MAPPINGS = {"SpectrumSDXL": SpectrumSDXL }
NODE_DISPLAY_NAME_MAPPINGS = {"SpectrumSDXL": "Spectrum Adaptive Forecaster (Agnostic)"}