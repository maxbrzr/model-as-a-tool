"""One adapter per foundation-model library. Each is imported only inside its own worker image.

Every adapter maps the model's native quantile grid onto the requested quantiles by
linear interpolation. Requested levels outside the native grid are clamped to its edges
and reported as ``clamped`` (e.g. 0.01/0.99 from a model that only predicts 0.1..0.9),
so the caller knows such bands are too narrow.
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np

DEVICE = os.environ.get("MAT_DEVICE", "cpu")


def map_quantiles(native_levels, native_values, requested) -> tuple[np.ndarray, list[float]]:
    """native_values: (len(native_levels), horizon) -> (len(requested), horizon), non-crossing."""
    lv = np.asarray(native_levels, dtype=float)
    nv = np.sort(np.asarray(native_values, dtype=float), axis=0)
    order = np.argsort(lv)
    lv, nv = lv[order], nv[order]
    out = np.stack([np.array([np.interp(q, lv, nv[:, t]) for t in range(nv.shape[1])]) for q in requested])
    clamped = [q for q in requested if q < lv[0] - 1e-9 or q > lv[-1] + 1e-9]
    return np.sort(out, axis=0), clamped


def _np(x) -> np.ndarray:
    return x.detach().cpu().float().numpy() if hasattr(x, "detach") else np.asarray(x, dtype=float)


class Adapter:
    name = ""
    model_id = ""
    license = ""
    commercial_use = True
    supports_past_covariates = False
    supports_future_covariates = False
    supports_embed = False
    supports_forecast = True
    supports_reconstruct = False
    supports_tabular = False
    native_quantiles: list[float] = []
    note = ""

    def __init__(self):
        self.model: Any = None

    def info(self) -> dict:
        return {"model": self.name, "model_id": self.model_id, "license": self.license,
                "commercial_use": self.commercial_use, "native_quantiles": self.native_quantiles,
                "past_covariates": self.supports_past_covariates,
                "future_covariates": self.supports_future_covariates,
                "embeddings": self.supports_embed, "forecast": self.supports_forecast,
                "reconstruct": self.supports_reconstruct, "tabular": self.supports_tabular,
                "device": DEVICE, "note": self.note,
                "loaded": self.model is not None}

    def load(self) -> None:
        raise NotImplementedError

    def ensure(self):
        if self.model is None:
            self.load()
        return self.model

    def predict(self, ctx, horizon, quantiles, past, future):
        """Return (values[len(quantiles), horizon], clamped_quantiles, covariate_names_used)."""
        raise NotImplementedError

    def embed(self, windows) -> np.ndarray:
        raise NotImplementedError


class Chronos2(Adapter):
    name = "chronos2"
    model_id = os.environ.get("CHRONOS_MODEL", "amazon/chronos-2")
    license = "Apache-2.0"
    supports_past_covariates = supports_future_covariates = supports_embed = True

    def load(self):
        from chronos import BaseChronosPipeline

        self.model = BaseChronosPipeline.from_pretrained(self.model_id, device_map=DEVICE)
        self.native_quantiles = [float(q) for q in self.model.quantiles]

    def predict(self, ctx, horizon, quantiles, past, future):
        pipe = self.ensure()
        item: dict = {"target": ctx}
        if past:
            item["past_covariates"] = past
        if future:
            item["future_covariates"] = future
        qs, _ = pipe.predict_quantiles([item], prediction_length=horizon, quantile_levels=self.native_quantiles)
        arr = _np(qs[0]).reshape(-1, horizon, len(self.native_quantiles))[0]  # first target variate
        values, clamped = map_quantiles(self.native_quantiles, arr.T, quantiles)
        return values, clamped, sorted(past)

    def embed(self, windows):
        pipe = self.ensure()
        embs, _ = pipe.embed([np.asarray(w, dtype=np.float32) for w in windows])
        # each: (n_variates, n_tokens, d) -> mean over tokens of the first variate
        return np.stack([_np(e).reshape(-1, *_np(e).shape[-2:])[0].mean(axis=0) for e in embs])


class TimesFM25(Adapter):
    name = "timesfm25"
    model_id = "google/timesfm-2.5-200m-pytorch"
    license = "Apache-2.0"
    native_quantiles = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    note = "Covariates need TimesFM's JAX path; not used here."
    max_context, max_horizon = 4096, 1024

    def load(self):
        import timesfm

        m = timesfm.TimesFM_2p5_200M_torch.from_pretrained(self.model_id)
        m.compile(timesfm.ForecastConfig(max_context=self.max_context, max_horizon=self.max_horizon,
                                         normalize_inputs=True, use_continuous_quantile_head=True,
                                         force_flip_invariance=True, infer_is_positive=False,
                                         fix_quantile_crossing=True))
        self.model = m

    def predict(self, ctx, horizon, quantiles, past, future):
        m = self.ensure()
        if horizon > self.max_horizon:
            raise ValueError(f"timesfm25 horizon is limited to {self.max_horizon}")
        _, qf = m.forecast(horizon=horizon, inputs=[np.asarray(ctx[-self.max_context:], dtype=np.float32)])
        arr = _np(qf)[0][:, 1:]  # (horizon, 10): mean, then q0.1..q0.9
        values, clamped = map_quantiles(self.native_quantiles, arr.T, quantiles)
        return values, clamped, []


NINE = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def _known(past: dict, future: dict) -> tuple[list[str], list[str]]:
    """Split covariates into past-only and known-ahead (those with future values)."""
    known = sorted(future)
    return [k for k in sorted(past) if k not in future], known


class TiRex2(Adapter):
    name = "tirex2"
    model_id = "NX-AI/TiRex-2"
    license = "Apache-2.0"
    supports_past_covariates = supports_future_covariates = True
    native_quantiles = NINE

    def load(self):
        from tirex2 import load_model

        self.model = load_model(self.model_id, device=DEVICE)

    def predict(self, ctx, horizon, quantiles, past, future):
        import torch
        from tirex2 import TimeseriesType

        m = self.ensure()
        past_only, known = _known(past, future)
        pc = torch.tensor(np.stack([past[k] for k in past_only])) if past_only else None
        fc = (torch.tensor(np.stack([np.concatenate([past[k], future[k]]) for k in known]))
              if known else None)
        ts = TimeseriesType(target=torch.tensor(ctx).unsqueeze(0), past_covariates=pc, future_covariates=fc)
        arr = np.asarray(m.forecast([ts], prediction_length=horizon, output_type="numpy")[0])[0]  # (9, H)
        values, clamped = map_quantiles(self.native_quantiles, arr, quantiles)
        return values, clamped, past_only + known


class Toto2(Adapter):
    name = "toto2"
    model_id = os.environ.get("TOTO_MODEL", "Datadog/Toto-2.0-22m")
    license = "Apache-2.0"
    native_quantiles = NINE
    note = "Univariate/multivariate targets; no exogenous covariates."

    def load(self):
        import torch
        from toto2 import Toto2Model

        self.model = Toto2Model.from_pretrained(self.model_id).to(torch.device(DEVICE)).eval()

    def predict(self, ctx, horizon, quantiles, past, future):
        import torch

        m = self.ensure()
        y = np.asarray(ctx, dtype=np.float32)
        # context length must be a multiple of the patch size: left-pad, masked as missing
        patch = int(getattr(getattr(m, "config", None), "patch_size", 32) or 32)
        pad = (-len(y)) % patch
        y = np.concatenate([np.full(pad, np.nan, dtype=np.float32), y])
        target = torch.tensor(np.nan_to_num(y, nan=float(np.nanmean(y)))).reshape(1, 1, -1).to(DEVICE)
        mask = torch.tensor(~np.isnan(y)).reshape(1, 1, -1).to(DEVICE)
        sid = torch.zeros(1, 1, dtype=torch.long, device=DEVICE)
        with torch.no_grad():
            q = m.forecast({"target": target, "target_mask": mask, "series_ids": sid}, horizon=horizon,
                           decode_block_size=768, has_missing_values=bool(np.isnan(y).any()))
        h_out = _np(q).shape[-1]
        if h_out < horizon:
            raise ValueError(f"toto2 returned {h_out} steps for horizon {horizon}")
        arr = _np(q)[:, 0, 0, :horizon]  # (9, H)
        values, clamped = map_quantiles(self.native_quantiles, arr, quantiles)
        return values, clamped, []


class Timestral(Adapter):
    name = "timestral"
    model_id = os.environ.get("TIMESTRAL_MODEL", "mistralai/Timestral-28M")
    license = "Mistral modified MIT (free below a revenue threshold)"
    commercial_use = False  # restricted: hidden when MAT_ALLOW_RESTRICTED=0
    supports_past_covariates = supports_future_covariates = True
    native_quantiles = [0.01, 0.05] + [round(0.1 + 0.05 * i, 2) for i in range(17)] + [0.95, 0.99]

    def load(self):
        from timestral import TimestralForecaster

        self.model = TimestralForecaster.from_pretrained(self.model_id, device=DEVICE)

    def predict(self, ctx, horizon, quantiles, past, future):
        m = self.ensure()
        past_only, known = _known(past, future)
        kw = {}
        if past_only:
            kw["past_covariates"] = np.stack([past[k] for k in past_only])[None]
        if known:
            kw["known_covariates"] = np.stack([np.concatenate([past[k], future[k]]) for k in known])[None]
        fc = m.forecast(np.asarray(ctx, dtype=np.float32), prediction_length=horizon, clip_nonnegative=False,
                        **kw)
        arr = _np(fc.quantiles).reshape(-1, horizon, len(self.native_quantiles))[0]  # (H, 21)
        values, clamped = map_quantiles(self.native_quantiles, arr.T, quantiles)
        return values, clamped, past_only + known


class TabPFN(Adapter):
    name = "tabpfn"
    model_id = "Prior-Labs/TabPFN-v2 (tabpfn 2.0.9)"
    license = "Prior Labs License 1.1 (Apache-2.0 + attribution: show 'Built with PriorLabs-TabPFN')"
    supports_tabular = True
    supports_past_covariates = supports_future_covariates = True
    native_quantiles = NINE
    note = ("Foundation model for small tables: soft sensor, optimisation, classification. Forecasts regress "
            "the value on time and known-future covariates (as TabPFN-TS); no trend or season without them. "
            "v2 only: later TabPFN weights are non-commercial.")
    MAX_TRAIN = 1000 if DEVICE == "cpu" else 10_000  # TabPFN refuses more than 1000 rows on CPU

    def load(self):
        from tabpfn import TabPFNClassifier, TabPFNRegressor

        self.model = {"reg": TabPFNRegressor(device=DEVICE, random_state=0),
                      "clf": TabPFNClassifier(device=DEVICE, random_state=0)}
        x = np.random.default_rng(0).normal(size=(20, 2))  # download both checkpoints now
        self.model["reg"].fit(x, x[:, 0]).predict(x[:2])
        self.model["clf"].fit(x, (x[:, 0] > 0).astype(int)).predict(x[:2])

    def tabular(self, task, X_train, y_train, X_test, quantiles):
        m = self.ensure()
        if len(X_train) > self.MAX_TRAIN:  # keep the most recent rows: for forecasts the latest matter most
            keep = np.arange(len(X_train) - self.MAX_TRAIN, len(X_train))
            X_train, y_train = X_train[keep], y_train[keep]
        if task == "classification":
            c = m["clf"].fit(X_train, np.asarray(y_train).astype(str))
            return {"classes": [str(k) for k in c.classes_], "probabilities": c.predict_proba(X_test).tolist()}
        r = m["reg"].fit(X_train, np.asarray(y_train, dtype=float))
        out = r.predict(X_test, output_type="quantiles", quantiles=list(quantiles))
        return {"quantiles": {str(float(q)): np.asarray(v, dtype=float).tolist() for q, v in zip(quantiles, out)}}

    def predict(self, ctx, horizon, quantiles, past, future):
        n = len(ctx)
        known = sorted(future)
        t = np.arange(n + horizon, dtype=float)
        X = np.column_stack([t] + [np.concatenate([past[k], future[k]]) for k in known])
        ok = ~np.isnan(ctx)
        out = self.tabular("regression", X[:n][ok], np.asarray(ctx)[ok], X[n:], NINE)
        arr = np.array([out["quantiles"][str(q)] for q in NINE])
        values, clamped = map_quantiles(NINE, arr, quantiles)
        return values, clamped, known


def _pad512(w: np.ndarray, length: int = 512) -> tuple[np.ndarray, np.ndarray, int]:
    """Last `length` points, left-padded with zeros; returns (values, observed 0/1, pad)."""
    w = np.asarray(w, dtype=np.float32)[-length:]
    pad = length - len(w)
    return np.r_[np.zeros(pad, np.float32), np.nan_to_num(w)], np.r_[np.zeros(pad), np.ones(len(w))], pad


class Moment(Adapter):
    name = "moment"
    model_id = os.environ.get("MOMENT_MODEL", "AutonLab/MOMENT-1-large")
    license = "MIT"
    supports_forecast = False
    supports_reconstruct = supports_embed = True
    note = "Reconstruction (gaps, anomalies) and embeddings over 512-point windows; no zero-shot forecasts."

    def load(self):
        from momentfm import MOMENTPipeline

        m = MOMENTPipeline.from_pretrained(self.model_id, model_kwargs={"task_name": "reconstruction"})
        m.init()
        self.model = m.to(DEVICE).eval()

    def _batch(self, windows, masks=None):
        import torch

        xs, ims, ms, pads = [], [], [], []
        for k, w in enumerate(windows):
            x, im, pad = _pad512(w)
            hidden = np.r_[np.zeros(pad, bool), np.asarray(masks[k], bool)[-(512 - pad):]] if masks is not None \
                else np.zeros(512, bool)
            xs.append(x); ims.append(im); ms.append(im * (~hidden)); pads.append(pad)
        t = lambda a: torch.tensor(np.asarray(a, dtype=np.float32)).to(DEVICE)  # noqa: E731
        return t(xs)[:, None, :], t(ims), t(ms), pads

    def reconstruct(self, windows, masks):
        import torch

        m = self.ensure()
        out = []
        for s in range(0, len(windows), 32):
            x, im, mk, pads = self._batch(windows[s: s + 32], masks[s: s + 32])
            with torch.no_grad():
                rec = _np(m(x_enc=x, input_mask=im, mask=mk).reconstruction)[:, 0, :]
            out += [r[p:] for r, p in zip(rec, pads)]
        return out

    def embed(self, windows):
        import torch

        m = self.ensure()
        out = []
        for s in range(0, len(windows), 32):
            x, im, _, _ = self._batch(windows[s: s + 32])
            with torch.no_grad():
                out.append(_np(m.embed(x_enc=x, input_mask=im, reduction="mean").embeddings))
        return np.concatenate(out, axis=0)


class TSPulse(Adapter):
    name = "tspulse"
    model_id = "ibm-granite/granite-timeseries-tspulse-r1"
    revision = os.environ.get("TSPULSE_REVISION", "tspulse-hybrid-dualhead-512-p8-r1")
    license = "Apache-2.0"
    supports_forecast = False
    supports_reconstruct = supports_embed = True
    note = "Reconstruction (gaps, anomalies) and embeddings over 512-point windows; no forecasts here."

    def load(self):
        from tsfm_public.models.tspulse import TSPulseForReconstruction

        self.model = TSPulseForReconstruction.from_pretrained(
            self.model_id, revision=self.revision, num_input_channels=1, mask_type="user").to(DEVICE).eval()

    def _run(self, windows, masks=None):
        import torch

        m = self.ensure()
        xs, obs, pads = [], [], []
        for k, w in enumerate(windows):
            x, im, pad = _pad512(w)
            hidden = np.r_[np.zeros(pad, bool), np.asarray(masks[k], bool)[-(512 - pad):]] if masks is not None \
                else np.zeros(512, bool)
            # padding counts as missing too, so the scaler ignores it
            o = (im > 0) & ~hidden
            x = np.where(o, x, 0.0)
            xs.append(x); obs.append(o); pads.append(pad)
        t = lambda a: torch.tensor(np.asarray(a, dtype=np.float32))[..., None].to(DEVICE)  # noqa: E731
        with torch.no_grad():
            return m(past_values=t(xs), past_observed_mask=t(obs), return_loss=False), pads

    def reconstruct(self, windows, masks):
        out = []
        for s in range(0, len(windows), 32):
            o, pads = self._run(windows[s: s + 32], masks[s: s + 32])
            rec = _np(o.reconstruction_outputs)[:, :, 0]
            out += [r[p:] for r, p in zip(rec, pads)]
        return out

    def embed(self, windows):
        m = self.ensure()
        R = int(getattr(m.config, "patch_register_tokens", 0) or 0)
        out = []
        for s in range(0, len(windows), 32):
            o, _ = self._run(windows[s: s + 32])
            h = _np(o.backbone_hidden_state)
            h = h.reshape(len(h), -1, h.shape[-1])  # (batch, tokens, d); one channel
            h = h[:, -R:, :] if R else h.mean(axis=1, keepdims=True)  # register tokens summarise the window
            out.append(h.reshape(len(h), -1))
        return np.concatenate(out, axis=0)


ADAPTERS: dict[str, type[Adapter]] = {"chronos2": Chronos2, "timesfm25": TimesFM25, "tirex2": TiRex2,
                                      "toto2": Toto2, "timestral": Timestral, "tabpfn": TabPFN,
                                      "moment": Moment, "tspulse": TSPulse}


def get_adapter(name: str) -> Adapter:
    if name not in ADAPTERS:
        raise KeyError(f"Unknown WORKER_MODEL {name!r}; choose from {sorted(ADAPTERS)}")
    return ADAPTERS[name]()
