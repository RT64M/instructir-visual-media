"""InstructIR experiment: does the instruction have to be precise, or merely correct?

The released checkpoint conditions one shared restoration network on a continuous,
L2-normalised text embedding (``LMHead`` returns ``(embd, deg_pred)`` and the image
network applies ``sigmoid`` gating to ``embd``). The seven-way ``deg_pred`` output is
an auxiliary training signal and is discarded at inference, so this study never
describes the model as routing to one of seven restoration heads. ``deg_pred`` is
still recorded, but only as a descriptive probe of where a prompt lands.

The design compares four arms under one forward pass each, so no arm is favoured by
extra computation:

* ``passthrough``  - the degraded input itself, the reference for "did the model help".
* ``generic``      - a fixed instruction that names no degradation.
* ``detector``     - the intervention: a no-reference degradation detector, with
  thresholds fitted on development images disjoint from the formal set, selects the
  instruction automatically.
* ``oracle``       - the instruction matching the degradation actually applied, an
  upper bound the detector is measured against.

A prompt-by-condition matrix over three prompt families is recorded separately, so
the claim that mismatch (not imprecision) drives failure is checked directly.
"""

from __future__ import annotations

import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageEnhance, ImageFilter
from skimage import data
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from ..runtime import DEFAULT_SEED, ROOT, choose_device, clone_repo, output_dir, seed_everything, write_metadata
from .common import finalize


GENERIC_PROMPT = "Please improve this image while preserving its content."

# Three prompt families per degradation: a technical instruction, a colloquial one
# taken from the authors' own demo examples, and the shared degradation-neutral
# request. The families let wording precision and semantic content vary separately.
PROMPT_FAMILIES = {
    "noise": {
        "technical": "Remove the fine Gaussian noise while preserving edges and natural texture.",
        "colloquial": "can you remove the tiny dots in the image? it is very unpleasant",
    },
    "blur": {
        "technical": "Deblur this photograph and recover sharp edges without changing its content.",
        "colloquial": "I took this photo while I was running, can you stabilize the image? it is too blurry",
    },
    "light": {
        "technical": "Brighten this underexposed photograph and restore natural contrast and colour.",
        "colloquial": "my image is too dark, I cannot see anything, can you fix it?",
    },
}

# The instruction that matches each condition. Mixed degradation has no single
# matching instruction; the low-light family is designated because attenuated
# exposure dominates the mixed corruption. That choice is fixed in advance.
CONDITION_TO_FAMILY = {
    "gaussian_noise": "noise",
    "gaussian_blur": "blur",
    "low_light": "light",
    "mixed": "light",
}

CONDITIONS = ("gaussian_noise", "gaussian_blur", "low_light", "mixed")

# Auxiliary-classifier task identifiers from the authors' datasets.py DEG_MAP.
# Recorded as a probe only; the restoration path does not consume them.
TASK_NAMES = {
    0: "denoising", 1: "deblurring", 2: "deraining", 3: "dehazing",
    4: "low-light", 5: "super-resolution", 6: "enhancement",
}

# Detector thresholds. Fitted on the development images below and then frozen;
# they are never refitted against the formal images or against any PSNR value.
DETECTOR_THRESHOLDS = {"dark_mean": 0.256469, "noise_sigma": 0.030335, "blur_energy": 0.126192}


def _prepare(source: np.ndarray, name: str):
    image = Image.fromarray(source).convert("RGB")
    image.thumbnail((256, 256), Image.Resampling.LANCZOS)
    width = image.width - image.width % 16
    height = image.height - image.height % 16
    return name, image.crop((0, 0, width, height))


def natural_images(limit: int):
    """Formal evaluation images."""
    sources = [data.astronaut(), data.coffee(), data.chelsea(), data.rocket(), data.hubble_deep_field()]
    return [_prepare(source, f"skimage_{index}") for index, source in enumerate(sources[:limit])]


def development_images():
    """Images used only to fit detector thresholds. Disjoint from natural_images."""
    sources = [data.cat(), data.immunohistochemistry(), data.retina()]
    return [_prepare(source, f"dev_{index}") for index, source in enumerate(sources)]


def degrade(image: Image.Image, condition: str, seed: int) -> Image.Image:
    array = np.asarray(image, dtype=np.float32) / 255.0
    rng = np.random.default_rng(seed)
    if condition in {"gaussian_noise", "mixed"}:
        array = np.clip(array + rng.normal(0.0, 25.0 / 255.0, array.shape), 0.0, 1.0)
    result = Image.fromarray(np.uint8(array * 255))
    if condition in {"gaussian_blur", "mixed"}:
        result = result.filter(ImageFilter.GaussianBlur(2.2))
    if condition in {"low_light", "mixed"}:
        result = ImageEnhance.Brightness(result).enhance(0.25)
    return result


def image_statistics(image: Image.Image) -> dict[str, float]:
    """No-reference statistics. Uses only the degraded input, never a clean reference."""
    grey = np.asarray(image.convert("L"), dtype=np.float32) / 255.0
    # Immerkaer's fast noise estimator: response of a Laplacian-like kernel whose
    # output is dominated by high-frequency noise rather than by scene structure.
    kernel = np.array([[1.0, -2.0, 1.0], [-2.0, 4.0, -2.0], [1.0, -2.0, 1.0]])
    view = np.lib.stride_tricks.sliding_window_view(grey, kernel.shape)
    response = np.abs((view * kernel).sum(axis=(-2, -1)))
    sigma = float(response.mean() * np.sqrt(np.pi / 2.0) / 6.0)
    # Normalised Laplacian energy: falls when high-frequency detail is smoothed away.
    laplacian = np.array([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]])
    energy = float(((view * laplacian).sum(axis=(-2, -1)) ** 2).mean())
    mean_luminance = float(grey.mean())
    return {
        "mean_luminance": mean_luminance,
        "noise_sigma": sigma,
        # Dark images have little absolute contrast, so blur energy is read relative
        # to the image's own exposure instead of on an absolute scale.
        "blur_energy": energy / max(mean_luminance, 1e-3) ** 2,
    }


def detect_family(image: Image.Image, thresholds: dict[str, float] | None = None) -> str:
    """Pick an instruction family from the degraded input alone."""
    thresholds = thresholds or DETECTOR_THRESHOLDS
    statistics = image_statistics(image)
    if statistics["mean_luminance"] < thresholds["dark_mean"]:
        return "light"
    if statistics["noise_sigma"] > thresholds["noise_sigma"]:
        return "noise"
    if statistics["blur_energy"] < thresholds["blur_energy"]:
        return "blur"
    return "light"


def fit_detector_thresholds(seed: int = DEFAULT_SEED) -> tuple[dict[str, float], pd.DataFrame]:
    """Fit thresholds on development images by separating condition statistics.

    Each threshold is the midpoint between the two condition groups it must
    separate. No formal image and no PSNR value participates.
    """
    rows = []
    for index, (sample_id, reference) in enumerate(development_images()):
        for condition in CONDITIONS:
            degraded = degrade(reference, condition, seed + 900 + index)
            rows.append({"sample_id": sample_id, "condition": condition, **image_statistics(degraded)})
    frame = pd.DataFrame(rows)
    dark = frame[frame.condition.isin(["low_light", "mixed"])]
    bright = frame[~frame.condition.isin(["low_light", "mixed"])]
    noisy = frame[frame.condition == "gaussian_noise"]
    blurred = frame[frame.condition == "gaussian_blur"]
    thresholds = {
        "dark_mean": float((dark.mean_luminance.max() + bright.mean_luminance.min()) / 2),
        "noise_sigma": float((blurred.noise_sigma.max() + noisy.noise_sigma.min()) / 2),
        "blur_energy": float((blurred.blur_energy.max() + noisy.blur_energy.min()) / 2),
    }
    return thresholds, frame


def rule_order_ablation(details: pd.DataFrame, thresholds: dict[str, float]) -> pd.DataFrame:
    """POST HOC. Accuracy of every rule ordering, recomputed on the evaluation set.

    The frozen formal rule is ``light -> noise -> blur``. This table is a diagnostic
    computed after the formal result was recorded; the alternatives were not
    pre-registered and their accuracies are not results.
    """
    import itertools

    def apply(row, order):
        for test in order:
            if test == "light" and row.stat_mean_luminance < thresholds["dark_mean"]:
                return "light"
            if test == "noise" and row.stat_noise_sigma > thresholds["noise_sigma"]:
                return "noise"
            if test == "blur" and row.stat_blur_energy < thresholds["blur_energy"]:
                return "blur"
        return "light"

    rows = []
    for order in itertools.permutations(["light", "noise", "blur"]):
        predicted = details.apply(lambda row: apply(row, order), axis=1)
        rows.append({"rule_order": " -> ".join(order),
                     "is_frozen_formal_rule": order == ("light", "noise", "blur"),
                     "accuracy": float((predicted == details.oracle_family).mean())})
    return pd.DataFrame(rows).sort_values("accuracy", ascending=False)


class InstructIRPredictor:
    def __init__(self, device):
        repo = clone_repo("https://github.com/mv-lab/InstructIR.git", ROOT / "data" / "external" / "InstructIR")
        sys.path.insert(0, str(repo))
        from models import instructir as model_module
        from text.models import LMHead, LanguageModel

        self.device = device
        self.model = model_module.create_model(
            input_channels=3, width=32, enc_blks=[2, 2, 4, 8], middle_blk_num=4,
            dec_blks=[2, 2, 2, 2], txtdim=256,
        ).to(device).eval()
        state = torch.load(repo / "models" / "im_instructir-7d.pt", map_location="cpu", weights_only=True)
        self.model.load_state_dict(state, strict=True)
        self.language = LanguageModel(model="TaylorAI/bge-micro-v2").eval()
        self.head = LMHead(embedding_dim=384, hidden_dim=256, num_classes=7).eval()
        head_state = torch.load(repo / "models" / "lm_instructir-7d.pt", map_location="cpu", weights_only=True)
        self.head.load_state_dict(head_state, strict=True)

    def __call__(self, image: Image.Image, prompt: str) -> Image.Image:
        array = np.asarray(image, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(array).permute(2, 0, 1)[None].to(self.device)
        with torch.inference_mode():
            # embd is the continuous conditioning vector; deg_pred is discarded here
            # exactly as in the authors' inference code.
            embedding, _ = self.head(self.language(prompt))
            restored = self.model(tensor, embedding.to(self.device))[0]
        result = restored.permute(1, 2, 0).clamp(0, 1).float().cpu().numpy()
        return Image.fromarray(np.uint8(result * 255))

    def probe(self, prompt: str) -> tuple[int, float]:
        """Auxiliary-classifier argmax for a prompt. Descriptive only."""
        with torch.inference_mode():
            _, logits = self.head(self.language(prompt))
            probabilities = logits.softmax(-1)[0]
        task = int(probabilities.argmax())
        return task, float(probabilities[task])


class ClassicalFallback:
    def __call__(self, image: Image.Image, prompt: str) -> Image.Image:
        lower = prompt.lower()
        result = image
        if "bright" in lower or "underexposed" in lower or "dark" in lower:
            result = ImageEnhance.Brightness(result).enhance(3.2)
            result = ImageEnhance.Contrast(result).enhance(1.10)
        if "noise" in lower or "dots" in lower:
            result = result.filter(ImageFilter.MedianFilter(3))
        if "deblur" in lower or "sharp" in lower or "blurry" in lower:
            result = result.filter(ImageFilter.UnsharpMask(radius=2.0, percent=145, threshold=3))
        if "improve" in lower:
            result = result.filter(ImageFilter.SMOOTH)
        return result


def scores(reference: Image.Image, prediction: Image.Image):
    target = np.asarray(reference, dtype=np.float32) / 255.0
    value = np.asarray(prediction.resize(reference.size), dtype=np.float32) / 255.0
    return (
        float(peak_signal_noise_ratio(target, value, data_range=1.0)),
        float(structural_similarity(target, value, channel_axis=2, data_range=1.0)),
    )


def run(samples: int | None = None, force_fallback: bool = False):
    samples = min(samples or 5, 5)
    seed_everything()
    output = output_dir("05_instructir")
    device = choose_device()
    mode, fallback_reason = "public_checkpoint", None
    try:
        if force_fallback:
            raise RuntimeError("forced fallback")
        predictor = InstructIRPredictor(device)
        model_name = "mv-lab/InstructIR im_instructir-7d + TaylorAI/bge-micro-v2"
    except Exception as error:
        mode = "restricted_fallback_classical_restoration"
        fallback_reason = f"{type(error).__name__}: {error}"
        predictor = ClassicalFallback()
        model_name = "deterministic PIL restoration operators"

    fitted_thresholds, development = fit_detector_thresholds()
    development.to_csv(output / "detector_development.csv", index=False)

    records, details, matrix, examples = [], [], [], []
    for index, (sample_id, reference) in enumerate(natural_images(samples)):
        for condition in CONDITIONS:
            degraded = degrade(reference, condition, DEFAULT_SEED + index)
            oracle_family = CONDITION_TO_FAMILY[condition]
            detected_family = detect_family(degraded, DETECTOR_THRESHOLDS)

            # Every arm below is exactly one forward pass of the same checkpoint.
            arms = {
                "passthrough": degraded,
                "generic": predictor(degraded, GENERIC_PROMPT),
                "detector": predictor(degraded, PROMPT_FAMILIES[detected_family]["technical"]),
                "oracle": predictor(degraded, PROMPT_FAMILIES[oracle_family]["technical"]),
            }
            measured = {name: scores(reference, image) for name, image in arms.items()}

            records.append({"sample_id": sample_id, "condition": condition,
                            "baseline_value": measured["generic"][0],
                            "improvement_value": measured["detector"][0]})
            details.append({
                "sample_id": sample_id, "condition": condition,
                "detected_family": detected_family, "oracle_family": oracle_family,
                "detector_correct": bool(detected_family == oracle_family),
                **{f"{name}_psnr": value[0] for name, value in measured.items()},
                **{f"{name}_ssim": value[1] for name, value in measured.items()},
                **{f"{name}_gain_over_passthrough": value[0] - measured["passthrough"][0]
                   for name, value in measured.items() if name != "passthrough"},
                "forward_passes": 1,
                **{f"stat_{key}": value for key, value in image_statistics(degraded).items()},
            })

            # Prompt-by-condition matrix: every family and wording on every condition.
            for family, wordings in PROMPT_FAMILIES.items():
                for wording, prompt in wordings.items():
                    psnr, ssim = scores(reference, predictor(degraded, prompt))
                    matrix.append({"sample_id": sample_id, "condition": condition,
                                   "family": family, "wording": wording,
                                   "matches_condition": bool(family == oracle_family),
                                   "psnr": psnr, "ssim": ssim,
                                   "gain_over_passthrough": psnr - measured["passthrough"][0]})
            matrix.append({"sample_id": sample_id, "condition": condition,
                           "family": "neutral", "wording": "generic",
                           "matches_condition": False,
                           "psnr": measured["generic"][0], "ssim": measured["generic"][1],
                           "gain_over_passthrough": measured["generic"][0] - measured["passthrough"][0]})

            examples.append((reference, degraded, arms["generic"], arms["detector"], condition,
                             measured["generic"][0], measured["detector"][0], detected_family))

    detail_frame = pd.DataFrame(details)
    detail_frame.to_csv(output / "restoration_metrics.csv", index=False)
    matrix_frame = pd.DataFrame(matrix)
    matrix_frame.to_csv(output / "prompt_condition_matrix.csv", index=False)
    rule_order_ablation(detail_frame, DETECTOR_THRESHOLDS).to_csv(
        output / "detector_rule_ablation.csv", index=False)

    if hasattr(predictor, "probe"):
        probes = [{"family": "neutral", "wording": "generic", "prompt": GENERIC_PROMPT}]
        probes += [{"family": family, "wording": wording, "prompt": prompt}
                   for family, wordings in PROMPT_FAMILIES.items() for wording, prompt in wordings.items()]
        for entry in probes:
            task, probability = predictor.probe(entry["prompt"])
            entry.update({"aux_task_id": task, "aux_task": TASK_NAMES[task], "aux_probability": probability})
        pd.DataFrame(probes).to_csv(output / "prompt_probe.csv", index=False)

    summary = finalize(pd.DataFrame(records), output, metric="PSNR (dB)", higher_is_better=True, short="InstructIR")

    ordered = sorted(examples, key=lambda item: item[6] - item[5])
    fig, axes = plt.subplots(2, 4, figsize=(11.2, 5.9), layout="constrained")
    for row, item in enumerate([ordered[0], ordered[-1]]):
        reference, degraded, generic, detector, condition, before, after, family = item
        panels = ((reference, "Reference"), (degraded, "Degraded"),
                  (generic, "Generic prompt"), (detector, f"Detector prompt ({family})"))
        for column, (image, label) in enumerate(panels):
            axes[row, column].imshow(image)
            title = f"{label}\n{condition}: {before:.2f} -> {after:.2f} dB" if column == 0 else label
            axes[row, column].set_title(title, fontsize=8)
            axes[row, column].axis("off")
    fig.suptitle("Detector-selected instruction: weakest and strongest paired changes")
    fig.savefig(output / "failure_panel.png", dpi=180)
    plt.close(fig)

    write_metadata("05_instructir", mode, str(device), samples, fallback_reason=fallback_reason,
                   extra={"model": model_name,
                          "dataset": "scikit-image natural-image sample suite",
                          "detector_thresholds": DETECTOR_THRESHOLDS,
                          "detector_thresholds_refitted_on_development": fitted_thresholds,
                          "detector_accuracy": float(detail_frame.detector_correct.mean()),
                          "forward_passes_per_arm": 1})
    return summary
