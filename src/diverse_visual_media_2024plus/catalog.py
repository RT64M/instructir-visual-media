"""Verified paper metadata and task-specific experiment declarations."""

from __future__ import annotations


STUDIES = {
    "05_instructir": {
        "short": "InstructIR",
        "task": "Instruction-guided image restoration",
        "title": "InstructIR: High-Quality Image Restoration Following Human Instructions",
        "authors": "M. V. Conde, G. Geigle, and R. Timofte",
        "venue": "ECCV 2024 main track",
        "doi": "10.1007/978-3-031-72764-1_1",
        "paper": "https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/5238_ECCV_2024_paper.php",
        "code": "https://github.com/mv-lab/InstructIR",
        "dataset": "scikit-image natural-image sample suite",
        "conditions": "Gaussian noise, blur, low light, mixed degradation",
        "metric": "PSNR and SSIM",
        "question": "Does InstructIR fail because instructions are imprecise, or because the instruction does not match the degradation actually present?",
        "failure": "Vague instructions under-specify the desired operation, so restoration quality should degrade as the instruction becomes less precise.",
        "intervention": "A no-reference degradation detector, with thresholds fitted on disjoint development images, selects the instruction automatically; every arm uses exactly one forward pass.",
        "boundary": "The local study runs the authors' architecture and released weights on a controlled sample suite. The detector is a course intervention outside the published InstructIR method.",
    },
}
