# ICARS 2027 – Abstract submission

- **Session:** S2. SAR Remote Sensing and Multi-Sensor Data Integration
- **Contribution type:** Poster presentation
- **Author:** Carlos Henrique de Moura Silva – Serpro, São Paulo, Brazil (carlos-henrique.silva@serpro.gov.br)

## Title

Can a Small General-Purpose Multimodal Language Model Interpret Sentinel-1 SAR? Low-Rank Adaptation for Surface-Water Classification

## Keywords

Sentinel-1; synthetic aperture radar; surface water; multimodal large language model; low-rank adaptation; transfer learning; Sen1Floods11; flood mapping

## Abstract (273 words; limit 150–300)

Sentinel-1 synthetic aperture radar (SAR) is an active microwave sensor that images the Earth day and night, regardless of cloud cover, making it central to surface-water and flood monitoring. General-purpose multimodal large language models (MLLMs), which answer text instructions about images, are pretrained mostly on natural photographs, and their ability to interpret radar imagery is unclear. We asked whether a compact MLLM, SmolVLM-256M-Instruct (256 million parameters), can classify Sentinel-1 image chips as WATER or NON_WATER, and whether Low-Rank Adaptation (LoRA), a fine-tuning method that trains about 1% of the weights, recovers this ability. Chip labels were derived from Sen1Floods11 hand-labeled masks (WATER: at least 10% water pixels; NON_WATER: at most 1%). Training (188 chips), validation (40) and test (40) sets came from different flood events, so no event contributed to more than one set. Each 512 × 512-pixel chip (10 m pixel spacing) was rendered as VV (vertical transmit and receive) backscatter, VH (vertical transmit, horizontal receive) backscatter, or a false-color composite (VV, VH, VV−VH). A Random Forest using backscatter statistics and an ImageNet-pretrained ResNet-18 convolutional network served as baselines. Without adaptation, the MLLM labeled every test chip as WATER in all three renderings (balanced accuracy 0.50, chance level). After LoRA, the false-color model predicted both classes (balanced accuracy 0.68; F1 from 0.596 to 0.649), but the paired-bootstrap 95% interval of the F1 gain, [−0.124, 0.218], includes zero. The Random Forest and ResNet-18 reached F1 scores of 0.800 and 0.875; the ResNet-18 advantage over the adapted MLLM was positive (95% interval [0.048, 0.429]). Natural-image multimodal skills do not transfer automatically to SAR: lightweight adaptation changes model behavior but does not reach conventional baselines.

## How the GEOINFO 2026 review was addressed

- Every acronym is spelled out at first use (SAR, MLLM, LoRA, VV, VH); "SmolVLM-256M-Instruct" is introduced as a compact MLLM with its size.
- "Event-disjoint split" is replaced by an explicit description: training, validation and test chips come from different flood events.
- Sentinel-1 is described correctly as imaging day and night regardless of cloud cover (not only when optical sensors fail).
- "512 × 512 resolution" is replaced by "512 × 512-pixel chip (10 m pixel spacing)".
- The objective (two explicit questions), the comparison baselines, the main result and its uncertainty are stated in plain language, without code names or hyperparameter dumps.
