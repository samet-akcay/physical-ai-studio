# Physical AI RLDX Policy Plugin

Standalone repository policy plugin integrating [RLWRLD/RLDX-1](https://github.com/RLWRLD/RLDX-1) (`v1.1.0`, supporting both RLDX-1 and RLDX-1.1 checkpoints) with Physical AI Studio's `Engine` and `Runtime` APIs.

## Capabilities

| Capability                                       | Backend / Mode                                  | Isolation Tier                                                                                                                  | Host Requirements                           |
| ------------------------------------------------ | ----------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------- |
| Fine-tuning (`RLDXEngine.train` / `cli` / `run`) | Upstream `launch_train.py` (`cuda`)             | Isolated Python 3.10 worker (`GitProject`)                                                                                      | `physicalai-train`                          |
| Native Runtime inference                         | `backend="native"`                              | Tier 2 isolated Python 3.10 worker (pickle-free binary pipe)                                                                    | `physicalai` + `uv`                         |
| OpenVINO IR export & inference                   | `backend="openvino"` (`fp16` / `int8` / `int4`) | Export: CPU Python 3.10 worker (`RLDX_ATTN_IMPL=sdpa`, no `flash-attn`)<br>Inference: **Tier 3 in-process torch-free OpenVINO** | `openvino`, `numpy`, `Pillow`, `tokenizers` |

## Usage

### 1. Discover the Engine & Capabilities

```python
from physicalai.engine import Engine

rldx = Engine.get("rldx")
print(rldx.policies())              # ['rldx']
print(rldx.capabilities("rldx"))    # training_accelerators=('cuda',), export_formats=('native', 'openvino'), enablements=('openvino',)
```

### 2. Export & Run a Pretrained Checkpoint with Direct OpenVINO (Tier 3: Zero PyTorch)

```python
from physicalai.engine import Engine

engine = Engine.create("rldx")

pkg = engine.export(
    "RLWRLD/RLDX-1.1-FT-LIBERO-IMG",
    "/tmp/rldx_openvino",
    backend="openvino",
    embodiment_tag="GENERAL_EMBODIMENT",
    quantize="int8",       # None | "fp16" | "int8" | "int4"
    task="pick up the black bowl",
)

with Engine.load(pkg, device="CPU", cache_dir="/tmp/ov_cache") as model:
    action = model.select_action(observation)
```

### 3. Package & Run a Native Checkpoint (Tier 2 Isolated Worker)

```python
from physicalai.engine import Engine

engine = Engine.create("rldx")
pkg = engine.export("/path/to/rldx_checkpoint", "/tmp/rldx_native", backend="native")

with Engine.load(pkg, device="cuda:0") as model:
    action = model.select_action(observation)
```

### 4. Fine-Tune via `pai train rldx` or `RLDXEngine`

```python
from physicalai_rldx_policy_plugin.engine import RLDXEngine, RLDXTrainConfig

engine = RLDXEngine(device="cuda:0")
run = engine.train(
    RLDXTrainConfig(
        dataset_paths=("/path/to/lerobot_v21_dataset",),
        output_dir="/tmp/rldx_finetune",
        base_model_path="RLWRLD/RLDX-1.1-PT-IMG",
        modality_config_path="/path/to/modality_config.py",
        embodiment_tag="GENERAL_EMBODIMENT",
        max_steps=5000,
    ),
)
```

## License Note

- Plugin code and upstream `RLWRLD/RLDX-1` source code are licensed under **Apache-2.0**.
- Pretrained Hugging Face model weights (`RLWRLD/RLDX-1.1-*`) are distributed under the **RLWRLD Model License v2.0** (non-commercial, attribution, share-alike).
