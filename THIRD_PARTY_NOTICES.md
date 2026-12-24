# Third-party notices

The root [Apache License 2.0](LICENSE) covers original Uspace code. The components below retain their own terms.
The two non-commercial licenses also apply to the corresponding components when redistributing this repository.

## VGGT camera components

[model/vggt_imports](model/vggt_imports) contains a subset of the VGGT implementation distributed with
[Cambrian-P](https://github.com/cambrian-mllm/cambrian-p/tree/b3c15527a9f9c4b70020b874eab66f67b2b03901/vggt).
Copyright (c) Meta Platforms, Inc. and affiliates. The Cambrian-P copy is distributed under
[CC BY-NC 4.0](model/vggt_imports/LICENSE.txt) ([upstream notice](https://github.com/cambrian-mllm/cambrian-p/blob/b3c15527a9f9c4b70020b874eab66f67b2b03901/vggt/LICENSE.txt)).
Uspace retains the camera head and supporting layers, adapts the imports and pose utilities, and modifies the
camera losses for validity masking, quaternion sign invariance and relative pose supervision.
The linked revision identifies the upstream source for comparison. No VGGT checkpoint is included.

## G²VLM reconstruction evaluation

The [evaluation overlay](eval/geometry/g2vlm_overlay) includes files from
[InternRobotics/G2VLM, eval_code/recons](https://github.com/InternRobotics/G2VLM/tree/bb3715316996421afcab9ece53a8df9b6d7423d5/eval_code/recons).
The reconstruction subdirectory carries its own
[CC BY-NC-SA 4.0 license](eval/geometry/g2vlm_overlay/LICENSE)
([upstream notice](https://github.com/InternRobotics/G2VLM/blob/bb3715316996421afcab9ece53a8df9b6d7423d5/eval_code/recons/LICENSE)).
The adapted files in this overlay are distributed under those terms. See the
[change list](eval/geometry/g2vlm_overlay/README.md) for the prediction loaders, dataset outputs and configuration changes.

## Transformers

The Qwen3-VL configuration, modeling, processing and video processing files in [model](model) are adapted from
[Hugging Face Transformers](https://github.com/huggingface/transformers/tree/v5.2.0/src/transformers/models/qwen3_vl)
under [Apache License 2.0](LICENSE). Original notices are retained in the files. Uspace integrates streaming
attention, camera and depth outputs, and their training objectives with this implementation.

## Weights and datasets

Check the license accompanying each model and dataset before use. The Uspace model repositories include the
base model license under `llm/LICENSE`. Dataset references and evaluation sequence IDs confer no right to
redistribute the underlying data.
