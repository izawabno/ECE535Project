"""RLDS (TensorFlow Datasets) builder for the episodes saved by collect_demos.py.

Run on the training machine, in the OpenVLA Python environment (its install includes tensorflow and
tensorflow_datasets), not in Isaac Sim's Python:

    cd vla_training/rlds/isaac_pickplace
    ISAAC_DEMOS_DIR=/abs/path/to/demos tfds build --overwrite

Output: ~/tensorflow_datasets/isaac_pickplace/1.0.0/
The dataset name comes from the class name (IsaacPickplace -> isaac_pickplace). It must match this
folder's name and the name registered in OpenVLA's configs.py, transforms.py and mixtures.py.
"""
import glob
import os
from typing import Any, Iterator, Tuple

import numpy as np
import tensorflow_datasets as tfds

DEMO_DIR = os.environ.get("ISAAC_DEMOS_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "demos"))
IMAGE_SIZE = int(os.environ.get("ISAAC_DEMOS_RES", "256"))


class IsaacPickplace(tfds.core.GeneratorBasedBuilder):
    VERSION = tfds.core.Version("1.0.0")
    RELEASE_NOTES = {"1.0.0": "Scripted Franka pick-and-place demos from Isaac Sim 6.2, 5 Hz."}

    def _info(self) -> tfds.core.DatasetInfo:
        return self.dataset_info_from_configs(
            features=tfds.features.FeaturesDict({
                "steps": tfds.features.Dataset({
                    "observation": tfds.features.FeaturesDict({
                        "image": tfds.features.Image(
                            shape=(IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8, encoding_format="png",
                            doc="Fixed third-person RGB camera."),
                        "state": tfds.features.Tensor(
                            shape=(8,), dtype=np.float32,
                            doc="panda_hand x,y,z and roll,pitch,yaw in the robot base frame, then 2 finger positions."),
                    }),
                    "action": tfds.features.Tensor(
                        shape=(7,), dtype=np.float32,
                        doc="panda_hand move dx,dy,dz and rotation (extrinsic xyz Euler) in the base frame; "
                            "gripper 1=open 0=close."),
                    "discount": tfds.features.Scalar(dtype=np.float32),
                    "reward": tfds.features.Scalar(dtype=np.float32),
                    "is_first": tfds.features.Scalar(dtype=np.bool_),
                    "is_last": tfds.features.Scalar(dtype=np.bool_),
                    "is_terminal": tfds.features.Scalar(dtype=np.bool_),
                    "language_instruction": tfds.features.Text(),
                }),
                "episode_metadata": tfds.features.FeaturesDict({
                    "file_path": tfds.features.Text(),
                }),
            })
        )

    def _split_generators(self, dl_manager: tfds.download.DownloadManager):
        return {"train": self._generate_examples(os.path.join(DEMO_DIR, "episode_*.npz"))}

    def _generate_examples(self, pattern: str) -> Iterator[Tuple[str, Any]]:
        paths = sorted(glob.glob(pattern))
        if not paths:
            raise FileNotFoundError(f"No episodes match {pattern}. Set ISAAC_DEMOS_DIR to the demos folder.")
        for path in paths:
            with np.load(path, allow_pickle=False) as episode:
                images, states, actions = episode["images"], episode["states"], episode["actions"]
                instruction = str(episode["instruction"])
            n = len(actions)
            steps = []
            for i in range(n):
                steps.append({
                    "observation": {
                        "image": images[i],
                        "state": states[i].astype(np.float32),
                    },
                    "action": actions[i].astype(np.float32),
                    "discount": 1.0,
                    "reward": float(i == n - 1),
                    "is_first": i == 0,
                    "is_last": i == n - 1,
                    "is_terminal": i == n - 1,
                    "language_instruction": instruction,
                })
            yield os.path.basename(path), {"steps": steps, "episode_metadata": {"file_path": path}}
