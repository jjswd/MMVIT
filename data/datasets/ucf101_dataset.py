"""UCF-101数据集模块"""
import os
from pathlib import Path
from typing import Tuple, Optional

from data.datasets.base_dataset import BaseDataset


class UCF101Dataset(BaseDataset):
    """UCF-101动作识别数据集"""

    def __init__(
        self,
        root_dir: str,
        split: str = "train",
        split_id: int = 1,
        num_frames: int = 8,
        target_size: Tuple[int, int] = (256, 340),
        crop_size: int = 224,
        use_audio: bool = True,
        transform=None
    ):
        self.split_id = split_id
        super().__init__(
            root_dir=root_dir, split=split, num_frames=num_frames,
            target_size=target_size, crop_size=crop_size,
            use_audio=use_audio, transform=transform
        )

    def _load_metadata(self):
        self._load_class_to_idx()

        split_file = self._get_split_file()
        if split_file and os.path.exists(split_file):
            with open(split_file, 'r') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    parts = line.split()
                    if len(parts) >= 1:
                        video_rel_path = parts[0]
                        if not video_rel_path.endswith('.avi'):
                            video_rel_path += '.avi'
                        class_name = video_rel_path.split('/')[0]
                        if class_name in self.class_to_idx:
                            video_path = str(self.root_dir / video_rel_path)
                            self.samples.append({
                                "video_path": video_path,
                                "label": self.class_to_idx[class_name],
                                "class_name": class_name,
                            })
        else:
            self._scan_directory()

    def _get_split_file(self) -> Optional[str]:
        parent_dir = self.root_dir.parent
        split_files = {
            (1, "train"): "trainlist01.txt",
            (1, "test"): "testlist01.txt",
            (2, "train"): "trainlist02.txt",
            (2, "test"): "testlist02.txt",
            (3, "train"): "trainlist03.txt",
            (3, "test"): "testlist03.txt",
        }
        filename = split_files.get((self.split_id, self.split))
        if filename:
            return str(parent_dir / "ucf101TrainTestlist" / filename)
        return None

    def _load_class_to_idx(self):
        parent_dir = self.root_dir.parent
        class_file = parent_dir / "ucf101TrainTestlist" / "classInd.txt"
        with open(class_file, 'r', encoding="utf-8") as f:
            for data in f:
                data = data.strip()
                if not data:
                    continue
                idx, class_name = data.split()
                self.class_to_idx[class_name] = int(idx)

    def _scan_directory(self):
        for class_name in sorted(os.listdir(self.root_dir)):
            class_dir = self.root_dir / class_name
            if not class_dir.is_dir() or class_name not in self.class_to_idx:
                continue
            for video_file in sorted(class_dir.glob("*.avi")):
                self.samples.append({
                    "video_path": str(video_file),
                    "label": self.class_to_idx[class_name],
                    "class_name": class_name,
                })

    def _get_sample_info(self, index: int) -> dict:
        return self.samples[index]


def get_ucf101_dataloaders(
    root_dir: str, batch_size: int = 8, num_frames: int = 8,
    num_workers: int = 4, use_audio: bool = True
):
    from torch.utils.data import DataLoader
    from data.transforms import MultiModalTransform

    train_transform = MultiModalTransform(crop_size=224, random_horizontal_flip=True, random_crop=True)
    val_transform = MultiModalTransform(crop_size=224, random_horizontal_flip=False, random_crop=False)

    train_dataset = UCF101Dataset(root_dir=root_dir, split="train", num_frames=num_frames, use_audio=use_audio, transform=train_transform)
    val_dataset = UCF101Dataset(root_dir=root_dir, split="test", num_frames=num_frames, use_audio=use_audio, transform=val_transform)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    return train_loader, val_loader, val_loader

if __name__ == '__main__':
    root_dir = Path("D:/pytorch_practice/MMVIT/data/datasets/UCF-101")
    parent_dir = root_dir.parent
    class_file = parent_dir / "ucf101TrainTestlist" / "classInd.txt"
    class_to_idx = {}
    with open(class_file, 'r', encoding="utf-8") as f:
        for data in f:
            data = data.strip()
            if not data:
                continue
            idx, class_name = data.split(' ')
            class_to_idx[class_name] = int(idx)
    print(len(class_to_idx))