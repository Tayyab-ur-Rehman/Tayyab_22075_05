from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

CLASS_NAMES = ["Dog", "Bird", "Cat", "Cow", "Dear"]
IMAGE_EXTENSIONS = {".jpg"}


class AnimalDiffusionDataset(Dataset):
    def __init__(
        self,
        root_dir,
        samples_per_class=20,
        types_per_sample=3,
        image_size=64,
    ):
        self.root_dir = Path(root_dir)
        self.class_names =  CLASS_NAMES
        self.samples_per_class = samples_per_class
        self.types_per_sample = types_per_sample
        self.transform = transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
            ]
        )
        self.samples = self._get_all_samples()

    def _find_existing_file(self, class_dir: Path, stem: str):
        ext ='.jpg'
        candidate = class_dir / f"{stem}{ext}"
        if candidate.exists():
            return candidate
        return None

    def _get_all_samples(self):
        samples = []
        missing = []
        for class_name in self.class_names:
            class_dir = self.root_dir / class_name
            for sample_number in range(1, self.samples_per_class + 1):
                for type_number in range(1, self.types_per_sample + 1):
                    stem = f"{class_name}_{sample_number}_{type_number}"
                    image_path = self._find_existing_file(class_dir, stem)
                    if image_path is None:
                        missing.append(str(class_dir / stem))
                        continue
                    samples.append((image_path, class_name))
        self.missing_files = missing
        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image_path, class_name = self.samples[index]
        image = Image.open(image_path).convert("RGB")
        image = self.transform(image)
        label = self.class_names.index(class_name)
        return image, label
