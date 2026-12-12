
"""Dataset loading and preprocessing for real/fake face classification.

This module loads images from the project dataset and creates
training, validation and test sets.

Functions:
- get_transforms: resize, normalize and optionally augment images.
- get_dataloaders: split the dataset and create PyTorch DataLoaders.
"""

from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from src.config import DATA_DIR, IMAGE_SIZE, BATCH_SIZE, RANDOM_SEED, CLASS_NAMES


def get_transforms(training=False):
    """Define image preprocessing and optional training augmentation.

    All images are resized to IMAGE_SIZE and normalized using
    ImageNet mean and standard deviation.
    Random horizontal flipping is applied only during training.
    """

    transformations = [
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE))
    ]

    if training:
        transformations.append(transforms.RandomHorizontalFlip(p=0.5))

    transformations.extend([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    return transforms.Compose(transformations)


def get_dataloaders():
    """Load the dataset and create stratified training, validation and test sets.

    The dataset is divided into 70% training, 15% validation and
    15% test data. Stratification preserves the class proportions
    in all three subsets.

    Training images use data augmentation, while validation and
    test images use only resizing and normalization.

    Returns:
        train_loader, val_loader, test_loader
    """

    dataset_train = datasets.ImageFolder(
        root=DATA_DIR,
        transform=get_transforms(training=True)
    )

    dataset_eval = datasets.ImageFolder(
        root=DATA_DIR,
        transform=get_transforms(training=False)
    )

    # Check that class labels follow the expected order.
    if dataset_eval.classes != CLASS_NAMES:
        raise ValueError(
            f"Unexpected class order: {dataset_eval.classes}"
        )

    indices = list(range(len(dataset_eval)))
    labels = dataset_eval.targets

    # First split: 70% training and 30% remaining.
    train_idx, temp_idx = train_test_split(
        indices,
        test_size=0.30,
        stratify=labels,
        random_state=RANDOM_SEED
    )

    # Second split: 15% validation and 15% test.
    temp_labels = [labels[i] for i in temp_idx]

    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=0.50,
        stratify=temp_labels,
        random_state=RANDOM_SEED
    )

    train_set = Subset(dataset_train, train_idx)
    val_set = Subset(dataset_eval, val_idx)
    test_set = Subset(dataset_eval, test_idx)

    train_loader = DataLoader(
        train_set,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    val_loader = DataLoader(
        val_set,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    test_loader = DataLoader(
        test_set,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    return train_loader, val_loader, test_loader