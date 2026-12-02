import logging
from pathlib import Path

import pandas as pd
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader

from src.data.camvid_dataset import CamVidDataset
from src.models.deeplab_v3_plus import DeepLabV3Plus
from src.models.naive_segmentation import NaiveSegmentationModel
from src.models.u_net import UNetSegmentationModel
from src.utils.logger import setup_logger
from src.utils.train_utils import run_epoch


def load_checkpoint(model, checkpoint_path, device):
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    return model


def build_models(num_classes, n_freeze_layers):
    """Instantiate architectures with their original training settings."""
    return {
        "Naive": NaiveSegmentationModel(num_classes, n_freeze_layers),
        "U-Net": UNetSegmentationModel(num_classes, n_freeze_layers),
        "DeepLabV3+": DeepLabV3Plus(num_classes, n_freeze_layers),
    }


def calculate_per_class_iou(confusion_matrix):
    """Calculate IoU for each class."""
    confusion_matrix = confusion_matrix.float()

    true_positive = confusion_matrix.diag()
    ground_truth_count = confusion_matrix.sum(dim=1)
    predicted_count = confusion_matrix.sum(dim=0)

    union = ground_truth_count + predicted_count - true_positive

    iou = torch.full_like(union, float("nan"))
    valid_classes = union > 0
    iou[valid_classes] = true_positive[valid_classes] / union[valid_classes]

    return iou


def load_class_names(class_dict_path, num_classes):
    """Read class names in the same order as the CamVid label IDs."""
    class_dict = pd.read_csv(class_dict_path)

    name_column = "name"

    class_names = class_dict[name_column].astype(str).tolist()

    if len(class_names) != num_classes:
        error_msg = (
            f"Number of class names ({len(class_names)}) does not match "
            f"the number of classes ({num_classes})."
        )
        raise ValueError(error_msg)

    return class_names


def main():
    with Path.open("configs/evaluation_config.yml", "r") as file:
        config = yaml.safe_load(file)

    output_config = config["output"]
    log_dir = Path(output_config["log_dir"])
    log_dir.mkdir(parents=True, exist_ok=True)

    setup_logger(f"{log_dir}/{output_config['log_name']}")
    logger = logging.getLogger(__name__)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Evaluation device: %s", device)

    dataset_config = config["dataset"]
    eval_config = config["evaluation"]
    model_config = config["model"]

    num_classes = model_config["num_classes"]
    ignore_index = dataset_config["ignore_index"]

    class_names = load_class_names(
        Path(f"{dataset_config['root_dir']}/class_dict.csv"),
        num_classes,
    )

    test_dataset = CamVidDataset(
        root_dir=dataset_config["root_dir"],
        split="test",
        image_size=dataset_config["image_size"],
        ignore_index=ignore_index,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=eval_config["batch_size"],
        shuffle=False,
        num_workers=eval_config["num_workers"],
        pin_memory=(device.type == "cuda"),
    )

    models = build_models(
        num_classes,
        model_config["n_freeze_layers"],
    )

    criterion = nn.CrossEntropyLoss(ignore_index=ignore_index)
    checkpoint_config = config["checkpoints"]

    overall_results = []
    per_class_results = {
        "Class": class_names,
    }

    for model_name, model in models.items():
        checkpoint_path = checkpoint_config[model_name]

        if not Path(checkpoint_path).is_file():
            raise FileNotFoundError(checkpoint_path)

        logger.info("Evaluating %s", model_name)

        trained_model = load_checkpoint(
            model,
            checkpoint_path,
            device,
        )

        metrics = run_epoch(
            model=trained_model,
            n_freeze_layers=0,
            loader=test_loader,
            criterion=criterion,
            device=device,
            num_classes=num_classes,
            ignore_index=ignore_index,
            optimizer=None,
            logger=None,
        )

        overall_results.append(
            {
                "Model": model_name,
                "Test Loss": metrics["loss"],
                "Pixel Accuracy": metrics["pixel_accuracy"],
                "mIoU": metrics["miou"],
            }
        )

        class_ious = calculate_per_class_iou(metrics["confusion_matrix"])

        per_class_results[f"{model_name} IoU"] = class_ious.cpu().numpy()

        logger.info(
            "%s | Loss: %.4f | Pixel Accuracy: %.4f | mIoU: %.4f",
            model_name,
            metrics["loss"],
            metrics["pixel_accuracy"],
            metrics["miou"],
        )

    output_results_dir = Path(output_config["results_dir"])
    output_results_dir.mkdir(parents=True, exist_ok=True)

    overall_df = pd.DataFrame(overall_results)
    overall_path = output_results_dir / "model_comparison.csv"
    overall_df.to_csv(overall_path, index=False)

    per_class_df = pd.DataFrame(per_class_results)
    per_class_path = output_results_dir / "per_class_iou.csv"
    per_class_df.to_csv(per_class_path, index=False)

    logger.info("Saved overall results to %s", overall_path)
    logger.info("Saved per-class IoU to %s", per_class_path)


if __name__ == "__main__":
    main()
