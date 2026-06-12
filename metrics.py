import torch


def pixel_accuracy(pred, target):
    pred = torch.argmax(pred, dim=1)

    correct = (pred == target).float().sum()
    total = torch.numel(target)

    return correct / total


def iou_score(pred, target, num_classes=4):
    pred = torch.argmax(pred, dim=1)

    ious = []

    for cls in range(num_classes):
        pred_cls = (pred == cls)
        target_cls = (target == cls)

        intersection = (pred_cls & target_cls).float().sum()
        union = (pred_cls | target_cls).float().sum()

        if union == 0:
            continue

        ious.append(intersection / union)

    return torch.mean(torch.stack(ious))


def dice_score(pred, target, num_classes=4):
    pred = torch.argmax(pred, dim=1)

    dices = []

    for cls in range(num_classes):
        pred_cls = (pred == cls)
        target_cls = (target == cls)

        intersection = (pred_cls & target_cls).float().sum()

        dice = (
            2 * intersection + 1e-6
        ) / (
            pred_cls.float().sum() +
            target_cls.float().sum() +
            1e-6
        )

        dices.append(dice)

    return torch.mean(torch.stack(dices))


def precision_score(pred, target):
    pred = torch.argmax(pred, dim=1)

    tp = (pred == target).float().sum()
    fp = (pred != target).float().sum()

    return tp / (tp + fp + 1e-6)


def recall_score(pred, target):
    pred = torch.argmax(pred, dim=1)

    tp = (pred == target).float().sum()
    fn = (pred != target).float().sum()

    return tp / (tp + fn + 1e-6)


def f1_score(pred, target):
    precision = precision_score(pred, target)
    recall = recall_score(pred, target)

    return (
        2 * precision * recall
    ) / (
        precision + recall + 1e-6
    )