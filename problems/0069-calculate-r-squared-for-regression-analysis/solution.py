import torch


def r_squared(y_true: torch.Tensor, y_pred: torch.Tensor) -> float:
    """
    Calculate the R-squared (R²) coefficient of determination using PyTorch.

    Args:
        y_true (torch.Tensor): Tensor of true values
        y_pred (torch.Tensor): Tensor of predicted values

    Returns:
        float: R-squared value rounded to 3 decimal places
    """
    ssr = ((y_pred - y_true)**2).sum()
    sst = ((y_true - y_true.mean())**2).sum()
    return round(float((1 - ssr/sst).item()), 3)
