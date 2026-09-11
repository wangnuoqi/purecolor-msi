from functools import partial

from dataloaders import *
from dataloaders.c5_native_dataset import TxtSplitC5NativeDataset
from dataloaders.torch_dataset import C5Dataset, PCCdataset, RACCDataset, TorchDataset
from dataloaders.txt_split_dataset import (
    TxtSplitC5Dataset,
    TxtSplitPCCDataset,
    TxtSplitTorchDataset,
)
from utils import *

from .c4 import *
from .c5 import *
from .c5_native import *
from .custom import *
from .fc4 import *
from .onenet import *
from .pcc import *


def resolve_dataset_key(model_name: str, dataset_format: str):
    model_name = model_name.split("#")[0]
    if dataset_format == "txt_split":
        if model_name == "pcc":
            return "txt_split_pcc"
        if model_name in ["fc4", "c4", "onenet"]:
            return "txt_split_torch"
        if model_name == "c5":
            return "txt_split_c5"
        if model_name == "c5_native":
            return "txt_split_c5_native"
        raise NotImplementedError(
            f"Model {model_name} is not supported for dataset_format={dataset_format}"
        )

    if model_name == "pcc":
        return "pcc"
    if model_name in ["aucc", "aucca", "als", "img"]:
        return "racc"
    if model_name in ["fc4", "c4", "onenet"]:
        return "torch"
    if model_name == "c5":
        return "c5"
    if model_name == "c5_native":
        return "c5_native"
    raise NotImplementedError(f"Model {model_name} not implemented")


def load_model(args, model_name: str):
    model_name = model_name.split("#")[0]
    dataset_key = resolve_dataset_key(model_name, args.dataset_format)
    if model_name == "pcc":
        model = PCC
        dataloader = PCCdataset if dataset_key == "pcc" else TxtSplitPCCDataset
        loss_function = angular_error_torch
    elif model_name == "aucc":
        model = partial(AUCC, als_channels=args.channels)
        dataloader = RACCDataset
        loss_function = angular_error_torch
    elif model_name == "aucca":
        model = partial(RACC, als_channels=args.channels)
        dataloader = RACCDataset
        loss_function = racc_loss
    elif model_name == "fc4":
        model = FC4
        dataloader = TorchDataset if dataset_key == "torch" else TxtSplitTorchDataset
        loss_function = angular_error_torch
    elif model_name == "c4":
        model = C4
        dataloader = TorchDataset if dataset_key == "torch" else TxtSplitTorchDataset
        loss_function = c4_loss
    elif model_name == "c5":
        model = C5
        dataloader = C5Dataset if dataset_key == "c5" else TxtSplitC5Dataset
        loss_function = c5_loss
    elif model_name == "c5_native":
        if dataset_key != "txt_split_c5_native":
            raise NotImplementedError("c5_native currently supports dataset_format=txt_split only")
        model = C5Native
        dataloader = TxtSplitC5NativeDataset
        loss_function = c5_native_loss
    elif model_name == "onenet":
        model = OneNet
        dataloader = TorchDataset if dataset_key == "torch" else TxtSplitTorchDataset
        loss_function = angular_error_torch
    elif model_name == "als":
        model = partial(ALSOnly, als_channels=args.channels)
        dataloader = RACCDataset
        loss_function = angular_error_torch
    elif model_name == "img":
        model = ImgOnly
        dataloader = RACCDataset
        loss_function = angular_error_torch
    else:
        raise (NotImplementedError(f"Model {model_name} not implemented"))

    return model, dataloader, loss_function
