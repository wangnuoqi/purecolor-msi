from dataloaders import *
from utils import *

from .c4 import *
from .c5 import *
from .ccc import *
from .custom import *
from .fc4 import *
from .kancc import *
from .meta import *
from .pcc import *


def resolve_dataset_key(model_name: str, dataset_format: str):
    model_name = model_name.split("#")[0]
    if dataset_format == "txt_split":
        if model_name == "pcc":
            return "txt_split_pcc"
        if model_name == "epcc":
            return "txt_split_epcc"
        raise NotImplementedError(
            f"Model {model_name} is not supported for dataset_format={dataset_format}"
        )

    if model_name == "pcc":
        return "pcc"
    if model_name == "epcc":
        return "epcc"
    if model_name == "ccc":
        return "ccc"
    if model_name == "ucc":
        return "ucc"
    if model_name == "custom_deformable":
        return "custom_deformable"
    if model_name == "kancc":
        return "kancc"
    if model_name == "fc4":
        return "fc4"
    if model_name == "c4":
        return "c4"
    if model_name == "c5":
        return "c5"
    if model_name == "meta":
        return "meta"
    raise NotImplementedError(f"Model {model_name} not implemented")


def load_model(args, model_name: str):
    model_name = model_name.split("#")[0]
    dataset_key = resolve_dataset_key(model_name, args.dataset_format)
    if model_name == "pcc":
        model = PCC
        dataloader = PccDataset if dataset_key == "pcc" else TxtSplitPCCDataset
        loss_function = angular_error_torch
    elif model_name == "epcc":
        model = EPCC
        dataloader = (
            EdgePCCdataset if dataset_key == "epcc" else TxtSplitEdgePCCDataset
        )
        loss_function = angular_error_torch
    elif model_name == "ccc":
        model = CCC
        dataloader = CCCDataset
        loss_function = ccc_loss
    elif model_name == "ucc":
        model = UCC
        dataloader = CustomDataset
        loss_function = custom_loss
    elif model_name == "custom_deformable":
        model = CustomDeformableModel
        dataloader = CustomDataset
        loss_function = custom_loss
    elif model_name == "kancc":
        model = KANCC
        dataloader = PccDataset
        loss_function = angular_error_torch
    elif model_name == "fc4":
        model = FC4
        dataloader = TorchDataset
        loss_function = angular_error_torch
    elif model_name == "c4":
        model = C4
        dataloader = TorchDataset
        loss_function = c4_loss
    elif model_name == "c5":
        model = C5
        dataloader = C5Dataset
        loss_function = c5_loss
    elif model_name == "meta":
        model = MetaModel
        dataloader = MetaDataset
        loss_function = angular_error_torch
    else:
        raise NotImplementedError(f"Model {model_name} not implemented")

    return model, dataloader, loss_function
