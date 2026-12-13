Put the trained checkpoint here as `flexmark.pth` to bake it into the Docker image.

The file must be a `torch.save` dict with `encoder_state_dict` and `decoder_state_dict`
(the format written by `FlexMark.py` during training, e.g. `saved_models/COCO-128bits/model_50.pth`).
It is git-ignored; alternatively mount it at runtime or set `FLEXMARK_HF_REPO`.
