from src.ldbnet import LDBNet

def give_model(config):

    model_choose = config.get('finetune', {}).get('model_choose', 'LDB-Net')

    if model_choose != 'LDB-Net':

        raise ValueError(

            f"This repo release only keeps the core method: LDB-Net. Got: {model_choose!r}"

        )

    model = LDBNet(**config.models.ldbnet.branch1)
    if 'ablation' in config:
        from src.ablations import apply_ablation
        model = apply_ablation(model, config.ablation, config.models.ldbnet.branch1)
    return model

