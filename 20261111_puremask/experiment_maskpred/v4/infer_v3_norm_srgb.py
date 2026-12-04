"""Infer V4 C/D best checkpoints on norm_srgb inputs with paired JPG overlays."""
from infer_v3_grayworld_gamma import main


if __name__ == '__main__':
    main(
        experiments=('exp-c', 'exp-d'),
        runs={'exp-c': 'norm_srgb', 'exp-d': 'norm_srgb_gated_candidates_mean'},
        input_variant='norm_srgb',
        output_name='v3_norm_srgb_cd',
    )
