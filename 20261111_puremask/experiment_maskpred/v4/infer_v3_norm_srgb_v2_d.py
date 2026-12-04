"""Run Exp-D on v3 norm_srgb_v2 inputs with JPG/overlay comparison panels."""
from infer_v3_grayworld_gamma import main


if __name__ == '__main__':
    main(
        experiments=('exp-d',),
        runs={'exp-d': 'norm_srgb_gated_candidates_mean'},
        input_variant='norm_srgb_v2',
        output_name='v3_norm_srgb_v2_d',
    )
