"""Run Exp-H on v3 norm_srgb_v2 inputs with JPG/overlay comparison panels."""
from infer_v3_grayworld_gamma import main


if __name__ == '__main__':
    main(
        experiments=('exp-h',),
        runs={'exp-h': 'norm_srgb_gated_candidates_mean'},
        input_variant='norm_srgb_v2',
        output_name='v3_norm_srgb_v2_h',
    )
