"""Run V4 Exp-E/F best checkpoints on v3 CSV-derived inputs and JPG overlays."""
from infer_v3_grayworld_gamma import main


if __name__ == '__main__':
    main(
        experiments=('exp-e', 'exp-f'),
        runs={
            'exp-e': 'norm_srgb_gated_candidates_mean',
            'exp-f': 'norm_srgb_gated_candidates_mean',
        },
        input_variant='grayworld_gamma_v2',
        output_name='v3_grayworld_gamma_v2_ef',
    )
