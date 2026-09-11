function params = PureV3Fold0ThumbSrgbConstants(params)
% Project configuration for PureV3 fold-0 train/test split using
% 8-bit RGB thumbnails from the purecolor dataset.

if ispc
  root = 'D:\nuoqi\ffcc\data\purev3_fold0_srgb_thumb\';
else
  root = '/mnt/d/nuoqi/ffcc/data/purev3_fold0_srgb_thumb/';
end

params.TRAINING.CROSSVALIDATION_DATA_FOLDER = ...
  fullfile(root, 'train/');

params.TRAINING.EXTRA_TRAINING_DATA_FOLDERS = { ...
};

params.TRAINING.EXTRA_TESTING_DATA_FOLDERS = { ...
  fullfile(root, 'test/') ...
};

% This project is a fixed train/test split rather than K-fold CV.
params.TRAINING.CROSSVALIDATION.NUM_FOLDS = 1;

params.TRAINING.TUNING_ERROR_FUNCTION = @(x)geomean([x.rgb_err.mean, ...
  x.rgb_err.median, x.rgb_err.tri, x.rgb_err.b25, x.rgb_err.w25]);

params.TRAINING.LEARN_BIAS = true;

params.HISTOGRAM.NUM_BINS = 64;
params.HISTOGRAM.BIN_SIZE = 1/30;
params.HISTOGRAM.STARTING_UV = -0.13333333333333333;
params.HISTOGRAM.MASK_ZERO_PIXELS = true;

params.SENSOR.STATS_SIZE = [64, 48];
params.SENSOR.STATS_BIT_DEPTH = 8;
params.SENSOR.CCM = eye(3);
% Follow the GehlerShiThumb-style pipeline and treat the provided 8-bit PNG
% thumbnails as the training stats directly.
params.SENSOR.LINEAR_STATS = true;
