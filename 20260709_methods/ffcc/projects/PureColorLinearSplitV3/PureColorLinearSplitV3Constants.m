function params = PureColorLinearSplitV3Constants(params)
% Project configuration for a fixed train/test split on 8-bit linear PNGs
% prepared from the Pure-Color MSI AWB dataset.

if ispc
  root = 'D:\nuoqi\Pure-Color\20260709_methods\ffcc\data\purecolor_linear_split\';
else
  root = '/mnt/d/nuoqi/Pure-Color/20260709_methods/ffcc/data/purecolor_linear_split/';
end

params.TRAINING.CROSSVALIDATION_DATA_FOLDER = ...
  fullfile(root, 'train/');

params.TRAINING.EXTRA_TRAINING_DATA_FOLDERS = { ...
};

params.TRAINING.EXTRA_TESTING_DATA_FOLDERS = { ...
  fullfile(root, 'test/') ...
};

% This project uses the provided train/test split.
params.TRAINING.CROSSVALIDATION.NUM_FOLDS = 1;

params.TRAINING.TUNING_ERROR_FUNCTION = @(x)geomean([x.rgb_err.mean, ...
  x.rgb_err.median, x.rgb_err.tri, x.rgb_err.b25, x.rgb_err.w25]);

params.TRAINING.LEARN_BIAS = true;

% V3 keeps the wider histogram support from V2 and shifts the support
% further negative to match the warning seen during V2 training.
params.HISTOGRAM.NUM_BINS = 128;
params.HISTOGRAM.BIN_SIZE = 1/16;
params.HISTOGRAM.STARTING_UV = -5.125;
params.HISTOGRAM.MASK_ZERO_PIXELS = true;

% The prepared PNGs are 341x256 RGB images stored as 8-bit linear values.
params.SENSOR.STATS_SIZE = [256, 341];
params.SENSOR.STATS_BIT_DEPTH = 8;
params.SENSOR.CCM = eye(3);
params.SENSOR.LINEAR_STATS = true;
