function metrics = EvaluateSavedModel(project_name, test_folders)
% EvaluateSavedModel(project_name, test_folders)
% Loads a trained FFCC model from models/ and evaluates it on one or more
% FFCC-format test folders without retraining.

addpath(genpath('./internal/'))

params = LoadProjectParams(project_name);
assert(~params.DEEP.ENABLED, 'Deep models are not supported by this helper.');

if nargin < 2 || isempty(test_folders)
  test_folders = params.TRAINING.EXTRA_TESTING_DATA_FOLDERS;
end

if ischar(test_folders)
  test_folders = {test_folders};
end

assert(iscell(test_folders) && ~isempty(test_folders), ...
  'test_folders must be a non-empty char or cell array of chars.');

test_folders = cellfun(@NormalizePathForPlatform, test_folders, ...
  'UniformOutput', false);

loaded = load(params.output_model_filename, 'model');
model = loaded.model;

fprintf('Evaluating model %s on:\n', params.output_model_filename);
for i = 1:length(test_folders)
  fprintf('  %s\n', test_folders{i});
end

data = PrecomputeTrainingData(test_folders, params);

rgb_errs = nan(length(data), 1);
uv_errs = nan(2, length(data));
nlls = nan(length(data), 1);

for i_data = 1:length(data)
  X = data(i_data).X;
  Y = data(i_data).Y;
  avg_rgb = data(i_data).avg_rgb;

  [state_obs, ~, ~, losses] = EvaluateModel( ...
    model.F_fft, model.B, X, fft2(X), Y, [], avg_rgb, params);

  nlls(i_data) = losses.vonmises;

  uv_est = state_obs.mu;
  uv_true = Y;

  rgb_est = UvToRgb(uv_est);
  rgb_true = UvToRgb(uv_true);
  rgb_errs(i_data) = (180 / pi) * acos(max(0, min(1, ...
    sum(rgb_est .* rgb_true))));

  uv_errs(:, i_data) = (uv_est - uv_true) / params.HISTOGRAM.BIN_SIZE;
end

metrics.rgb_err = ErrorMetrics(rgb_errs);
metrics.uv_err = ErrorMetrics(sqrt(sum(uv_errs.^2, 1)));
metrics.vonmises_nll = ErrorMetrics(nlls);
metrics.uv_bin_bias = mean(uv_errs, 2)';

disp('rgb_err')
disp(metrics.rgb_err)
disp('uv_err')
disp(metrics.uv_err)
disp('vonmises_nll')
disp(metrics.vonmises_nll)
disp('uv_bin_bias')
disp(metrics.uv_bin_bias)
end


function path_out = NormalizePathForPlatform(path_in)
path_out = path_in;
if ispc && startsWith(path_in, '/mnt/')
  drive = upper(path_in(6));
  suffix = strrep(path_in(7:end), '/', '\');
  path_out = [drive, ':\', suffix];
elseif ~ispc && length(path_in) >= 3 && path_in(2) == ':' ...
    && (path_in(3) == '\' || path_in(3) == '/')
  drive = lower(path_in(1));
  suffix = strrep(path_in(4:end), '\', '/');
  path_out = ['/mnt/', drive, '/', suffix];
end
end
