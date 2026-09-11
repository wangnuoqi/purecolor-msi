function details = FindWorstErrorsSavedModel(project_name, test_folders, top_k)
% FindWorstErrorsSavedModel(project_name, test_folders, top_k)
% Loads a trained FFCC model and reports the worst per-image RGB angular
% errors on one or more FFCC-format test folders.

addpath(genpath('./internal/'))

params = LoadProjectParams(project_name);
assert(~params.DEEP.ENABLED, 'Deep models are not supported by this helper.');

if nargin < 2 || isempty(test_folders)
  test_folders = params.TRAINING.EXTRA_TESTING_DATA_FOLDERS;
end

if nargin < 3 || isempty(top_k)
  top_k = 10;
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

details = repmat(struct( ...
  'filename', '', ...
  'original_filename', '', ...
  'rgb_err', nan, ...
  'uv_err', nan, ...
  'uv_est', [nan; nan], ...
  'uv_true', [nan; nan], ...
  'rgb_est', [nan; nan; nan], ...
  'rgb_true', [nan; nan; nan], ...
  'vonmises_nll', nan), length(data), 1);

for i_data = 1:length(data)
  X = data(i_data).X;
  Y = data(i_data).Y;
  avg_rgb = data(i_data).avg_rgb;

  [state_obs, ~, ~, losses] = EvaluateModel( ...
    model.F_fft, model.B, X, fft2(X), Y, [], avg_rgb, params);

  uv_est = state_obs.mu;
  uv_true = Y;

  rgb_est = UvToRgb(uv_est);
  rgb_true = UvToRgb(uv_true);
  rgb_err = (180 / pi) * acos(max(0, min(1, sum(rgb_est .* rgb_true))));
  uv_err = sqrt(sum(((uv_est - uv_true) / params.HISTOGRAM.BIN_SIZE).^2));

  details(i_data).filename = data(i_data).filename;
  details(i_data).original_filename = data(i_data).original_filename;
  details(i_data).rgb_err = rgb_err;
  details(i_data).uv_err = uv_err;
  details(i_data).uv_est = uv_est;
  details(i_data).uv_true = uv_true;
  details(i_data).rgb_est = rgb_est;
  details(i_data).rgb_true = rgb_true;
  details(i_data).vonmises_nll = losses.vonmises;
end

[~, order] = sort([details.rgb_err], 'descend');
details = details(order);

top_k = min(top_k, length(details));
fprintf('\nWorst %d samples by RGB angular error:\n', top_k);
for i = 1:top_k
  item = details(i);
  fprintf('%2d. rgb_err=%8.4f  uv_err=%8.4f  nll=%8.4f\n', ...
    i, item.rgb_err, item.uv_err, item.vonmises_nll);
  fprintf('    file: %s\n', item.filename);
  if ~isempty(item.original_filename)
    fprintf('    original: %s\n', item.original_filename);
  end
  fprintf('    uv_true=[% .4f, % .4f]  uv_est=[% .4f, % .4f]\n', ...
    item.uv_true(1), item.uv_true(2), item.uv_est(1), item.uv_est(2));
end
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
