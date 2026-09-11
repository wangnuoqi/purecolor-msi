function results = EvaluatePccTestSets(project_name)
% EvaluatePccTestSets(project_name)
% Evaluate a trained FFCC model on the four PCC split_v3 test folders that
% were converted into FFCC format under ffcc/data/.

if ispc
  data_root = 'D:\nuoqi\ffcc\data\';
else
  data_root = '/mnt/d/nuoqi/ffcc/data/';
end

dataset_names = { ...
  'split_v3_gtmix', ...
  'split_v3_gtpure', ...
  'split_v3_predmix', ...
  'split_v3_predpure' ...
};

results = struct();

for i = 1:length(dataset_names)
  dataset_name = dataset_names{i};
  folder = fullfile(data_root, dataset_name);
  fprintf('\n==============================\n');
  fprintf('Dataset: %s\n', dataset_name);
  fprintf('==============================\n');
  results.(dataset_name) = EvaluateSavedModel(project_name, folder);
end

fprintf('\nSummary (rgb_err)\n');
for i = 1:length(dataset_names)
  dataset_name = dataset_names{i};
  m = results.(dataset_name).rgb_err;
  fprintf(['%-18s mean=%6.3f  median=%6.3f  tri=%6.3f  ' ...
    'best25%%=%6.3f  worst25%%=%6.3f\n'], ...
    dataset_name, m.mean, m.median, m.tri, m.b25, m.w25);
end
