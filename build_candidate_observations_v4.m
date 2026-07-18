function [candidates, diag_info] = build_candidate_observations_v4( ...
    Se_bank, source_bank, bank_info, fs, tracker_state, cfg)
% ============================================================
% V4 candidate-observation builder (diagnostic-first version)
%
% Purpose
%   Convert all source-bank candidates from one online window into a
%   uniform observation structure for later temporal-state tracking.
%
% Important design rule
%   This function DOES NOT choose the final fetal source and DOES NOT
%   change qrsF_win. It only organizes candidate features and adds
%   morphology information. Therefore, after the first V4 integration,
%   the QRS output should remain identical to the V3 baseline.
%
% Inputs
%   Se_bank       : [Nsample x K] projected candidate sources
%   source_bank   : offline source metadata, length K
%   bank_info     : output of detect_from_source_bank_online_track
%   fs            : sampling rate
%   tracker_state : V4 state from the previous window; may be empty
%   cfg           : V4 configuration; may be empty
%
% Outputs
%   candidates : K x 1 struct array. Each item contains current-window
%                observations, offline priors, morphology templates and
%                transition hints. No source is selected here.
%   diag_info  : compact vector diagnostics for saving and plotting
% ============================================================

if nargin < 5 || isempty(tracker_state)
    tracker_state = struct();
end
if nargin < 6 || isempty(cfg)
    cfg = struct();
end
cfg = fill_cfg_local(cfg);

validateattributes(Se_bank, {'numeric'}, {'2d'}, mfilename, 'Se_bank');
validateattributes(fs, {'numeric'}, {'scalar','finite','positive'}, mfilename, 'fs');

if isempty(Se_bank) || isempty(source_bank)
    candidates = struct([]);
    diag_info = init_diag_local(0);
    diag_info.message = 'empty_source_bank';
    return;
end

K = min(size(Se_bank, 2), numel(source_bank));
Nsample = size(Se_bank, 1);
win_sec = Nsample / fs;

candidates = repmat(init_candidate_local(), K, 1);

% Previous V4 state is intentionally separate from the old prior_info.
% The old prior_info.last_src_template stores a whole source waveform,
% not a beat template, so it must not be used here.
prior_idx = get_num_field_local(tracker_state, 'selected_idx', NaN);
prior_bpm = get_num_field_local(tracker_state, 'bpm', NaN);
prior_template = get_field_or_default_local(tracker_state, 'beat_template', []);

all_scores_raw = get_field_or_default_local(bank_info, 'all_scores_raw', nan(K,1));
all_scores_old = get_field_or_default_local(bank_info, 'all_scores', nan(K,1));
all_bpm = get_field_or_default_local(bank_info, 'all_bpm', nan(K,1));
all_rr_cv = get_field_or_default_local(bank_info, 'all_rr_cv', nan(K,1));
all_m_overlap = get_field_or_default_local(bank_info, 'all_m_overlap', nan(K,1));
all_qrs_num = get_field_or_default_local(bank_info, 'all_qrs_num', zeros(K,1));
all_qrs = get_field_or_default_local(bank_info, 'all_qrs', cell(K,1));
all_severe_bad = get_field_or_default_local(bank_info, 'severe_bad', false(K,1));

for k = 1:K
    x = double(Se_bank(:, k));
    qrs = get_cell_item_local(all_qrs, k, []);
    qrs = sanitize_qrs_local(qrs, Nsample, fs);

    bpm = get_vector_item_local(all_bpm, k, NaN);
    rr_cv = get_vector_item_local(all_rr_cv, k, NaN);
    m_overlap = get_vector_item_local(all_m_overlap, k, NaN);
    qrs_num = get_vector_item_local(all_qrs_num, k, numel(qrs));
    severe_bad = logical(get_vector_item_local(all_severe_bad, k, false));

    current_template = build_qrs_template_local( ...
        x, qrs, fs, cfg.template_half_width_sec);
    offline_template = get_field_or_default_local( ...
        source_bank(k), 'template', []);

    corr_offline = template_corr_abs_local( ...
        current_template, offline_template);
    corr_prior = template_corr_abs_local( ...
        current_template, prior_template);

    offline_bpm = get_num_field_local(source_bank(k), 'bpm_ref', NaN);
    offline_rr_cv = get_num_field_local(source_bank(k), 'rr_cv_ref', NaN);
    offline_score = get_num_field_local(source_bank(k), 'score', NaN);

    feature_score = score_observation_local( ...
        bpm, rr_cv, qrs_num, m_overlap, corr_offline, ...
        offline_bpm, offline_score, win_sec, cfg);

    is_valid = ~severe_bad && isfinite(feature_score);
    score_for_tracking = feature_score;
    if ~is_valid
        score_for_tracking = -inf;
    end

    item = init_candidate_local();
    item.idx = k;
    item.branch = char(string(get_field_or_default_local( ...
        source_bank(k), 'branch', 'unknown')));
    item.comp_idx = get_num_field_local(source_bank(k), 'comp_idx', NaN);
    item.rank_in_branch = get_num_field_local( ...
        source_bank(k), 'rank_in_branch', NaN);

    item.qrs_local = qrs(:);
    item.qrs_num = numel(qrs);
    item.bpm = bpm;
    item.rr_cv = rr_cv;
    item.m_overlap = m_overlap;
    item.severe_bad = severe_bad;
    item.is_valid = is_valid;

    % Existing V3 selector outputs are retained only for comparison.
    item.v3_score_raw = get_vector_item_local(all_scores_raw, k, NaN);
    item.v3_score_gated = get_vector_item_local(all_scores_old, k, NaN);

    % Offline priors from the source bank.
    item.offline_score = offline_score;
    item.offline_bpm = offline_bpm;
    item.offline_rr_cv = offline_rr_cv;
    item.offline_template = offline_template(:);

    % Current-window morphology.
    item.current_template = current_template(:);
    item.template_corr_offline_abs = corr_offline;

    % Transition hints: saved now, used by the tracker in the next step.
    item.template_corr_prior_abs = corr_prior;
    if isfinite(prior_bpm) && isfinite(bpm)
        item.bpm_jump_from_prior = abs(bpm - prior_bpm);
    else
        item.bpm_jump_from_prior = NaN;
    end
    item.same_idx_as_prior = isfinite(prior_idx) && round(prior_idx) == k;

    % Observation score contains no prior-window bonus or switch penalty.
    % Temporal information must be introduced only in the later transition
    % model, avoiding double-counting of history.
    item.observation_score_raw = feature_score;
    item.observation_score = score_for_tracking;

    candidates(k) = item;
end

diag_info = summarize_candidates_local(candidates);
diag_info.message = 'OK';
diag_info.v3_best_idx = get_num_field_local(bank_info, 'best_idx', NaN);
diag_info.v3_best_score = get_num_field_local(bank_info, 'best_score', NaN);
diag_info.v3_selection_reason = char(string(get_field_or_default_local( ...
    bank_info, 'selection_reason', 'unknown')));

end

%% ========================================================================
% Observation scoring: current-window evidence only
%% ========================================================================
function score = score_observation_local( ...
    bpm, rr_cv, qrs_num, m_overlap, corr_offline, ...
    offline_bpm, offline_score, win_sec, cfg)

if ~isfinite(bpm) || ~isfinite(rr_cv) || qrs_num < 3
    score = -inf;
    return;
end

% 1) Physiological fetal-HR plausibility, normalized to [0,1].
if bpm >= 110 && bpm <= 180
    s_bpm = 1.00;
elseif bpm >= 100 && bpm < 110
    s_bpm = 0.65;
elseif bpm > 180 && bpm <= 190
    s_bpm = 0.75;
elseif bpm >= 90 && bpm < 100
    s_bpm = 0.20;
elseif bpm > 190 && bpm <= 210
    s_bpm = 0.25;
else
    s_bpm = 0;
end

% 2) RR regularity.
s_rr = clamp01_local(1 - rr_cv / cfg.rr_cv_zero_score);

% 3) Beat count plausibility for the current window length.
min_n = max(3, floor(win_sec * cfg.count_min_bpm / 60));
max_n = max(min_n + 1, ceil(win_sec * cfg.count_max_bpm / 60));
if qrs_num >= min_n && qrs_num <= max_n
    s_count = 1;
elseif qrs_num < min_n
    s_count = clamp01_local(qrs_num / max(min_n, 1));
else
    s_count = clamp01_local(1 - (qrs_num - max_n) / max(max_n, 1));
end

% 4) Maternal-QRS separation: 1 is good, 0 is poor.
if isfinite(m_overlap)
    s_maternal_clean = clamp01_local(1 - m_overlap / cfg.m_overlap_zero_score);
else
    s_maternal_clean = cfg.neutral_score;
end

% 5) Morphology agreement with the offline source-bank template.
if isfinite(corr_offline)
    s_template = clamp01_local(corr_offline);
else
    s_template = cfg.neutral_score;
end

% 6) Weak agreement with offline BPM.
if isfinite(offline_bpm)
    s_offline_bpm = clamp01_local( ...
        1 - abs(bpm - offline_bpm) / cfg.offline_bpm_zero_score);
else
    s_offline_bpm = cfg.neutral_score;
end

% 7) Weak offline source-quality prior.
if isfinite(offline_score)
    s_offline_prior = 1 / (1 + exp(-offline_score));
else
    s_offline_prior = cfg.neutral_score;
end

score = ...
    cfg.w_bpm            * s_bpm + ...
    cfg.w_rr             * s_rr + ...
    cfg.w_count          * s_count + ...
    cfg.w_maternal_clean * s_maternal_clean + ...
    cfg.w_template       * s_template + ...
    cfg.w_offline_bpm    * s_offline_bpm + ...
    cfg.w_offline_prior  * s_offline_prior;

end

%% ========================================================================
% Candidate summary
%% ========================================================================
function d = summarize_candidates_local(candidates)
K = numel(candidates);
d = init_diag_local(K);
if K == 0
    return;
end

d.observation_scores = reshape([candidates.observation_score], [], 1);
d.observation_scores_raw = reshape([candidates.observation_score_raw], [], 1);
d.bpm = reshape([candidates.bpm], [], 1);
d.rr_cv = reshape([candidates.rr_cv], [], 1);
d.m_overlap = reshape([candidates.m_overlap], [], 1);
d.qrs_num = reshape([candidates.qrs_num], [], 1);
d.template_corr_offline_abs = reshape( ...
    [candidates.template_corr_offline_abs], [], 1);
d.template_corr_prior_abs = reshape( ...
    [candidates.template_corr_prior_abs], [], 1);
d.valid_mask = reshape([candidates.is_valid], [], 1);
d.severe_bad = reshape([candidates.severe_bad], [], 1);

valid_idx = find(isfinite(d.observation_scores));
if isempty(valid_idx)
    d.best_observation_idx = NaN;
    d.best_observation_score = -inf;
    d.second_observation_idx = NaN;
    d.second_observation_score = -inf;
    d.observation_margin = NaN;
    return;
end

[sv, ord_local] = sort(d.observation_scores(valid_idx), 'descend');
ord = valid_idx(ord_local);
d.best_observation_idx = ord(1);
d.best_observation_score = sv(1);

if numel(ord) >= 2
    d.second_observation_idx = ord(2);
    d.second_observation_score = sv(2);
    d.observation_margin = sv(1) - sv(2);
else
    d.second_observation_idx = NaN;
    d.second_observation_score = -inf;
    d.observation_margin = inf;
end
end

%% ========================================================================
% Template construction and comparison
%% ========================================================================
function tpl = build_qrs_template_local(x, qrs, fs, half_width_sec)
tpl = [];
x = double(x(:));
qrs = round(double(qrs(:)));
half_win = max(1, round(half_width_sec * fs));
segs = [];

for i = 1:numel(qrs)
    c = qrs(i);
    if c - half_win < 1 || c + half_win > numel(x)
        continue;
    end

    seg = x(c-half_win:c+half_win);
    seg = seg - mean(seg, 'omitnan');
    sd = std(seg, 'omitnan');
    if isfinite(sd) && sd > eps
        seg = seg / sd;
        segs(:, end+1) = seg; %#ok<AGROW>
    end
end

if isempty(segs)
    return;
end

tpl = median(segs, 2, 'omitnan');
tpl = tpl - mean(tpl, 'omitnan');
sd = std(tpl, 'omitnan');
if isfinite(sd) && sd > eps
    tpl = tpl / sd;
else
    tpl = [];
end
end

function c = template_corr_abs_local(a, b)
c = NaN;
a = double(a(:));
b = double(b(:));
if isempty(a) || isempty(b) || numel(a) < 2 || numel(b) < 2
    return;
end

% Templates should normally have the same length. Interpolation keeps the
% diagnostic robust if a future configuration changes the template width.
if numel(a) ~= numel(b)
    n = max(numel(a), numel(b));
    xa = linspace(0, 1, numel(a));
    xb = linspace(0, 1, numel(b));
    xq = linspace(0, 1, n);
    a = interp1(xa, a, xq, 'linear', 'extrap').';
    b = interp1(xb, b, xq, 'linear', 'extrap').';
end

mask = isfinite(a) & isfinite(b);
if nnz(mask) < 5
    return;
end

a = a(mask) - mean(a(mask));
b = b(mask) - mean(b(mask));
den = norm(a) * norm(b);
if den <= eps
    return;
end
c = abs((a.' * b) / den);
c = clamp01_local(c);
end

%% ========================================================================
% Initialization and utility helpers
%% ========================================================================
function item = init_candidate_local()
item = struct( ...
    'idx', NaN, ...
    'branch', 'unknown', ...
    'comp_idx', NaN, ...
    'rank_in_branch', NaN, ...
    'qrs_local', zeros(0,1), ...
    'qrs_num', 0, ...
    'bpm', NaN, ...
    'rr_cv', NaN, ...
    'm_overlap', NaN, ...
    'severe_bad', false, ...
    'is_valid', false, ...
    'v3_score_raw', NaN, ...
    'v3_score_gated', NaN, ...
    'offline_score', NaN, ...
    'offline_bpm', NaN, ...
    'offline_rr_cv', NaN, ...
    'offline_template', zeros(0,1), ...
    'current_template', zeros(0,1), ...
    'template_corr_offline_abs', NaN, ...
    'template_corr_prior_abs', NaN, ...
    'bpm_jump_from_prior', NaN, ...
    'same_idx_as_prior', false, ...
    'observation_score_raw', -inf, ...
    'observation_score', -inf);
end

function d = init_diag_local(K)
d = struct();
d.K = K;
d.message = '';
d.observation_scores = nan(K,1);
d.observation_scores_raw = nan(K,1);
d.bpm = nan(K,1);
d.rr_cv = nan(K,1);
d.m_overlap = nan(K,1);
d.qrs_num = zeros(K,1);
d.template_corr_offline_abs = nan(K,1);
d.template_corr_prior_abs = nan(K,1);
d.valid_mask = false(K,1);
d.severe_bad = false(K,1);
d.best_observation_idx = NaN;
d.best_observation_score = -inf;
d.second_observation_idx = NaN;
d.second_observation_score = -inf;
d.observation_margin = NaN;
d.v3_best_idx = NaN;
d.v3_best_score = NaN;
d.v3_selection_reason = '';
end

function cfg = fill_cfg_local(cfg)
cfg = set_default_local(cfg, 'template_half_width_sec', 0.06);
cfg = set_default_local(cfg, 'rr_cv_zero_score', 0.45);
cfg = set_default_local(cfg, 'count_min_bpm', 95);
cfg = set_default_local(cfg, 'count_max_bpm', 205);
cfg = set_default_local(cfg, 'm_overlap_zero_score', 0.50);
cfg = set_default_local(cfg, 'offline_bpm_zero_score', 45);
cfg = set_default_local(cfg, 'neutral_score', 0.50);

% Provisional observation weights. They sum to 1. Temporal continuity is
% deliberately absent and will be added later by temporal_source_tracker_v4.
cfg = set_default_local(cfg, 'w_bpm', 0.24);
cfg = set_default_local(cfg, 'w_rr', 0.23);
cfg = set_default_local(cfg, 'w_count', 0.14);
cfg = set_default_local(cfg, 'w_maternal_clean', 0.16);
cfg = set_default_local(cfg, 'w_template', 0.12);
cfg = set_default_local(cfg, 'w_offline_bpm', 0.06);
cfg = set_default_local(cfg, 'w_offline_prior', 0.05);
end

function s = set_default_local(s, name, value)
if ~isfield(s, name) || isempty(s.(name))
    s.(name) = value;
end
end

function qrs = sanitize_qrs_local(qrs, n_samples, fs)
qrs = round(double(qrs(:)));
qrs = qrs(isfinite(qrs) & qrs >= 1 & qrs <= n_samples);
qrs = sort(unique(qrs));
if numel(qrs) < 2
    return;
end
min_interval = round(0.25 * fs);
keep = true(size(qrs));
for i = 2:numel(qrs)
    if qrs(i) - qrs(i-1) < min_interval
        keep(i) = false;
    end
end
qrs = qrs(keep);
end

function v = get_vector_item_local(x, k, default_value)
if isnumeric(x) || islogical(x)
    if numel(x) >= k && ~isempty(x(k))
        v = x(k);
        return;
    end
end
v = default_value;
end

function v = get_cell_item_local(x, k, default_value)
if iscell(x) && numel(x) >= k
    v = x{k};
else
    v = default_value;
end
end

function v = get_num_field_local(s, field_name, default_value)
if isstruct(s) && isfield(s, field_name) && ~isempty(s.(field_name)) && ...
        isnumeric(s.(field_name)) && isscalar(s.(field_name))
    v = double(s.(field_name));
else
    v = default_value;
end
end

function v = get_field_or_default_local(s, field_name, default_value)
if isstruct(s) && isfield(s, field_name) && ~isempty(s.(field_name))
    v = s.(field_name);
else
    v = default_value;
end
end

function y = clamp01_local(x)
y = min(1, max(0, x));
end
