function [qrsF_win, info] = detect_from_source_bank_online_track(Se_bank, source_bank, qrsM, fs, varargin)
% ============================================================
% Online source-bank fetal QRS detection with tracking/hysteresis.
%
% Purpose:
%   Replace per-window max-score source switching with stable source tracking.
%
% Main changes vs detect_from_source_bank_online:
%   1) robustly converts FecgQRSfDet output to sample indices;
%   2) uses prior_bpm / prior_idx when provided;
%   3) applies severe-candidate rejection;
%   4) applies switching hysteresis: keep prior source unless new source is
%      sufficiently better;
%   5) records diagnostics: score_margin, selection_reason, severe_bad flags.
%
% Compatible call:
%   [qrsF_win, info] = detect_from_source_bank_online_track(Se_bank, source_bank, qrsM, fs)
%
% Recommended call:
%   [qrsF_win, info] = detect_from_source_bank_online_track(...,
%       'prior_bpm', prior_bpm,
%       'prior_idx', prior_idx,
%       'switch_margin', 0.12,
%       'min_accept_score', 0.20,
%       'fallback_mode', 'rank1');
% ============================================================

p = inputParser;
addParameter(p, 'prior_bpm', NaN);
addParameter(p, 'prior_idx', NaN);
addParameter(p, 'prior_branch', ''); %#ok<NVREPL> % reserved
addParameter(p, 'switch_margin', 0.12);
addParameter(p, 'min_accept_score', 0.20);
addParameter(p, 'fallback_mode', 'rank1');  % 'rank1' or 'empty'
addParameter(p, 'm_overlap_tol_sec', 0.06);
parse(p, varargin{:});
opt = p.Results;

qrsF_win = [];

info = init_info_local();
info.selection_mode = 'online_track';
info.prior_bpm = opt.prior_bpm;
info.prior_idx = opt.prior_idx;
info.switch_margin = opt.switch_margin;
info.min_accept_score = opt.min_accept_score;

if isempty(Se_bank) || isempty(source_bank)
    info.selection_reason = 'empty_bank';
    return;
end

n_samples = size(Se_bank, 1);
K = min(size(Se_bank, 2), numel(source_bank));

scores_raw = -inf(K, 1);
scores = -inf(K, 1);
qrs_cells = cell(K, 1);
bpm_vec = nan(K, 1);
rrcv_vec = nan(K, 1);
moverlap_vec = nan(K, 1);
qrsnum_vec = zeros(K, 1);
severe_bad_vec = false(K, 1);

for k = 1:K
    x = Se_bank(:, k);

    % ---------- fetal QRS detection ----------
    try
        qrs_raw = FecgQRSfDet(x(:), fs, 0, qrsM, 0, 0, 0, 0, []);
    catch
        try
            qrs_raw = FecgQRSfDet(x(:), fs);
        catch
            qrs_raw = [];
        end
    end

    qrs = qrs_to_samples_local(qrs_raw, fs, n_samples);

    qrs_cells{k} = qrs;
    qrsnum_vec(k) = numel(qrs);

    [bpm, rr_cv] = qrs_stats_local(qrs, fs);
    bpm_vec(k) = bpm;
    rrcv_vec(k) = rr_cv;

    m_overlap = coincidence_ratio_local(qrs, qrsM, round(opt.m_overlap_tol_sec * fs));
    moverlap_vec(k) = m_overlap;

    scores_raw(k) = score_candidate_track_local( ...
        qrs, bpm, rr_cv, m_overlap, fs, source_bank(k), n_samples, ...
        opt.prior_bpm, opt.prior_idx, k);

    severe_bad_vec(k) = is_severe_bad_candidate_local( ...
        qrs, bpm, rr_cv, m_overlap, fs, n_samples);

    scores(k) = scores_raw(k);
    if severe_bad_vec(k)
        scores(k) = -inf;
    end
end

% ---------- diagnostics ----------
info.all_scores_raw = scores_raw;
info.all_scores = scores;
info.all_bpm = bpm_vec;
info.all_rr_cv = rrcv_vec;
info.all_m_overlap = moverlap_vec;
info.all_qrs_num = qrsnum_vec;
info.all_qrs = qrs_cells;
info.severe_bad = severe_bad_vec;

finite_order = find(isfinite(scores));
if isempty(finite_order)
    % If all candidates were rejected by severe rules, optionally fallback
    if strcmpi(opt.fallback_mode, 'rank1') && K >= 1 && ~isempty(qrs_cells{1})
        best_idx = 1;
        best_score = scores_raw(1);
        selection_reason = 'fallback_rank1_all_rejected';
    else
        info.selection_reason = 'all_rejected';
        return;
    end
else
    [sorted_scores, order_local] = sort(scores(finite_order), 'descend');
    order = finite_order(order_local);

    best_idx = order(1);
    best_score = sorted_scores(1);
    selection_reason = 'max_score';

    if numel(sorted_scores) >= 2
        score_margin = sorted_scores(1) - sorted_scores(2);
        second_best_idx = order(2);
        second_best_score = sorted_scores(2);
    else
        score_margin = inf;
        second_best_idx = NaN;
        second_best_score = -inf;
    end

    % ---------- source tracking hysteresis ----------
    % If the previous source is still valid and close to the new best source,
    % keep it. This avoids frequent source switching caused by tiny score gaps.
    if isfinite(opt.prior_idx) && opt.prior_idx >= 1 && opt.prior_idx <= K && ...
            isfinite(scores(round(opt.prior_idx)))
        prior_idx = round(opt.prior_idx);
        prior_score_now = scores(prior_idx);

        if best_score - prior_score_now <= opt.switch_margin
            best_idx = prior_idx;
            best_score = prior_score_now;
            selection_reason = 'keep_prior_by_margin';
        end
    end

    % ---------- low confidence fallback ----------
    % If the best candidate has too low a score, avoid aggressive switching.
    % rank-1 is the offline bank's strongest prior.
    if ~isfinite(best_score) || best_score < opt.min_accept_score
        if strcmpi(opt.fallback_mode, 'rank1') && K >= 1 && ~isempty(qrs_cells{1})
            best_idx = 1;
            best_score = scores_raw(1);
            selection_reason = 'fallback_rank1_low_score';
        else
            info.selection_reason = 'low_score_empty';
            return;
        end
    end
end

if ~exist('score_margin', 'var')
    score_margin = NaN;
end
if ~exist('second_best_idx', 'var')
    second_best_idx = NaN;
end
if ~exist('second_best_score', 'var')
    second_best_score = NaN;
end

if ~isfinite(best_idx) || best_idx < 1 || best_idx > K || isempty(qrs_cells{best_idx})
    info.selection_reason = 'best_empty';
    return;
end

qrsF_win = qrs_cells{best_idx};

info.best_idx = best_idx;
info.best_branch = getfield_safe_local(source_bank(best_idx), 'branch', 'unknown');
info.best_score = best_score;
info.best_score_raw = scores_raw(best_idx);
info.best_bpm = bpm_vec(best_idx);
info.best_rr_cv = rrcv_vec(best_idx);
info.best_qrs_num = numel(qrsF_win);
info.best_m_overlap = moverlap_vec(best_idx);
info.second_best_idx = second_best_idx;
info.second_best_score = second_best_score;
info.score_margin = score_margin;
info.selection_reason = selection_reason;
info.did_keep_prior = strcmp(selection_reason, 'keep_prior_by_margin');
info.did_fallback = startsWith(selection_reason, 'fallback');

end

%% ========================================================================
% scoring
%% ========================================================================
function score = score_candidate_track_local(qrs, bpm, rr_cv, m_overlap, fs, bank_item, n_samples, prior_bpm, prior_idx, this_idx)

if numel(qrs) < 3 || ~isfinite(bpm) || ~isfinite(rr_cv)
    score = -inf;
    return;
end

win_sec = n_samples / fs;
qrs_num = numel(qrs);

% 1. physiological BPM score
if bpm >= 110 && bpm <= 180
    bpm_phys_score = 1.00;
elseif bpm >= 100 && bpm < 110
    bpm_phys_score = 0.65;
elseif bpm > 180 && bpm <= 190
    bpm_phys_score = 0.80;
elseif bpm > 190 && bpm <= 200
    bpm_phys_score = 0.35;
elseif bpm >= 90 && bpm < 100
    bpm_phys_score = 0.10;
else
    bpm_phys_score = -0.60;
end

% 2. RR stability score
if rr_cv <= 0.08
    rr_score = 1.00;
elseif rr_cv <= 0.12
    rr_score = 0.90;
elseif rr_cv <= 0.18
    rr_score = 0.72;
elseif rr_cv <= 0.25
    rr_score = 0.45;
elseif rr_cv <= 0.35
    rr_score = 0.15;
else
    rr_score = -0.35;
end

% 3. QRS count score in current 5 s window
min_n = max(3, floor(win_sec * 95 / 60));
max_n = ceil(win_sec * 205 / 60);
if qrs_num >= min_n && qrs_num <= max_n
    count_score = 1.00;
elseif qrs_num < min_n
    count_score = max(0, qrs_num / max(min_n, 1));
else
    count_score = max(0, 1 - (qrs_num - max_n) / max(max_n, 1));
end

% 4. weak offline bpm reference score
bpm_ref = getfield_safe_local(bank_item, 'bpm_ref', NaN);
if isfinite(bpm_ref) && bpm_ref >= 100 && bpm_ref <= 190
    bpm_ref_score = clamp01_local(1 - abs(bpm - bpm_ref) / 45);
else
    bpm_ref_score = 0.50;
end

% 5. weak offline score prior
bank_score = getfield_safe_local(bank_item, 'score', 0);
offline_score = 1 ./ (1 + exp(-bank_score));  % maps any real score to 0~1

% 6. maternal overlap penalty
if isfinite(m_overlap)
    if m_overlap >= 0.60
        m_penalty = 1.00;
    elseif m_overlap >= 0.40
        m_penalty = 0.75;
    elseif m_overlap >= 0.25
        m_penalty = 0.45;
    elseif m_overlap >= 0.10
        m_penalty = 0.18;
    else
        m_penalty = 0.00;
    end
else
    m_penalty = 0;
end

% 7. prior BPM continuity score
prior_score = 0;
if isfinite(prior_bpm) && isfinite(bpm)
    dbpm = abs(bpm - prior_bpm);
    if dbpm <= 8
        prior_score = 1.00;
    elseif dbpm <= 15
        prior_score = 0.70;
    elseif dbpm <= 25
        prior_score = 0.30;
    elseif dbpm <= 40
        prior_score = -0.25;
    else
        prior_score = -0.70;
    end
end

% 8. prior index continuity bonus
idx_score = 0;
if isfinite(prior_idx)
    if round(prior_idx) == round(this_idx)
        idx_score = 0.20;
    end
end

score = ...
    0.25 * bpm_phys_score + ...
    0.29 * rr_score + ...
    0.17 * count_score + ...
    0.07 * bpm_ref_score + ...
    0.06 * offline_score + ...
    0.13 * prior_score + ...
    0.05 * idx_score - ...
    0.30 * m_penalty;

end

%% ========================================================================
% severe candidate rules
%% ========================================================================
function severe_bad = is_severe_bad_candidate_local(qrs, bpm, rr_cv, m_overlap, fs, n_samples)

severe_bad = false;
win_sec = n_samples / fs;
min_n = max(3, floor(win_sec * 95 / 60));
max_n = ceil(win_sec * 205 / 60);
qrs_num = numel(qrs);

if qrs_num < max(3, min_n - 2) || qrs_num > max_n + 4
    severe_bad = true;
end
if ~isfinite(bpm) || bpm < 90 || bpm > 210
    severe_bad = true;
end
if ~isfinite(rr_cv) || rr_cv > 0.60
    severe_bad = true;
end
if isfinite(m_overlap) && m_overlap > 0.65
    severe_bad = true;
end

end

%% ========================================================================
% helpers
%% ========================================================================
function info = init_info_local()
info = struct();
info.best_idx = NaN;
info.best_branch = 'none';
info.best_score = -inf;
info.best_score_raw = -inf;
info.best_bpm = NaN;
info.best_rr_cv = NaN;
info.best_qrs_num = 0;
info.best_m_overlap = NaN;
info.second_best_idx = NaN;
info.second_best_score = NaN;
info.score_margin = NaN;
info.selection_reason = 'init';
info.selection_mode = 'online_track';
info.did_keep_prior = false;
info.did_fallback = false;
info.all_scores = [];
info.all_scores_raw = [];
info.all_bpm = [];
info.all_rr_cv = [];
info.all_m_overlap = [];
info.all_qrs_num = [];
info.all_qrs = {};
info.severe_bad = [];
end

function qrs = qrs_to_samples_local(qrs_raw, fs, n_samples)
qrs_raw = double(qrs_raw(:));
qrs_raw = qrs_raw(isfinite(qrs_raw));
if isempty(qrs_raw)
    qrs = [];
    return;
end

duration_sec = n_samples / fs;
if max(qrs_raw) <= duration_sec + 0.5
    qrs = round(qrs_raw * fs);
else
    qrs = round(qrs_raw);
end

qrs = qrs(qrs >= 1 & qrs <= n_samples);
qrs = sort(unique(qrs));

if numel(qrs) >= 2
    min_interval = round(0.25 * fs);
    keep = true(size(qrs));
    for i = 2:numel(qrs)
        if qrs(i) - qrs(i-1) < min_interval
            keep(i) = false;
        end
    end
    qrs = qrs(keep);
end
end

function [bpm, rr_cv] = qrs_stats_local(qrs, fs)
bpm = NaN;
rr_cv = NaN;
qrs = sort(round(qrs(:)));
if numel(qrs) < 3
    return;
end
rr = diff(qrs) / fs;
rr = rr(rr >= 0.25 & rr <= 1.20);
if numel(rr) < 2
    return;
end
bpm = 60 / median(rr);
rr_cv = std(rr) / max(mean(rr), eps);
end

function ratio = coincidence_ratio_local(qrs1, qrs2, tol_samples)
qrs1 = sort(round(qrs1(:)));
qrs2 = sort(round(qrs2(:)));
if isempty(qrs1) || isempty(qrs2)
    ratio = 0;
    return;
end
hit = false(numel(qrs1), 1);
for i = 1:numel(qrs1)
    hit(i) = any(abs(qrs2 - qrs1(i)) <= tol_samples);
end
ratio = mean(hit);
end

function y = clamp01_local(x)
y = min(1, max(0, x));
end

function v = getfield_safe_local(s, name, default_v)
if isstruct(s) && isfield(s, name) && ~isempty(s.(name))
    v = s.(name);
else
    v = default_v;
end
end
