function [qrsF_win, window_info] = online_process_v4( ...
    ECG, fs, Qm, wm, Qf, source_bank, W_bank, prior_info, cfg)

if nargin < 8 || isempty(prior_info)
    prior_info = struct('last_bpm', NaN, 'last_best_idx', NaN, 'last_best_branch', 'none', ...
        'last_src_template', [], 'last_src_std', NaN, ...
        'invalid_streak', 0, 'track_streak', 0);
end
if nargin < 9 || isempty(cfg)
    cfg = struct();
end
cfg = fill_cfg_local(cfg);

cName = 0;
graph = 0;
dbFlag = 0;
qrsAf = [];
saveFig = 0;

qrsF_win = [];
window_info = init_window_info_local(W_bank, prior_info);

stage_names = { ...
    '1.preprocess', ...
    '2.maternal_qrs_cancel', ...
    '3.delay_embedding', ...
    '4.source_bank_projection_detection'};
t_stage = zeros(1, numel(stage_names));
t_all = tic;

%% 1. preprocessing
try
    t0 = tic;
    X  = FecgImpArtCanc(ECG, fs, cName, 0, 0);
    Xd = FecgDetrFilt(X, fs, cName, graph, dbFlag);
    Xf = FecgNotchFilt(Xd, fs, cName, graph, dbFlag);
    t_stage(1) = toc(t0);
catch ME
    window_info.message = ['preprocess failed: ' ME.message];
    window_info = finish_info_local(window_info, stage_names, t_stage, t_all);
    return;
end

%% 2. maternal QRS and cancellation
try
    t0 = tic;
    Se_m = (wm * Qm * Xf')';
    [qrsM, ~] = FecgQRSmDet(Se_m, fs, cName, 0, dbFlag, 0, qrsAf);
    qrsM = round(qrsM(:));
    qrsM = qrsM(isfinite(qrsM) & qrsM > 0 & qrsM <= size(X,1));
    qrsM = sort(unique(qrsM));
    window_info.qrsM = qrsM;
    window_info.qrsM_count = numel(qrsM);

    if numel(qrsM) < 2
        window_info.message = 'too few maternal QRS, skip window';
        window_info = finish_info_local(window_info, stage_names, t_stage, t_all);
        return;
    end

    [Xr, ~] = FecgQRSmCanc(X, qrsM, fs, cName, 0, 0, saveFig, qrsAf);
    t_stage(2) = toc(t0);
catch ME
    window_info.message = ['maternal cancellation failed: ' ME.message];
    window_info = finish_info_local(window_info, stage_names, t_stage, t_all);
    return;
end

%% 3. delay embedding
try
    t0 = tic;
    Xr_ch = Xr.'; 
    R = cfg.delay_R;
    xt = build_delay_embedding_local(Xr_ch, R);

    % ---------- 维度一致性硬检查 ----------
    if size(xt, 1) ~= size(Qf, 2)
        error(['Delay embedding dimension mismatch: ', ...
            'size(xt,1)=%d, size(Qf,2)=%d, ', ...
            'channels=%d, R=%d.'], ...
            size(xt,1), size(Qf,2), size(Xr_ch,1), R);
    end

    if ~isempty(W_bank) && size(W_bank, 2) ~= size(Qf, 1)
        error(['Projection dimension mismatch: ', ...
            'size(W_bank,2)=%d, size(Qf,1)=%d.'], ...
            size(W_bank,2), size(Qf,1));
    end

    % 可选调试信息
    window_info.delay_R = R;
    window_info.delay_input_size = size(Xr_ch);
    window_info.delay_output_size = size(xt);

    t_stage(3) = toc(t0);

catch ME
    window_info.message = ['delay embedding failed: ' ME.message];
    window_info = finish_info_local( ...
        window_info, stage_names, t_stage, t_all);
    return;
end

%% 4. source bank projection + detection
try
    t0 = tic;
    if isempty(W_bank) || isempty(source_bank)
        window_info.message = 'empty source_bank or W_bank';
        window_info = finish_info_local(window_info, stage_names, t_stage, t_all);
        return;
    end

    x_white = Qf * xt;                 % [dim x samples]
    Se_bank = (W_bank * x_white).';    % [samples x K]

    window_info.Se_bank = Se_bank;
    window_info.source_bank = source_bank;

    if cfg.enable_source_selection
        prior_bpm = get_num_field_local(prior_info, 'last_bpm', NaN);
        prior_idx = get_num_field_local(prior_info, 'last_best_idx', NaN);
        prior_branch = get_field_or_default_local(prior_info, 'last_best_branch', 'none');

        if strcmpi(cfg.source_selection_mode, 'track')
            [qrsF_win, bank_info] = detect_from_source_bank_online_track( ...
                Se_bank, source_bank, qrsM, fs, ...
                'prior_bpm', prior_bpm, ...
                'prior_idx', prior_idx, ...
                'prior_branch', prior_branch, ...
                'switch_margin', cfg.source_switch_margin, ...
                'min_accept_score', cfg.source_min_accept_score, ...
                'fallback_mode', cfg.source_fallback_mode, ...
                'm_overlap_tol_sec', cfg.m_overlap_tol_sec);
            bank_info.selection_mode = 'online_track';
        else
            [qrsF_win, bank_info] = detect_from_source_bank_online( ...
                Se_bank, source_bank, qrsM, fs, ...
                'prior_bpm', prior_bpm, ...
                'prior_idx', prior_idx, ...
                'prior_branch', prior_branch);
            bank_info.selection_mode = 'online_score_legacy';
        end
    else
        [qrsF_win, bank_info] = detect_from_source_bank_rank1_local( ...
            Se_bank, source_bank, qrsM, fs);
        bank_info.selection_mode = 'offline_rank1';
    end

    % ============================================================
% V4 Step 1.6: build amplitude-fused candidate observations
%
% 当前阶段生成包含弱幅度稳定性项的候选观测，不改变V3选源结果。
% 最终 qrsF_win 仍然由原 detect_from_source_bank_online_track
% 返回，保证第一阶段可进行严格回归测试。
% ============================================================

tracker_state = struct();

if isstruct(prior_info) && ...
        isfield(prior_info, 'tracker_state') && ...
        ~isempty(prior_info.tracker_state)

    tracker_state = prior_info.tracker_state;
end

[candidate_observations, candidate_diag] = ...
    build_candidate_observations_v4( ...
        Se_bank, ...
        source_bank, ...
        bank_info, ...
        fs, ...
        tracker_state, ...
        cfg);

window_info.candidate_observations = ...
    candidate_observations;

window_info.candidate_diag = ...
    candidate_diag;

    qrsF_win = sanitize_qrs_samples_local(qrsF_win, size(ECG,1), fs);

    window_info.bank_info = bank_info;
    window_info.qrs_samples_local = qrsF_win;
    window_info.detected_qrs = numel(qrsF_win);
    window_info.best_branch = get_field_or_default_local(bank_info, 'best_branch', 'none');
    window_info.best_idx    = get_field_or_default_local(bank_info, 'best_idx', NaN);
    window_info.best_bpm    = get_field_or_default_local(bank_info, 'best_bpm', NaN);
    window_info.best_score  = get_field_or_default_local(bank_info, 'best_score', NaN);

    best_idx = window_info.best_idx;
    if isfinite(best_idx) && best_idx >= 1 && best_idx <= size(Se_bank,2)
        y_best = Se_bank(:, best_idx);
    else
        y_best = [];
    end
    window_info.y_best = y_best;

    % ---------- validity diagnostic ----------
    if cfg.enable_validity
        validity = evaluate_param_validity( ...
            qrsF_win, qrsM, y_best, fs, prior_info, bank_info, size(ECG,1), cfg);
    else
        validity = struct('score',1,'state','VALID','reason','disabled', ...
            'bpm',NaN,'rr_cv',NaN,'m_overlap',NaN,'qrs_num',numel(qrsF_win));
    end
    window_info.validity = validity;

    % Optional gating is not part of the current V3 result.
    if cfg.enable_validity_gating && strcmp(validity.state, 'INVALID')
        qrsF_win = [];
        window_info.qrs_samples_local = [];
        window_info.detected_qrs = 0;
        window_info.message = 'gated by INVALID validity';
    end

    % ---------- W update: disabled by default ----------
    window_info.W_bank_updated = W_bank;
    window_info.W_update_info = struct('did_update', false);
    if cfg.enable_W_update && strcmp(validity.state, 'TRACK') && ...
            isfinite(best_idx) && best_idx >= 1 && best_idx <= size(W_bank,1)
        [w_new, upd_info] = small_step_update_W( ...
            W_bank(best_idx,:), x_white, qrsF_win, fs, cfg.alpha, cfg);
        window_info.W_update_info = upd_info;
        if isfield(upd_info, 'did_update') && upd_info.did_update
            window_info.W_bank_updated(best_idx,:) = w_new;
        end
    end

    % ---------- update prior for diagnostic/continuity only ----------
    pu = prior_info;
    if strcmp(validity.state, 'INVALID')
        pu.invalid_streak = get_num_field_local(prior_info, 'invalid_streak', 0) + 1;
        pu.track_streak = 0;
    elseif strcmp(validity.state, 'TRACK')
        pu.invalid_streak = 0;
        pu.track_streak = get_num_field_local(prior_info, 'track_streak', 0) + 1;
    else
        pu.invalid_streak = 0;
        pu.track_streak = 0;
    end

    if ~isempty(qrsF_win) && numel(qrsF_win) >= 3 && ~strcmp(validity.state, 'INVALID')
        rr_tmp = diff(sort(qrsF_win(:))) / fs;
        rr_tmp = rr_tmp(rr_tmp >= cfg.rr_min & rr_tmp <= cfg.rr_max);
        if ~isempty(rr_tmp)
            pu.last_bpm = 60 / median(rr_tmp);
        end
        if ~isempty(y_best)
            pu.last_src_template = y_best(:);
            pu.last_src_std = std(double(y_best(:)));
        end
        pu.last_best_idx = get_field_or_default_local(bank_info, 'best_idx', NaN);
        pu.last_best_branch = get_field_or_default_local(bank_info, 'best_branch', 'none');
    end
    window_info.prior_update = pu;

    if isempty(qrsF_win)
        window_info.message = 'no valid fetal QRS in current window';
    else
        window_info.message = 'fetal QRS detected';
    end

    t_stage(4) = toc(t0);
catch ME
    window_info.message = ['source bank detection failed: ' ME.message];
    fprintf('[ABL-ONLINE-CATCH] %s\n', ME.message);
    qrsF_win = [];
end

window_info = finish_info_local(window_info, stage_names, t_stage, t_all);
end

%% ========================================================================
% rank-1 detector: source-selection OFF
%% ========================================================================
function [qrsF_win, info] = detect_from_source_bank_rank1_local(Se_bank, source_bank, qrsM, fs)
qrsF_win = [];
info = struct();
info.best_idx = NaN;
info.best_branch = 'none';
info.best_score = NaN;
info.best_bpm = NaN;
info.best_rr_cv = NaN;
info.best_qrs_num = 0;
info.best_m_overlap = NaN;
info.all_scores = [];
info.all_bpm = [];
info.all_rr_cv = [];
info.all_m_overlap = [];
info.all_qrs_num = [];
info.all_qrs = {};

if isempty(Se_bank) || isempty(source_bank)
    return;
end

n_samples = size(Se_bank, 1);
idx = 1;
x = Se_bank(:, idx);
try
    qrs_sec = FecgQRSfDet(x(:), fs, 0, qrsM, 0, 0, 0, 0, []);
    qrs = round(qrs_sec(:) * fs);
catch
    qrs = [];
end
qrs = sanitize_qrs_samples_local(qrs, n_samples, fs);
[bpm, rr_cv] = qrs_stats_local(qrs, fs);
m_overlap = coincidence_ratio_local(qrs, qrsM, round(0.06 * fs));

qrsF_win = qrs;
info.best_idx = idx;
if numel(source_bank) >= idx && isfield(source_bank(idx), 'branch')
    info.best_branch = source_bank(idx).branch;
else
    info.best_branch = 'rank1';
end
if numel(source_bank) >= idx && isfield(source_bank(idx), 'score')
    info.best_score = source_bank(idx).score;
else
    info.best_score = NaN;
end
info.best_bpm = bpm;
info.best_rr_cv = rr_cv;
info.best_qrs_num = numel(qrs);
info.best_m_overlap = m_overlap;
info.all_scores = info.best_score;
info.all_bpm = bpm;
info.all_rr_cv = rr_cv;
info.all_m_overlap = m_overlap;
info.all_qrs_num = numel(qrs);
info.all_qrs = {qrs};
end

%% ========================================================================
% local helpers
%% ========================================================================
function window_info = init_window_info_local(W_bank, prior_info)
window_info = struct();
window_info.detected_qrs = 0;
window_info.message = '';
window_info.qrsM = [];
window_info.qrsM_count = 0;
window_info.qrs_samples_local = [];
window_info.best_branch = 'none';
window_info.best_idx = NaN;
window_info.best_bpm = NaN;
window_info.best_score = -inf;
window_info.bank_info = struct();
window_info.validity = struct('score', NaN, 'state', 'NA', 'reason', '');
window_info.W_bank_updated = W_bank;
window_info.W_update_info = struct('did_update', false);
window_info.prior_update = prior_info;
window_info.Se_bank = [];
window_info.source_bank = struct([]);
window_info.y_best = [];
% V4：全部候选源的当前窗口观测
window_info.candidate_observations = struct([]);
window_info.candidate_diag = struct();
end

% function xt = build_delay_embedding_local(Xr, R)
% [Nsignal, Nsample] = size(Xr);
% xt = zeros((2*R + 1) * Nsignal, Nsample);
% for k = 1:Nsignal
%     x = Xr(k, :);
%     for r = -R:R
%         row = (k-1)*(2*R+1) + (r+R+1);
%         if r < 0
%             s = abs(r);
%             xt(row, :) = [x(1)*ones(1,s), x(1:end-s)];
%         elseif r > 0
%             s = r;
%             xt(row, :) = [x(s+1:end), x(end)*ones(1,s)];
%         else
%             xt(row, :) = x;
%         end
%     end
% end
% xt = xt - mean(xt, 2) * ones(1, Nsample);
% end
function xt = build_delay_embedding_local(Xr, R)
% ============================================================
% Construct delay embedding using exactly the same definition
% as yanchibaihua3.
%
% Input:
%   Xr : [Nsignal × Nsample]
%   R  : delay expansion factor
%
% Output:
%   xt : [(2R+1)*Nsignal × Nsample]
%
% Per-channel row order:
%   future R samples
%   ...
%   future 1 sample
%   current sample
%   past 1 sample
%   ...
%   past R samples
%
% Boundary handling:
%   zero padding, identical to yanchibaihua3
% ============================================================

if nargin < 2 || isempty(R)
    R = 1;
end

if ~isnumeric(Xr) || ndims(Xr) ~= 2
    error('Xr must be a two-dimensional numeric matrix.');
end

if ~isscalar(R) || ~isfinite(R) || R < 0 || round(R) ~= R
    error('R must be a nonnegative integer.');
end

[Nsignal, Nsample] = size(Xr);

if Nsignal < 1 || Nsample < 1
    error('Xr must not be empty.');
end

if Nsample <= R
    error('Nsample=%d must be greater than R=%d.', ...
        Nsample, R);
end

expanded_rows = (2 * R + 1) * Nsignal;
xt = zeros(expanded_rows, Nsample);

for k = 1:Nsignal

    rows = (k - 1) * (2 * R + 1) + ...
        (1:(2 * R + 1));

    x = double(Xr(k, :));

    % 与 yanchibaihua3 完全相同的 Toeplitz 定义
    first_column = [ ...
        x((R + 1):-1:1), ...
        zeros(1, R)];

    first_row = [ ...
        x((R + 1):end), ...
        zeros(1, R)];

    xt(rows, :) = toeplitz(first_column, first_row);
end

% 与 yanchibaihua3 相同：每个扩展通道独立去均值
xt_mean = mean(xt, 2);
xt = xt - xt_mean * ones(1, Nsample);

% 数值安全检查
if any(~isfinite(xt(:)))
    error('Delay embedding contains NaN or Inf.');
end

end

function qrs_out = sanitize_qrs_samples_local(qrs_in, n_samples, fs)
qrs_out = round(qrs_in(:));
qrs_out = qrs_out(isfinite(qrs_out) & qrs_out >= 1 & qrs_out <= n_samples);
if isempty(qrs_out)
    return;
end
qrs_out = sort(unique(qrs_out));
min_interval = round(0.25 * fs);
keep = true(size(qrs_out));
for i = 2:numel(qrs_out)
    if qrs_out(i) - qrs_out(i-1) < min_interval
        keep(i) = false;
    end
end
qrs_out = qrs_out(keep);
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
hit = false(numel(qrs1),1);
for i = 1:numel(qrs1)
    hit(i) = any(abs(qrs2 - qrs1(i)) <= tol_samples);
end
ratio = mean(hit);
end

function window_info = finish_info_local(window_info, stage_names, t_stage, t_all)
window_info.time_names = stage_names;
window_info.time_stages = t_stage;
window_info.time_total = sum(t_stage);
window_info.call_total = toc(t_all);
end

function cfg = fill_cfg_local(cfg)
cfg = set_default_local(cfg, 'delay_R', 1);
cfg = set_default_local(cfg, 'whiten_drop_ratio', 0);
cfg = set_default_local(cfg, 'enable_source_selection', true);
cfg = set_default_local(cfg, 'source_selection_mode', 'track');  % 'track' or 'legacy'
cfg = set_default_local(cfg, 'source_switch_margin', 0.12);
cfg = set_default_local(cfg, 'source_min_accept_score', 0.20);
cfg = set_default_local(cfg, 'source_fallback_mode', 'rank1');
cfg = set_default_local(cfg, 'enable_validity', true);
cfg = set_default_local(cfg, 'enable_validity_gating', false);
cfg = set_default_local(cfg, 'enable_W_update', false);
cfg = set_default_local(cfg, 'alpha', 0.03);
cfg = set_default_local(cfg, 'rr_min', 0.25);
cfg = set_default_local(cfg, 'rr_max', 1.20);
cfg = set_default_local(cfg, 'valid_th', 0.72);
cfg = set_default_local(cfg, 'invalid_th', 0.42);
cfg = set_default_local(cfg, 'default_bpm', 145);
cfg = set_default_local(cfg, 'bpm_tol_init', 28);
cfg = set_default_local(cfg, 'bpm_tol_track', 18);
cfg = set_default_local(cfg, 'bpm_jump_track', 20);
cfg = set_default_local(cfg, 'rr_cv_track', 0.25);
cfg = set_default_local(cfg, 'rr_cv_bad', 0.45);
cfg = set_default_local(cfg, 'm_overlap_tol_sec', 0.06);
cfg = set_default_local(cfg, 'm_overlap_track', 0.20);
cfg = set_default_local(cfg, 'm_overlap_bad', 0.35);
cfg = set_default_local(cfg, 'energy_ratio_bad', 2.5);

% V4 Step 1.6 amplitude observation settings.
% The candidate builder owns the calculation; this layer only forwards cfg.
cfg = set_default_local(cfg, 'amp_cv_good', 0.25);
cfg = set_default_local(cfg, 'amp_cv_bad', 0.70);
cfg = set_default_local(cfg, 'amp_neutral_score', 0.50);
cfg = set_default_local(cfg, 'w_amp', 0.02);

cfg = set_default_local(cfg, 'bank_score_gain', 1.0);
end

function s = set_default_local(s, name, value)
if ~isfield(s, name) || isempty(s.(name))
    s.(name) = value;
end
end

function v = get_field_or_default_local(s, field_name, default_value)
if isstruct(s) && isfield(s, field_name) && ~isempty(s.(field_name))
    v = s.(field_name);
else
    v = default_value;
end
end

function v = get_num_field_local(s, f, v0)
if isstruct(s) && isfield(s, f) && ~isempty(s.(f))
    v = s.(f);
else
    v = v0;
end
end
