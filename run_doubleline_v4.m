function [qrsF, offline_info, online_info, total_info] = run_doubleline_v4(ECG, fs, cfg)
if nargin < 3 || isempty(cfg)
    cfg = struct();
end
cfg = fill_cfg_local(cfg);

%% ---------- timing parameters ----------
off_win  = cfg.offline_window_sec;
off_step = cfg.offline_update_step_sec;
on_win   = cfg.online_window_sec;
on_step  = cfg.online_step_sec;

off_win_s  = round(off_win  * fs);
off_step_s = round(off_step * fs);
on_win_s   = round(on_win   * fs);
on_step_s  = round(on_step  * fs);

CONSISTENCY_WINDOWS = cfg.consistency_windows;
MATCH_TOLERANCE = round(cfg.match_tolerance_sec * fs);
MIN_QRS_INTERVAL = round(cfg.min_qrs_interval_sec * fs);

N = size(ECG, 1);
signal_total_time = N / fs;

%% ---------- switches ----------
enable_source_selection     = cfg.enable_source_selection;
enable_temporal_consistency = cfg.enable_temporal_consistency;
enable_tail_release         = cfg.enable_tail_release;
enable_first_window_seed    = cfg.enable_first_window_seed;
enable_trace                = cfg.enable_trace;
verbose                     = cfg.verbose;

%% ---------- outputs ----------
qrsF = [];

offline_info = struct();
offline_info.count = 0;
offline_info.durations = [];
offline_info.start_times = [];
offline_info.bank_size = [];
offline_info.valid = [];
offline_info.messages = {};

online_info = struct();
online_info.count = 0;
% ============================================================
% V4 Step 1 candidate-observation diagnostics
% ============================================================
online_info.v4_candidate_ready = false(0,1);
online_info.v4_candidate_count = zeros(0,1);
online_info.v4_valid_candidate_count = zeros(0,1);
online_info.v4_best_observation_score = zeros(0,1);

online_info.start_times = [];
online_info.durations = [];
online_info.real_time_ratios = [];
online_info.detected_qrs_per_window = [];
online_info.best_branch = {};
online_info.best_idx = [];
online_info.best_score = [];
online_info.best_bpm = [];
online_info.selection_mode = {};

offline_info.ablation = cfg;
online_info.ablation = cfg;

total_info = struct();
total_info.total_data_duration = signal_total_time;
total_info.total_processing_time = 0;
total_info.ablation = cfg;

online_info.validity_score = [];
online_info.validity_state = {};
online_info.validity_time_sec = [];
online_info.update_request = false(0,1);
online_info.update_request_time_sec = [];
online_info.update_request_reason = {};

online_trace = struct([]);

%% ---------- state ----------
t_now = 1;
window_buffer = {};
tic_total = tic;

prior_info = struct();
prior_info.last_bpm = NaN;
prior_info.last_best_idx = NaN;
prior_info.last_best_branch = 'none';
prior_info.last_src_template = [];
prior_info.last_src_std = NaN;
prior_info.invalid_streak = 0;
prior_info.track_streak = 0;
% Reserved for temporal_source_tracker_v4; inactive in Step 1.6.
prior_info.tracker_state = struct();

%% ============================================================
% Main loop: periodic offline update
%% ============================================================
while t_now + off_win_s - 1 <= N
    %% ---------- 1. Offline update ----------
    offline_info.count = offline_info.count + 1;
    offline_info.start_times(end+1,1) = t_now / fs;

    idx_off = t_now : (t_now + off_win_s - 1);
    ECG_off = ECG(idx_off, :);

    if verbose
        fprintf('\n[ABL-OFFLINE] #%d | off=[%.1f, %.1f]s | SS=%d TC=%d\n', ...
            offline_info.count, idx_off(1)/fs, idx_off(end)/fs, ...
            enable_source_selection, enable_temporal_consistency);
    end

    tic_off = tic;
    try
        [Qm, wm, Qf, ~, ~, ~, ~, offline_debug, source_bank, W_bank] = ...
            offline_ICA_block(ECG_off, fs,cfg); %#ok<ASGLU>
        offline_ok = ~(isempty(source_bank) || isempty(W_bank));
        offline_msg = 'OK';
    catch ME
        warning('offline_ICA_block failed at %.2fs: %s', t_now/fs, ME.message);
        Qm = [];
        wm = [];
        Qf = [];
        source_bank = struct([]);
        W_bank = [];
        offline_ok = false;
        offline_msg = ME.message;
    end

    offline_dt = toc(tic_off);
    offline_info.durations(end+1,1) = offline_dt;
    offline_info.valid(end+1,1) = offline_ok;
    offline_info.messages{end+1,1} = offline_msg;

    if offline_ok
        offline_info.bank_size(end+1,1) = size(W_bank, 1);
        if verbose
            fprintf('[ABL-OFFLINE-OK] dt=%.3fs | bank=%d\n', offline_dt, size(W_bank,1));
        end
    else
        offline_info.bank_size(end+1,1) = 0;
        if verbose
            fprintf('[ABL-OFFLINE-INVALID] skip this update period.\n');
        end
        t_now = t_now + off_step_s;
        continue;
    end

    %% reset source identity at each new offline bank
    % The source_bank order may change after each offline update. Therefore,
    % last_best_idx must not be inherited across offline periods.
    prior_info.last_best_idx = NaN;
    prior_info.last_best_branch = 'none';

    %% online period for current parameter set
    t_on_start = t_now + off_win_s;
    t_param_expire = t_now + off_win_s + off_step_s;

    if enable_temporal_consistency
        if numel(window_buffer) > 1
            window_buffer = window_buffer(end);
        end
    else
        window_buffer = {};
    end

    %% ---------- 2. Online sliding windows ----------
    while t_on_start + on_win_s - 1 <= N && t_on_start < t_param_expire
        online_info.count = online_info.count + 1;
        online_info.start_times(end+1,1) = t_on_start / fs;

        idx_on = t_on_start : (t_on_start + on_win_s - 1);
        ECG_on = ECG(idx_on, :);

        tic_on = tic;
        try
            [qrsF_win, window_info] = online_process_v4( ...
                ECG_on, fs, Qm, wm, Qf, source_bank, W_bank, prior_info, cfg);

            % Current ablation defaults keep W update disabled.
            if cfg.enable_W_update && isfield(window_info, 'W_bank_updated') && ...
                    ~isempty(window_info.W_bank_updated) && ...
                    isequal(size(window_info.W_bank_updated), size(W_bank))
                W_bank = window_info.W_bank_updated;
            end
            %% ---------- V4 Step 1 candidate diagnostics ----------

candidate_obs = get_field_or_default_local( ...
    window_info, ...
    'candidate_observations', ...
    struct([]));

candidate_ready = ~isempty(candidate_obs);
candidate_count = numel(candidate_obs);
valid_candidate_count = 0;
best_observation_score = NaN;

if candidate_ready

    % 有效候选数量
    if isfield(candidate_obs, 'is_valid')
        valid_flags = [candidate_obs.is_valid];
        valid_candidate_count = sum(logical(valid_flags));
    end

    % 当前窗口最佳纯观测分数
    if isfield(candidate_obs, 'observation_score')
        observation_scores = ...
            [candidate_obs.observation_score];

        observation_scores = ...
            observation_scores(isfinite(observation_scores));

        if ~isempty(observation_scores)
            best_observation_score = ...
                max(observation_scores);
        end
    end
end

online_info.v4_candidate_ready(end+1,1) = ...
    candidate_ready;

online_info.v4_candidate_count(end+1,1) = ...
    candidate_count;

online_info.v4_valid_candidate_count(end+1,1) = ...
    valid_candidate_count;
online_info.v4_best_observation_score(end+1,1) = ...
    best_observation_score;

        catch ME
            warning('online_process_v4 failed at %.2fs: %s', ...
                t_on_start/fs, ME.message);
            qrsF_win = [];
            window_info = struct();
            window_info.detected_qrs = 0;
            window_info.validity = struct('score',NaN,'state','NA','reason','online_failed', ...
                'bpm',NaN,'rr_cv',NaN,'m_overlap',NaN);
            window_info.bank_info = struct();
        end
        online_dt = toc(tic_on);

        %% validity diagnostic only
        if cfg.enable_validity && isfield(window_info, 'validity') && ~isempty(window_info.validity)
            v = window_info.validity;
            online_info.validity_score(end+1,1) = get_field_or_default_local(v, 'score', NaN);
            online_info.validity_state{end+1,1} = get_field_or_default_local(v, 'state', 'NA');
            online_info.validity_time_sec(end+1,1) = t_on_start / fs;

            if isfield(window_info, 'prior_update') && ~isempty(window_info.prior_update)
                prior_info = window_info.prior_update;
            end

            [request_update, request_reason] = make_update_request_local(v, prior_info, cfg);
            online_info.update_request(end+1,1) = request_update;
            online_info.update_request_time_sec(end+1,1) = t_on_start / fs;
            online_info.update_request_reason{end+1,1} = request_reason;

            if verbose
                fprintf('[ABL-VALIDITY] t=%6.1fs | %-7s | s=%.3f | req=%d\n', ...
                    t_on_start/fs, online_info.validity_state{end}, online_info.validity_score(end), request_update);
            end
        end

        %% online statistics
        online_info.durations(end+1,1) = online_dt;
        online_info.real_time_ratios(end+1,1) = online_dt / on_step;
        online_info.detected_qrs_per_window(end+1,1) = ...
            get_field_or_default_local(window_info, 'detected_qrs', numel(qrsF_win));

        bank_info = get_field_or_default_local(window_info, 'bank_info', struct());
        online_info.best_branch{end+1,1} = get_field_or_default_local(bank_info, 'best_branch', 'none');
        online_info.best_idx(end+1,1)    = get_field_or_default_local(bank_info, 'best_idx', NaN);
        online_info.best_score(end+1,1)  = get_field_or_default_local(bank_info, 'best_score', NaN);
        online_info.best_bpm(end+1,1)    = get_field_or_default_local(bank_info, 'best_bpm', NaN);
        online_info.selection_mode{end+1,1} = get_field_or_default_local(bank_info, 'selection_mode', 'unknown');

        %% optional light trace
        if enable_trace
            trace_item = make_trace_item_local(t_on_start, on_win_s, qrsF_win, window_info);
            online_trace = append_struct_local(online_trace, trace_item); %#ok<AGROW>
        end

        %% local QRS -> global QRS and merge
        if ~isempty(qrsF_win)
            qrsF_global = round(qrsF_win(:)) + t_on_start - 1;

            if enable_temporal_consistency
                win_data = struct();
                win_data.samples = qrsF_global;
                win_data.start_time = t_on_start;
                win_data.end_time = t_on_start + on_win_s - 1;
                window_buffer{end+1} = win_data;

                if numel(window_buffer) > max(3, CONSISTENCY_WINDOWS + 1)
                    window_buffer(1) = [];
                end

                % Legacy compatibility: the first effective window can seed outputs.
                % For strict consistency ablation, set cfg.enable_first_window_seed=false.
                if enable_first_window_seed && (online_info.count == 1 || numel(window_buffer) == 1)
                    qrsF = merge_qrs_detections(qrsF, qrsF_global, MIN_QRS_INTERVAL);
                end

                if numel(window_buffer) >= CONSISTENCY_WINDOWS
                    qrs_confirmed = check_consistency(window_buffer, CONSISTENCY_WINDOWS, MATCH_TOLERANCE);
                    if ~isempty(qrs_confirmed)
                        qrsF = merge_qrs_detections(qrsF, qrs_confirmed, MIN_QRS_INTERVAL);
                    end
                end
            else
                qrsF = merge_qrs_detections(qrsF, qrsF_global, MIN_QRS_INTERVAL);
            end
        end

        t_on_start = t_on_start + on_step_s;
    end

    %% ---------- 3. Tail release for current parameter period ----------
    if enable_temporal_consistency && enable_tail_release && ~isempty(window_buffer)
        qrs_left = check_consistency(window_buffer, 1, round(1.5 * MATCH_TOLERANCE));
        if ~isempty(qrs_left)
            qrsF = merge_qrs_detections(qrsF, qrs_left, MIN_QRS_INTERVAL);
        end
    end

%     if cfg.verbose
%     fprintf(['[DELAY-CHECK] channels=%d | R=%d | ', ...
%         'xt=%dx%d | Qf=%dx%d | W_bank=%dx%d\n'], ...
%         size(Xr_ch,1), R, ...
%         size(xt,1), size(xt,2), ...
%         size(Qf,1), size(Qf,2), ...
%         size(W_bank,1), size(W_bank,2));
%     end

    t_now = t_now + off_step_s;
end

%% ---------- final clean ----------
qrsF = final_clean_qrs_local(qrsF, MIN_QRS_INTERVAL);

%% ---------- total statistics ----------
total_info.total_processing_time = toc(tic_total);
total_info.total_qrs = numel(qrsF);
total_info.offline_count = offline_info.count;
total_info.online_count = online_info.count;
total_info.online_trace = online_trace;

total_info.enable_source_selection = enable_source_selection;
total_info.enable_temporal_consistency = enable_temporal_consistency;
total_info.enable_first_window_seed = enable_first_window_seed;
total_info.enable_tail_release = enable_tail_release;
total_info.enable_validity_gating = cfg.enable_validity_gating;
total_info.enable_W_update = cfg.enable_W_update;

if ~isempty(offline_info.durations)
    total_info.avg_offline_time = mean(offline_info.durations);
    total_info.max_offline_time = max(offline_info.durations);
    total_info.p95_offline_time = prctile(offline_info.durations, 95);
    total_info.offline_update_success = sum(offline_info.durations <= off_step) / numel(offline_info.durations) * 100;
else
    total_info.avg_offline_time = NaN;
    total_info.max_offline_time = NaN;
    total_info.p95_offline_time = NaN;
    total_info.offline_update_success = NaN;
end

if ~isempty(online_info.durations)
    total_info.avg_online_time = mean(online_info.durations);
    total_info.std_online_time = std(online_info.durations);
    total_info.min_online_time = min(online_info.durations);
    total_info.max_online_time = max(online_info.durations);
    total_info.p95_online_time = prctile(online_info.durations, 95);
    total_info.p99_online_time = prctile(online_info.durations, 99);
    total_info.online_real_time_success = sum(online_info.durations <= on_step) / numel(online_info.durations) * 100;
else
    total_info.avg_online_time = NaN;
    total_info.std_online_time = NaN;
    total_info.min_online_time = NaN;
    total_info.max_online_time = NaN;
    total_info.p95_online_time = NaN;
    total_info.p99_online_time = NaN;
    total_info.online_real_time_success = NaN;
end

total_info.online_window_sec = on_win;
total_info.online_step_sec = on_step;
total_info.offline_window_sec = off_win;
total_info.offline_update_step_sec = off_step;

total_info.validity_score = online_info.validity_score;
total_info.validity_state = online_info.validity_state;
total_info.validity_time_sec = online_info.validity_time_sec;

if ~isempty(online_info.validity_state)
    total_info.valid_ratio   = mean(strcmp(online_info.validity_state, 'VALID'));
    total_info.track_ratio   = mean(strcmp(online_info.validity_state, 'TRACK'));
    total_info.invalid_ratio = mean(strcmp(online_info.validity_state, 'INVALID'));
else
    total_info.valid_ratio = NaN;
    total_info.track_ratio = NaN;
    total_info.invalid_ratio = NaN;
end

total_info.update_request = online_info.update_request;
total_info.update_request_time_sec = online_info.update_request_time_sec;
total_info.update_request_reason = online_info.update_request_reason;
if ~isempty(online_info.update_request)
    total_info.update_request_ratio = mean(online_info.update_request);
    total_info.update_request_count = sum(online_info.update_request);
else
    total_info.update_request_ratio = NaN;
    total_info.update_request_count = 0;
end

%% ---------- V4 candidate summary ----------

total_info.v4_candidate_ready = ...
    online_info.v4_candidate_ready;

total_info.v4_candidate_count = ...
    online_info.v4_candidate_count;

total_info.v4_valid_candidate_count = ...
    online_info.v4_valid_candidate_count;

total_info.v4_best_observation_score = ...
    online_info.v4_best_observation_score;

if ~isempty(online_info.v4_candidate_ready)

    total_info.v4_candidate_ready_ratio = ...
        mean(online_info.v4_candidate_ready);

    total_info.v4_mean_candidate_count = ...
        mean(online_info.v4_candidate_count, 'omitnan');

    total_info.v4_mean_valid_candidate_count = ...
        mean( ...
            online_info.v4_valid_candidate_count, ...
            'omitnan');

else

    total_info.v4_candidate_ready_ratio = NaN;
    total_info.v4_mean_candidate_count = NaN;
    total_info.v4_mean_valid_candidate_count = NaN;
end

if verbose
    fprintf('\n========== RUN_DOUBLELINE_ABLATION SUMMARY ==========' );
    fprintf('\nSS=%d | TC=%d | qrs=%d | offline=%d | online=%d\n', ...
        enable_source_selection, enable_temporal_consistency, total_info.total_qrs, ...
        total_info.offline_count, total_info.online_count);
    fprintf('============================================\n');
end

end

%% ========================================================================
% helper: cfg
%% ========================================================================
function cfg = fill_cfg_local(cfg)
cfg = set_default_local(cfg, 'delay_R', 1);
cfg = set_default_local(cfg, 'whiten_drop_ratio', 0);

cfg = set_default_local(cfg, 'offline_window_sec', 10);
cfg = set_default_local(cfg, 'offline_update_step_sec', 20);
cfg = set_default_local(cfg, 'online_window_sec', 5);
cfg = set_default_local(cfg, 'online_step_sec', 0.5);

cfg = set_default_local(cfg, 'enable_source_selection', true);
cfg = set_default_local(cfg, 'source_selection_mode', 'track');  % 'track' or 'legacy'
cfg = set_default_local(cfg, 'source_switch_margin', 0.12);
cfg = set_default_local(cfg, 'source_min_accept_score', 0.20);
cfg = set_default_local(cfg, 'source_fallback_mode', 'rank1');
cfg = set_default_local(cfg, 'enable_temporal_consistency', true);
cfg = set_default_local(cfg, 'enable_first_window_seed', true);  % legacy-compatible
cfg = set_default_local(cfg, 'enable_tail_release', true);       % legacy-compatible
cfg = set_default_local(cfg, 'enable_trace', false);
cfg = set_default_local(cfg, 'verbose', true);

cfg = set_default_local(cfg, 'consistency_windows', 2);
cfg = set_default_local(cfg, 'match_tolerance_sec', 0.05);
cfg = set_default_local(cfg, 'min_qrs_interval_sec', 0.25);

cfg = set_default_local(cfg, 'enable_validity', true);
cfg = set_default_local(cfg, 'enable_validity_gating', false);
cfg = set_default_local(cfg, 'enable_W_update', false);
cfg = set_default_local(cfg, 'enable_early_offline', false);

cfg = set_default_local(cfg, 'alpha', 0.03);
cfg = set_default_local(cfg, 'valid_th', 0.72);
cfg = set_default_local(cfg, 'invalid_th', 0.42);
cfg = set_default_local(cfg, 'invalid_trigger_streak', 3);
cfg = set_default_local(cfg, 'default_bpm', 145);
cfg = set_default_local(cfg, 'rr_min', 0.25);
cfg = set_default_local(cfg, 'rr_max', 1.20);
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
cfg = set_default_local(cfg, 'amp_cv_good', 0.25);
cfg = set_default_local(cfg, 'amp_cv_bad', 0.70);
cfg = set_default_local(cfg, 'amp_neutral_score', 0.50);
cfg = set_default_local(cfg, 'w_amp', 0.02);

% Temporal tracker remains disabled until the next development step.
cfg = set_default_local(cfg, 'enable_v4_temporal_tracker', false);

cfg = set_default_local(cfg, 'bank_score_gain', 1.0);
end

function s = set_default_local(s, name, value)
if ~isfield(s, name) || isempty(s.(name))
    s.(name) = value;
end
end

%% ========================================================================
% helper: update request diagnostic only
%% ========================================================================
function [request_update, reason] = make_update_request_local(v, prior_info, cfg)
request_update = false;
reason = '';
if isstruct(v) && isfield(v, 'state') && strcmp(v.state, 'INVALID') && ...
        get_field_or_default_local(prior_info, 'invalid_streak', 0) >= cfg.invalid_trigger_streak
    request_update = true;
    reason = 'consecutive_invalid';
    return;
end
if isstruct(v) && isfield(v, 'state') && strcmp(v.state, 'TRACK') && ...
        isfield(v, 'score') && isfinite(v.score) && v.score < 0.50
    request_update = true;
    reason = 'low_track_score';
    return;
end
end

%% ========================================================================
% helper: final clean
%% ========================================================================
function qrs_out = final_clean_qrs_local(qrs_in, min_interval)
qrs_out = round(qrs_in(:));
qrs_out = qrs_out(isfinite(qrs_out) & qrs_out > 0);
qrs_out = sort(unique(qrs_out));
if numel(qrs_out) < 2
    return;
end
keep = true(size(qrs_out));
for i = 2:numel(qrs_out)
    if qrs_out(i) - qrs_out(i-1) < min_interval
        keep(i) = false;
    end
end
qrs_out = qrs_out(keep);
end

function v = get_field_or_default_local(s, field_name, default_value)
if isstruct(s) && isfield(s, field_name) && ~isempty(s.(field_name))
    v = s.(field_name);
else
    v = default_value;
end
end

function trace_item = make_trace_item_local(t_on_start, on_win_s, qrsF_win, window_info)
trace_item = struct();
trace_item.t_start = t_on_start;
trace_item.t_end = t_on_start + on_win_s - 1;
trace_item.qrsF_local = qrsF_win(:);
trace_item.qrsF_global = round(qrsF_win(:)) + t_on_start - 1;
trace_item.qrsM_local = get_field_or_default_local(window_info, 'qrsM', []);
trace_item.best_branch = get_field_or_default_local(window_info, 'best_branch', 'none');
trace_item.best_idx = get_field_or_default_local(window_info, 'best_idx', NaN);
trace_item.best_bpm = get_field_or_default_local(window_info, 'best_bpm', NaN);
trace_item.best_score = get_field_or_default_local(window_info, 'best_score', NaN);
trace_item.validity = get_field_or_default_local(window_info, 'validity', struct());
trace_item.bank_info = get_field_or_default_local(window_info, 'bank_info', struct());
trace_item.candidate_observations = ...
    get_field_or_default_local( ...
        window_info, ...
        'candidate_observations', ...
        struct([]));

trace_item.candidate_diag = ...
    get_field_or_default_local( ...
        window_info, ...
        'candidate_diag', ...
        struct());

end

function out = append_struct_local(out, item)
if isempty(out)
    out = item;
    return;
end
% normalize fields to avoid MATLAB struct-assignment errors
f1 = fieldnames(out);
f2 = fieldnames(item);
allf = unique([f1; f2]);
for i = 1:numel(allf)
    f = allf{i};
    if ~isfield(out, f)
        [out.(f)] = deal([]);
    end
    if ~isfield(item, f)
        item.(f) = [];
    end
end
out(end+1,1) = item;
end
