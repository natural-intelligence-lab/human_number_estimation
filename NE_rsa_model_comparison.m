%% RSA of numerosity: neural RDMs and number-line model comparison
%
% Analyses in this file
%   Fig. 3D     Cross-validated comparison of the four number-line models
%               (1L, 1W, 2S, 2D), and the robustness check over the tail
%               scale c of the second system (Methods)
%   Fig. 3E,F   Time-resolved fit of the two-system family and the
%               individuated range k*(t)
%
% Pipeline
%   1. Load spikes, behavior and region labels of each participant (dot task)
%   2. Bin firing rates in two epochs and concatenate them per participant
%        epoch 1   aligned to dot onset     cfg.DOT_WIN
%        epoch 2   aligned to delay onset   cfg.DELAY_WIN
%      The dots stayed on for 1500 ms in the participants who viewed 1 to 16
%      dots and for 1250 ms in those who viewed 1 to 10 dots. Two epochs put
%      all participants on a common time axis.
%   3. Compute a split-half cross-validated correlation-distance RDM for
%      each participant and time bin
%   4. Compare the number-line models (NE_fourModelCV) and trace the
%      individuated range over time (NE_familyFitK)
%
% Requirements
%   NE_fourModelCV.m and NE_familyFitK.m on the MATLAB path
%   Statistics and Machine Learning Toolbox
%   MATLAB R2016b or later (local functions in scripts)

clear; clc;

%% ===== 1. Settings =====
cfg = struct();
cfg.DATA_ROOT = '';      % data folder with one subfolder per participant (<ID>/dot/*.mat)
cfg.FIG_ROOT  = '';      % folder where figures are saved
cfg.TAG       = 'all';   % suffix of the result files and name of the figure subfolder

% Participants and the numerosities each of them viewed
cfg.PATIENTS  = {'YFF','YFI','YFJ','YFK','YFL','YFM', ...
                 'YFR','YFS','YFT','YFU'};
cfg.NUM_RANGE = { 1:16, 1:16, 1:16, 1:16, 1:16, 1:16, ...
                  1:10, 1:10, 1:10, 1:10 };
cfg.SKIP_SUBJ = 2;         % participant index left out of the analysis
cfg.DROP_SUBJ = 5;         % participant index with trials to remove
cfg.DROP_ROWS = 120:160;   % rows of the behavior array removed for DROP_SUBJ

% Columns of the behavior array (times in ms)
cfg.COL_TDOT     = 2;      % dot onset
cfg.COL_DELAYEND = 3;      % delay end
cfg.COL_DOTNUM   = 12;     % numerosity
cfg.DELAY_MS     = 500;    % blank delay after the dots, so delay onset = delay end - DELAY_MS

% Epochs and binning
cfg.BIN_MS    = 100;
cfg.DOT_WIN   = [-500 1250];   % relative to dot onset (dot duration common to all participants)
cfg.DELAY_WIN = [0 2200];      % relative to delay onset
cfg.SEAM_MS   = 1250;          % delay onset on the concatenated time axis
SEAM_T        = 1300;          % value of the time axis where the delay epoch starts

% Smoothing (Gaussian kernel, applied within each epoch)
cfg.SMOOTH_SIGMA_BINS = 2;
kx = -(3*cfg.SMOOTH_SIGMA_BINS):(3*cfg.SMOOTH_SIGMA_BINS);
cfg.GAUSS_K = exp(-kx.^2 / (2*cfg.SMOOTH_SIGMA_BINS^2));
cfg.GAUSS_K = cfg.GAUSS_K / sum(cfg.GAUSS_K);

% RDM
cfg.N_CV_SPLITS = 20;      % random split halves averaged per RDM
cfg.SEED        = 1;       % random seed for the split halves in section 2

% Brain regions. One label per neuron is stored in cfg.REGION_VAR.
% List a subset in KEEP_REGIONS to restrict the population.
cfg.REGION_VAR    = 'regionsVect';
cfg.REGION_LABELS = {'hpc','ent','acc','ofc','thal','para-hpc','amy'};
cfg.KEEP_REGIONS  = cfg.REGION_LABELS;

% Tail scale of the second system in the two-system models, set from behavior
% (Fig. 1F). c = sigma_b / w, where sigma_b is the SD of estimates in the
% subitizing range (N = 1 to 4) and w is the slope of the SD above the
% breakpoint of the threshold-linear fit.
sigB  = mean([0.095 0.000 0.051 0.000]);
wB    = 0.129;
tailC = sigB / wB;

% Which of the heavy sections to run
RUN_FOUR_MODEL_CV = true;   % section 4  (Fig. 3D)
RUN_TAIL_GRID     = true;   % section 4b (robustness over c)
RUN_FAMILY_FIT    = true;   % section 5  (Fig. 3E,F)

% Participant groups
N_SUBJ = numel(cfg.PATIENTS);
is16   = cellfun(@(r) numel(r) >= 16, cfg.NUM_RANGE);
COH_A  = setdiff(find(is16),  cfg.SKIP_SUBJ);   % numbers 1 to 16, dots on for 1500 ms
COH_B  = setdiff(find(~is16), cfg.SKIP_SUBJ);   % numbers 1 to 10, dots on for 1250 ms

FIG_DIR = [fullfile(cfg.FIG_ROOT, cfg.TAG) filesep];
if ~exist(FIG_DIR, 'dir'), mkdir(FIG_DIR); end

%% ===== 2. Firing rates and neural RDMs per participant =====
FR       = cell(N_SUBJ, 1);   % firing rates [neurons x trials x bins], z-scored and smoothed
TRL      = cell(N_SUBJ, 1);   % numerosity of each trial
rdm_spl  = cell(N_SUBJ, 1);   % RDM [numbers x numbers x bins]
tvec_spl = [];                % bin centers on the concatenated time axis (ms)
regionTally = struct('subj', {}, 'labels', {}, 'keep', {});

rng(cfg.SEED);
for s = 1:N_SUBJ
    if s == cfg.SKIP_SUBJ, continue; end
    numRange = cfg.NUM_RANGE{s};
    fprintf('\n[S%d/%s] numbers %d-%d\n', s, cfg.PATIENTS{s}, numRange(1), numRange(end));

    [behavs, nst, regInfo] = loadSubject(s, cfg);
    if isempty(behavs), continue; end
    regionTally(end+1) = struct('subj', s, 'labels', {regInfo.labels}, 'keep', regInfo.keep); %#ok<SAGROW>
    if isempty(nst), warning('  no neurons left after the region filter, participant skipped'); continue; end

    [fr, trlNums, tvec_spl] = binEpochs(behavs, nst, numRange, cfg);
    if isempty(fr), continue; end

    FR{s}      = fr;
    TRL{s}     = trlNums;
    rdm_spl{s} = splitHalfRDM(fr, trlNums, numRange, cfg.N_CV_SPLITS);
    fprintf('  %d trials x %d neurons x %d bins\n', numel(trlNums), size(fr, 1), size(fr, 3));
end
printRegionSummary(regionTally, cfg);

save(['rsa_v3_results_' cfg.TAG '.mat'], 'rdm_spl', 'tvec_spl', 'cfg', 'COH_A', 'COH_B', 'regionTally');

%% ===== 3. Options shared by the model analyses =====
NFOLD = 3;                                  % trial folds per numerosity
cfgCV = cfg; cfgCV.N_CV_SPLITS = 10;        % split halves per RDM when RDMs come from a subset of trials

% Split function: repetition r and test fold f give train and test RDMs per participant
splitFcn = @(r, f) makeSplitRDMs(r, f, FR, TRL, cfg.NUM_RANGE, cfgCV, NFOLD);

%% ===== 4. Cross-validated comparison of the four models (Fig. 3D) =====
if RUN_FOUR_MODEL_CV
    optsCV = struct('nRep', 20, 'nFold', NFOLD, 'seamMs', SEAM_T, 'fixWin', [300 Inf], ...
                    'tail', 'weber', 'tailScale', tailC, ...
                    'nPerm', 200, 'plotFrom', 0, 'figDir', FIG_DIR);
    Gcv = NE_fourModelCV(splitFcn, [COH_B COH_A], tvec_spl, optsCV);
    save(['fourModelCV_results_' cfg.TAG '.mat'], 'Gcv', 'optsCV', 'cfgCV', 'tailC', 'sigB', 'wB');

    % ---- 4b. Robustness: the same comparison across tail scales ----
    % c = 0 places every numerosity beyond k at one position (flat tail).
    if RUN_TAIL_GRID
        cGrid = [0 tailC 1 2 4];
        Gc    = cell(size(cGrid));
        for i = 1:numel(cGrid)
            o = optsCV; o.tailScale = cGrid(i); o.doPlot = false;
            if cGrid(i) == 0, o.tail = 'flat'; end
            Gc{i} = NE_fourModelCV(splitFcn, [COH_B COH_A], tvec_spl, o);
            fprintf('c = %.2f: CV R2 [1L 1W 2S 2D] = %s | 2D-2S = %+.3f, 2D better in %.0f%% of reps\n', ...
                cGrid(i), mat2str(round(Gc{i}.st.R2, 3)), Gc{i}.st.diffMean(1), 100*Gc{i}.st.diffFrac(1));
        end
        save(['fourModelCV_tailGrid_' cfg.TAG '.mat'], 'Gc', 'cGrid');
    end
end

%% ===== 5. Two-system family fit and individuated range k*(t) (Fig. 3E,F) =====
if RUN_FAMILY_FIT
    optsFam = struct('seamMs', SEAM_T, 'binWin', 400, 'binStep', 50, ...
                     'kRef', 4, 'kList', 1:16, ...        % k = 15 is dropped inside NE_familyFitK
                     'tail', 'weber', 'tailScale', tailC, ...
                     'nPerm', 2000, 'nBoot', 1000, ...
                     'plotFrom', 0, 'figDir', FIG_DIR);
    Gfam = NE_familyFitK(rdm_spl, [COH_A COH_B], tvec_spl, optsFam);
    save(['familyFitK_results_' cfg.TAG '.mat'], 'Gfam', 'optsFam', 'tailC');

    iE = find(Gfam.sig & Gfam.tOut(:) < optsFam.seamMs, 1);   % earliest significant bin, dot period
    iL = find(Gfam.sig, 1, 'last');                           % last significant bin, late delay
    kEarly = NaN; kLate = NaN;
    if ~isempty(iE), kEarly = Gfam.kStar(iE); end
    if ~isempty(iL), kLate  = Gfam.kStar(iL); end
    fprintf('k* early (dot period) = %g, k* late (last significant bin) = %g\n', kEarly, kLate);
end


%% ===================== Local functions =====================

function [behavs, nst, regInfo] = loadSubject(s, cfg)
% Load behavior and spikes of participant s and return the spike times (ms)
% of the neurons in cfg.KEEP_REGIONS.
%   regInfo.labels   region label of every neuron in the file
%   regInfo.keep     logical, neurons that were kept
behavs = []; nst = {};
regInfo = struct('labels', {{}}, 'keep', false(0,1), 'src', '', 'nTotal', 0, 'nKept', 0);

pat     = cfg.PATIENTS{s};
dotDir  = fullfile(cfg.DATA_ROOT, pat, 'dot');
listing = dir(fullfile(dotDir, '*.mat'));
fnames  = {listing.name};

bIdx = find(contains(fnames, 'behavEvents_array'), 1);
sIdx = find(contains(lower(fnames), 'dot') & ~contains(fnames, 'behavEvents'), 1);
if isempty(sIdx), sIdx = find(contains(lower(fnames), 'spikes'), 1); end
if isempty(bIdx) || isempty(sIdx), warning('[%s] file not found', pat); return; end

% Behavior
behavs = loadVar(fullfile(dotDir, fnames{bIdx}), 'behavs');
if isempty(behavs), warning('[%s] no behavior', pat); behavs = []; return; end
behavs = double(behavs);
if s == cfg.DROP_SUBJ
    drop = cfg.DROP_ROWS(cfg.DROP_ROWS <= size(behavs, 1));
    behavs(drop, :) = [];
    fprintf('  dropped %d trials\n', numel(drop));
end

% Spikes: neurons x time (1 ms resolution), converted to spike times
spk = loadVar(fullfile(dotDir, fnames{sIdx}), 'spikes');
if isempty(spk), warning('[%s] no spikes', pat); behavs = []; return; end
if ~issparse(spk), spk = sparse(double(spk)); end
nNeu = size(spk, 1);
nst  = cell(nNeu, 1);
for n = 1:nNeu
    [~, c] = find(spk(n, :));
    nst{n} = double(c);
end

% Region filter: one label per row of the spike matrix
[regLab, regSrc] = loadRegions(dotDir, fnames, cfg);
if isempty(regLab)
    error('[%s] no region labels (variable %s) found in %s', pat, cfg.REGION_VAR, dotDir);
end
if numel(regLab) ~= nNeu
    error('[%s] %d region labels but %d neurons in the spike matrix', pat, numel(regLab), nNeu);
end
keepN = ismember(regLab, lower(cfg.KEEP_REGIONS));
nst   = nst(keepN);

regInfo.labels = regLab;  regInfo.keep  = keepN;  regInfo.src = regSrc;
regInfo.nTotal = nNeu;    regInfo.nKept = nnz(keepN);
fprintf('  %d neurons in file, %d kept\n', nNeu, nnz(keepN));
end


function [labels, src] = loadRegions(dotDir, fnames, cfg)
% Find the .mat file that holds the region labels (cfg.REGION_VAR, or any
% variable whose name contains 'region') and harmonize the label names.
labels = {}; src = '';
for k = 1:numel(fnames)
    f = fullfile(dotDir, fnames{k});
    try
        info = whos('-file', f);
    catch
        continue;
    end
    vn  = {info.name};
    hit = find(strcmpi(vn, cfg.REGION_VAR), 1);
    if isempty(hit), hit = find(contains(lower(vn), 'region'), 1); end
    if isempty(hit), continue; end
    S = load(f, vn{hit});
    labels = S.(vn{hit});
    src    = fnames{k};
    break;
end
if isempty(labels), return; end
if isstring(labels) || ischar(labels) || iscategorical(labels), labels = cellstr(labels); end
labels = strtrim(lower(labels(:)));
labels(strcmp(labels, 'ofc/vmpfc')) = {'ofc'};
labels(strcmp(labels, 'thalamus'))  = {'thal'};
end


function data = loadVar(filepath, varname)
% Load the variable whose name contains varname (first variable if none does).
data = [];
try
    raw = load(filepath);
    fn  = fieldnames(raw);
    idx = find(contains(fn, varname, 'IgnoreCase', true), 1);
    if isempty(idx), idx = 1; end
    data = raw.(fn{idx});
    return;
catch
end
try
    info = h5info(filepath);
    data = h5read(filepath, ['/' info.Datasets(1).Name]);
catch e
    warning('loadVar: %s', e.message);
end
end


function printRegionSummary(regionTally, cfg)
% Neuron counts per region over all loaded participants.
if isempty(regionTally), return; end
allLab = vertcat(regionTally.labels);
fprintf('\n===== Neurons by region (%d participants loaded) =====\n', numel(regionTally));
nKept = 0;
for L = cfg.REGION_LABELS
    nL = nnz(strcmp(allLab, L{1}));
    if nL == 0, continue; end
    if ismember(L{1}, lower(cfg.KEEP_REGIONS))
        tag = 'kept'; nKept = nKept + nL;
    else
        tag = 'dropped';
    end
    fprintf('  %-9s %4d  %s\n', L{1}, nL, tag);
end
nOther = nnz(~ismember(allLab, cfg.REGION_LABELS));
if nOther > 0, fprintf('  %-9s %4d  dropped (label not in cfg.REGION_LABELS)\n', 'other', nOther); end
fprintf('  total kept: %d of %d neurons\n', nKept, numel(allLab));
fprintf('  per participant (kept/all): ');
for i = 1:numel(regionTally)
    fprintf('S%d %d/%d  ', regionTally(i).subj, nnz(regionTally(i).keep), numel(regionTally(i).keep));
end
fprintf('\n');
end


function [fr, trlNums, tvec] = binEpochs(behavs, nst, numRange, cfg)
% Firing rates in two concatenated epochs.
%   epoch 1   aligned to dot onset     cfg.DOT_WIN
%   epoch 2   aligned to delay onset   cfg.DELAY_WIN
% Each neuron is z-scored with one mean and SD over all trials and bins of
% both epochs. Smoothing is applied within each epoch, never across the seam.
%   fr        [neurons x trials x bins]
%   trlNums   numerosity of each trial
%   tvec      bin centers (ms from dot onset; epoch 2 is shifted so that
%             delay onset sits at cfg.SEAM_MS)
fr = []; trlNums = [];
B    = cfg.BIN_MS;
nNeu = numel(nst);

edges   = {cfg.DOT_WIN(1):B:cfg.DOT_WIN(2), cfg.DELAY_WIN(1):B:cfg.DELAY_WIN(2)};
segLen  = cellfun(@(e) numel(e) - 1, edges);
nBins   = sum(segLen);
centers = cellfun(@(e) e(1:end-1) + B/2, edges, 'UniformOutput', false);
tvec    = [centers{1}, cfg.SEAM_MS + centers{2}];

% Anchor times of both epochs for every trial
anchors = [behavs(:, cfg.COL_TDOT), behavs(:, cfg.COL_DELAYEND) - cfg.DELAY_MS];

% Valid trials: numerosity in range and both anchors defined
dn    = behavs(:, cfg.COL_DOTNUM);
valid = ~isnan(dn) & ismember(round(dn), numRange) & ~any(isnan(anchors), 2);
tr    = find(valid);
if isempty(tr), return; end
trlNums = round(dn(tr)).';
nTrials = numel(tr);

cnt = arrayfun(@(x) sum(trlNums == x), numRange);
if min(cnt) < 2, warning('  fewer than 2 trials for some numerosity, participant skipped'); return; end

% Bin spikes and convert to firing rate (Hz)
fr = zeros(nNeu, nTrials, nBins, 'single');
for ti = 1:nTrials
    for n = 1:nNeu
        col = 0;
        for ep = 1:numel(edges)
            h = histcounts(nst{n} - anchors(tr(ti), ep), edges{ep}) * (1000/B);
            fr(n, ti, col + (1:segLen(ep))) = h;
            col = col + segLen(ep);
        end
    end
end

% Z-score per neuron with one mean and SD over the whole trace
for n = 1:nNeu
    v  = double(fr(n, :, :));
    mu = mean(v(:));
    sd = std(v(:));
    if sd > 1e-8, fr(n, :, :) = (fr(n, :, :) - mu) / sd; end
end

% Smooth within each epoch
seg0 = [0 cumsum(segLen)];
for n = 1:nNeu
    for ti = 1:nTrials
        for ep = 1:numel(segLen)
            idx = seg0(ep)+1 : seg0(ep+1);
            fr(n, ti, idx) = conv(squeeze(double(fr(n, ti, idx))), cfg.GAUSS_K', 'same');
        end
    end
end
end


function rdm = splitHalfRDM(fr, trlNums, numRange, nSplits)
% Split-half cross-validated correlation-distance RDM per time bin.
% For each pair of numerosities the trials of each are split at random into
% two halves, and
%     d(i,j) = 0.5 * [ (1 - corr(v_i^1, v_j^2)) + (1 - corr(v_i^2, v_j^1)) ]
% where v is the population vector averaged within a half. The result is
% averaged over nSplits random splits.
%   fr [neurons x trials x bins], returns [numbers x numbers x bins], NaN diagonal
nNum  = numel(numRange);
nBins = size(fr, 3);
rdm   = nan(nNum, nNum, nBins);

for t = 1:nBins
    acc = zeros(nNum);
    cnt = zeros(nNum);
    for sp = 1:nSplits
        D = nan(nNum);
        for i = 1:nNum
            for j = 1:i-1
                idxI = find(trlNums == numRange(i));
                idxJ = find(trlNums == numRange(j));
                nI = numel(idxI); nJ = numel(idxJ);
                if nI < 2 || nJ < 2, continue; end
                pI = idxI(randperm(nI));
                pJ = idxJ(randperm(nJ));
                vi1 = mean(double(fr(:, pI(1:floor(nI/2)),     t)), 2);
                vi2 = mean(double(fr(:, pI(floor(nI/2)+1:end), t)), 2);
                vj1 = mean(double(fr(:, pJ(1:floor(nJ/2)),     t)), 2);
                vj2 = mean(double(fr(:, pJ(floor(nJ/2)+1:end), t)), 2);
                d = 0.5 * ((1 - corr(vi1, vj2)) + (1 - corr(vi2, vj1)));
                D(i, j) = d; D(j, i) = d;
            end
        end
        ok = ~isnan(D);
        acc(ok) = acc(ok) + D(ok);
        cnt(ok) = cnt(ok) + 1;
    end
    R = acc ./ max(cnt, 1);
    R(cnt == 0) = NaN;
    rdm(:, :, t) = R;
end
end


function [RDMS_tr, RDMS_te] = makeSplitRDMs(r, f, FR, TRL, NUM_RANGE, cfg, nFold)
% Train and test RDMs for repetition r and test fold f.
% Within every participant and numerosity, trials are shuffled once per
% repetition and dealt into nFold groups, so each trial is held out exactly
% once per repetition. Train = the other folds.
N = numel(FR);
RDMS_tr = cell(N, 1); RDMS_te = cell(N, 1);
for s = 1:N
    if isempty(FR{s}), continue; end
    rng(100000*r + s);                       % same partition for all folds of one repetition
    trl    = TRL{s};
    foldId = zeros(numel(trl), 1);
    for n = NUM_RANGE{s}
        idx = find(trl == n);
        idx = idx(randperm(numel(idx)));
        foldId(idx) = mod(0:numel(idx)-1, nFold).' + 1;
    end
    te = foldId == f;
    tr = ~te & foldId > 0;
    RDMS_tr{s} = splitHalfRDMfast(FR{s}(:, tr, :), trl(tr), NUM_RANGE{s}, cfg.N_CV_SPLITS);
    RDMS_te{s} = splitHalfRDMfast(FR{s}(:, te, :), trl(te), NUM_RANGE{s}, cfg.N_CV_SPLITS);
end
end


function rdm = splitHalfRDMfast(fr, trl, numRange, nSplits)
% Vectorized version of splitHalfRDM, used for the many RDMs of the model
% cross-validation. Per split, the trials of each numerosity are divided
% into two halves once (shared across pairs) and all pairwise distances come
% from one corr() call. Numerosities with fewer than 2 trials are left NaN.
%   fr [neurons x trials x bins], returns [numbers x numbers x bins], NaN diagonal
n     = numel(numRange);
nBins = size(fr, 3);
rdm   = nan(n, n, nBins);

idx = cell(1, n);
for i = 1:n, idx{i} = find(trl == numRange(i)); end
cnt   = cellfun(@numel, idx);
okNum = find(cnt >= 2);
if numel(okNum) < 2, return; end

acc = zeros(n, n, nBins);
for sp = 1:nSplits
    h1 = cell(1, n); h2 = cell(1, n);
    for i = okNum
        p = idx{i}(randperm(cnt(i)));
        m = floor(cnt(i)/2);
        h1{i} = p(1:m); h2{i} = p(m+1:end);
    end
    for t = 1:nBins
        X = double(fr(:, :, t));                 % neurons x trials
        A = nan(size(X, 1), n); Bm = nan(size(X, 1), n);
        for i = okNum
            A(:, i)  = mean(X(:, h1{i}), 2);
            Bm(:, i) = mean(X(:, h2{i}), 2);
        end
        C = corr(A, Bm);                         % C(i,j) = corr(v_i^1, v_j^2)
        acc(:, :, t) = acc(:, :, t) + 0.5 * ((1 - C) + (1 - C.'));
    end
end
rdm = acc / nSplits;

bad = setdiff(1:n, okNum);
rdm(bad, :, :) = NaN; rdm(:, bad, :) = NaN;
for t = 1:nBins
    d = rdm(:, :, t); d(1:n+1:end) = NaN; rdm(:, :, t) = d;
end
end
